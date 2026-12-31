//! Pass 29C-1 (*Project Phoenix*): Title-side `CLWB` exact-dirty bus &
//! direct `HostTextureHandle` hook installation for retail `game_scarlett_master.exe`.
//!
//! Coordinates cleanly with `crate::heap_feed_bridge`:
//! - Verifies exact retail prologues and instruction bodies before any detour
//!   mutates `+0x04E4_B670`, `+0x04EC_C830`, `+0x035A_3B80`, `+0x0193_DE10`,
//!   or `+0x01E8_6440`.
//! - Detours newly discovered `+0x04EC_C830` (`grc_cache_wb_or_gpu_flush`, 6
//!   callers): preserves `ID3D12Device::CopyDescriptorsSimple` (`vtable +0xC0`)
//!   verbatim when `edx != 0`, and routes `(rcx, u32[+0x075E_7000])` into the
//!   unified `ClwbDirtyRangeEngine` when `edx == 0` (eliding console `clwb`
//!   loops when `PEGASUS_RAGE_HOOKS` is enabled).
//! - Routes `+0x04E4_B670` (`xmem_cache_writeback_range`) and `+0x035A_3B80`
//!   (`drawpacket_build` `0x5C`-byte `draw_record` tail) from `heap_feed_bridge`
//!   (or installs standalone fallback detours if `heap_feed_bridge` did not arm).
//! - Detours `+0x0193_DE10` (`grcTexture::CreateResource`) and `+0x01E8_6440`
//!   (`grcPlacedResource::Init`) when `PEGASUS_DIRECT_TEX_HANDLES` is enabled
//!   to bind direct `HostTextureHandle`s on creation.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use pegasus_game::hooks as game_hooks;
use pegasus_hle::clwb::{self, ClwbSource};
use pegasus_hle::direct_tex;
use pegasus_hle::heapfeed as hf;

use crate::title_mem::{TitleImage, TrampolineSlot};

struct PhoenixEnv {
    spec: game_hooks::PhoenixClwb,
    img: TitleImage,
}

const VERIFY_UNCHECKED: u8 = 0;
const VERIFY_OK: u8 = 1;
const VERIFY_FAILED: u8 = 2;

static PHOENIX_ENV: OnceLock<PhoenixEnv> = OnceLock::new();
static VERIFY_STATE: AtomicU8 = AtomicU8::new(VERIFY_UNCHECKED);

static CLWB_DESC_ORIG: TrampolineSlot = TrampolineSlot::empty();
static STANDALONE_CLWB_RANGE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static STANDALONE_DRAWPACKET_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TEX_CREATE_RESOURCE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TEX_CREATE_PLACED_ORIG: TrampolineSlot = TrampolineSlot::empty();

/// Routes an exact `(addr, byte_len)` cache-writeback span from `+0x04E4_B670`
/// into Tier 2 `ClwbDirtyLedger` (Tier 1 `heapfeed` is notified by the caller
/// when `hf::on()` is active, or here for standalone / descriptor sites).
#[inline]
pub fn on_clwb_range(addr: usize, byte_len: usize) {
    if addr == 0 || byte_len == 0 {
        return;
    }
    clwb::announce_outside_fed(addr, byte_len, ClwbSource::RangeWriteback);
}

/// Routes the unflushed `0x5C`-byte `draw_record` tail written by `+0x035A_3B80`
/// (`drawpacket_build`) into Tier 2 `ClwbDirtyLedger`.
#[inline]
pub fn on_drawpacket_record(draw_rec: usize, byte_len: usize) {
    if draw_rec == 0 || byte_len == 0 {
        return;
    }
    clwb::announce_outside_fed(draw_rec, byte_len, ClwbSource::DrawpacketRecord);
}

/// Routes a `CLWB` span from `+0x04EC_C830` (`edx == 0`) or a standalone hook
/// into BOTH Tier 1 (`heapfeed`) and Tier 2 (`ClwbDirtyLedger`).
#[inline]
fn route_both_tiers(addr: usize, byte_len: usize, source: ClwbSource) {
    if addr == 0 || byte_len == 0 {
        return;
    }
    if hf::on() {
        hf::written(addr, byte_len, hf::FeedEvent::HeapWriteBack);
    }
    clwb::announce_outside_fed(addr, byte_len, source);
}

/// Detour for `+0x04EC_C830` (`grc_cache_wb_or_gpu_flush(void* rcx, u32 edx)`).
///
/// Verified retail semantics:
/// - `edx != 0`: invokes `ID3D12Device::CopyDescriptorsSimple` (`vtable +0xC0`)
///   on `g_grcDeviceMain` (`+0x0875_9D00`); MUST always call the original trampoline!
/// - `edx == 0`: reads `u32` byte length from `.data +0x075E_7000` and sweeps
///   `clwb [r9]` across `[rcx, rcx + len)`. Announces `(rcx, len)` to the unified
///   `ClwbDirtyRangeEngine` and elides the console `clwb` loop on coherent PC D3D12.
extern "system" fn hook_clwb_descriptor(addr: usize, copy_flag: u32) {
    // SAFETY: Matches 2-arg `+0x04EC_C830(void* rcx, u32 edx)`.
    let orig: extern "system" fn(usize, u32) = unsafe { CLWB_DESC_ORIG.load_fn() };
    if copy_flag != 0 {
        orig(addr, copy_flag);
        return;
    }
    if let Some(env) = PHOENIX_ENV.get() {
        // SAFETY: Verified `.data +0x075E_7000` global holds descriptor handle increment size.
        let byte_len =
            unsafe { env.img.global_volatile::<u32>(env.spec.descriptor_size_rva) } as usize;
        if addr != 0 && byte_len > 0 {
            route_both_tiers(addr, byte_len, ClwbSource::DescriptorFlush);
        }
    }
    if crate::title_hooks::rage_hooks_on() {
        return;
    }
    orig(addr, 0);
}

/// Standalone fallback detour for `+0x04E4_B670` used only if `heap_feed_bridge`
/// did not install its core detours.
extern "system" fn hook_standalone_clwb_range(addr: usize, byte_len: usize) -> u64 {
    if byte_len == 0 {
        return addr.wrapping_sub(1) as u64;
    }
    let _inq_clwb = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::ClwbFlush,
        "phoenix_clwb::range",
        byte_len as u64,
    );
    route_both_tiers(addr, byte_len, ClwbSource::RangeWriteback);
    if crate::title_hooks::rage_hooks_on() {
        return addr.wrapping_add(byte_len).wrapping_sub(1) as u64;
    }
    // SAFETY: Matches 2-arg `+0x04E4_B670(usize, usize) -> u64`.
    let orig: extern "system" fn(usize, usize) -> u64 =
        unsafe { STANDALONE_CLWB_RANGE_ORIG.load_fn() };
    orig(addr, byte_len)
}

/// Standalone fallback detour for `+0x035A_3B80` (`drawpacket_build`) used only
/// if `heap_feed_bridge` did not install its core detours.
extern "system" fn hook_standalone_drawpacket_build(
    item: usize,
    model: usize,
    arg_a: u64,
    arg_b: u64,
    arg_e: u64,
) -> u64 {
    // SAFETY: Matches 5-arg `+0x035A_3B80`.
    let orig: extern "system" fn(usize, usize, u64, u64, u64) -> u64 =
        unsafe { STANDALONE_DRAWPACKET_ORIG.load_fn() };
    let _inq_clwb = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::ClwbFlush,
        "phoenix_clwb::drawpacket_build",
        item as u64,
    );
    let ret = orig(item, model, arg_a, arg_b, arg_e);
    if item != 0
        && let Some(env) = PHOENIX_ENV.get()
    {
        // SAFETY: `item` remains live upon return to caller; `[item + 0x60]` is `draw_record`.
        let draw_rec = unsafe { TitleImage::read::<usize>(item + env.spec.draw_record_at) };
        if draw_rec != 0 {
            route_both_tiers(
                draw_rec,
                env.spec.draw_record_bytes,
                ClwbSource::DrawpacketRecord,
            );
        }
    }
    ret
}

/// Detour for `+0x0193_DE10` (`grcTexture::CreateResource(grc_tex, params) -> bool`).
/// Registers the created `ID3D12Resource*` at `[grc_tex + 0x20]` in the O(1)
/// direct `HostTextureHandle` owner cache.
extern "system" fn hook_tex_create_resource(grc_tex: usize, init_params: usize) -> u8 {
    // SAFETY: Verified 2-arg Win64 fastcall `grcTexture::CreateResource(rcx, rdx) -> al`.
    let orig: extern "system" fn(usize, usize) -> u8 =
        unsafe { TEX_CREATE_RESOURCE_ORIG.load_fn() };
    let ok = orig(grc_tex, init_params);
    if ok != 0
        && grc_tex != 0
        && let Some(env) = PHOENIX_ENV.get()
    {
        // SAFETY: On success (`al != 0`), `[grc_tex + 0x20]` holds the created `ID3D12Resource*`.
        let d3d_res = unsafe { TitleImage::read::<usize>(grc_tex + env.spec.tex_resource_at) };
        if d3d_res != 0 {
            if direct_tex::is_enabled() {
                let _ = direct_tex::register_direct_texture_owner(grc_tex, d3d_res);
            }
            crate::title_hooks::native_seams::on_texture_created(d3d_res);
        }
    }
    ok
}

/// Detour for `+0x01E8_6440` (5-arg placed resource initializer calling
/// `CreatePlacedResourceAtAddressX`). Preserves all 5 arguments verbatim and
/// registers the resulting resource/base VA in the direct handle cache.
extern "system" fn hook_tex_create_placed(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64) -> u8 {
    // SAFETY: Verified 5-arg Win64 fastcall (`rcx, rdx, r8, r9, [rsp+0x20] -> al`).
    let orig: extern "system" fn(u64, u64, u64, u64, u64) -> u8 =
        unsafe { TEX_CREATE_PLACED_ORIG.load_fn() };
    let ok = orig(a0, a1, a2, a3, a4);
    if ok != 0
        && let Some(env) = PHOENIX_ENV.get()
    {
        // SAFETY: Verified globals written on success at `+0x01E8_68AD` and `+0x01E8_64AC`.
        let (d3d_res, base_va) = unsafe {
            (
                env.img
                    .global_volatile::<usize>(env.spec.placed_resource_global_rva),
                env.img
                    .global_volatile::<u64>(env.spec.placed_base_global_rva),
            )
        };
        if d3d_res != 0 {
            if direct_tex::is_enabled() {
                let _ = direct_tex::register_direct_placed_resource(d3d_res, base_va);
            }
            crate::title_hooks::native_seams::on_placed_texture_created(d3d_res, base_va);
        }
    }
    ok
}

/// Checks all 5 retail prologues and full `CLWB` routine signatures against a
/// slice reader (`(rva, len) -> &[u8]`).
fn verify_spec_bytes<'a>(
    spec: &game_hooks::PhoenixClwb,
    mut read_at: impl FnMut(usize, usize) -> &'a [u8],
) -> Result<(), (&'static str, usize)> {
    let checks: [(&'static str, usize, &[u8]); 6] = [
        ("clwb_range_body", spec.clwb_range.rva, spec.clwb_range_body),
        (
            "clwb_descriptor_wb",
            spec.clwb_descriptor.rva,
            spec.clwb_descriptor_verify,
        ),
        (
            "clwb_descriptor_gpu",
            spec.clwb_descriptor.rva + spec.clwb_descriptor_verify.len(),
            spec.clwb_descriptor_gpu_verify,
        ),
        (
            "drawpacket_build",
            spec.drawpacket_build.rva,
            spec.drawpacket_build.entry,
        ),
        (
            "tex_create_resource",
            spec.tex_create_resource.rva,
            spec.tex_create_resource.entry,
        ),
        (
            "tex_create_placed",
            spec.tex_create_placed.rva,
            spec.tex_create_placed.entry,
        ),
    ];
    for (label, rva, expected) in checks {
        if read_at(rva, expected.len()) != expected {
            return Err((label, rva));
        }
    }
    Ok(())
}

/// Verifies all Pass 29C-1 retail prologues and `clwb` routine bodies BEFORE
/// `heap_feed_bridge::install_bridge` patches `+0x04E4_B670` and `+0x035A_3B80`.
pub fn verify_prologues(build_hash: &str, img: TitleImage) -> bool {
    let Some(spec) = game_hooks::hooks(build_hash).and_then(|h| h.phoenix_clwb) else {
        tracing::debug!("phoenix_clwb: no build spec for {build_hash}");
        return false;
    };
    // SAFETY: Mapped retail title image verified by BLAKE3 hash; no title threads running yet.
    let res = verify_spec_bytes(&spec, |rva, len| unsafe { img.code_slice(rva, len) });
    match res {
        Ok(()) => {
            let _ = PHOENIX_ENV.set(PhoenixEnv { spec, img });
            VERIFY_STATE.store(VERIFY_OK, Ordering::Release);
            tracing::info!(
                "phoenix_clwb: byte-verified all 5 Pass 29C-1 retail targets (+0x04E4_B670, +0x04EC_C830, +0x035A_3B80, +0x0193_DE10, +0x01E8_6440)"
            );
            true
        }
        Err((label, rva)) => {
            VERIFY_STATE.store(VERIFY_FAILED, Ordering::Release);
            tracing::warn!(
                "phoenix_clwb: prologue/body verification failed for {label} at title+{rva:#x}; skipping Pass 29C-1 detours"
            );
            false
        }
    }
}

/// Installs Pass 29C-1 detours after `heap_feed_bridge::install_bridge`:
/// - Always installs `+0x04EC_C830` (`grc_cache_wb_or_gpu_flush`) when verified.
/// - Installs standalone `+0x04E4_B670` and `+0x035A_3B80` fallbacks only if
///   `heap_feed_bridge` did not already detour them.
/// - Installs `+0x0193_DE10` and `+0x01E8_6440` when `PEGASUS_DIRECT_TEX_HANDLES`
///   is enabled.
pub fn install(build_hash: &str, img: TitleImage) {
    match VERIFY_STATE.load(Ordering::Acquire) {
        VERIFY_OK => {}
        VERIFY_FAILED => return,
        _ => {
            if !verify_prologues(build_hash, img) {
                return;
            }
        }
    }
    let Some(env) = PHOENIX_ENV.get() else {
        return;
    };
    let spec = &env.spec;

    // 1. Hook newly discovered `+0x04EC_C830` (`grc_cache_wb_or_gpu_flush`, 6 callers).
    // SAFETY: Verified 7-byte non-RIP prologue and full 86-byte routine body; idle pre-launch image.
    match unsafe {
        img.install_detour(
            &spec.clwb_descriptor,
            hook_clwb_descriptor as *const () as usize,
            &CLWB_DESC_ORIG,
        )
    } {
        Ok(()) => tracing::info!(
            clwb_ledger = clwb::is_enabled(),
            "phoenix_clwb: detoured grc_cache_wb_or_gpu_flush at title+{:#x}",
            spec.clwb_descriptor.rva
        ),
        Err(err) => tracing::warn!(
            "phoenix_clwb: detour failed for grc_cache_wb_or_gpu_flush at title+{:#x}: {err}",
            spec.clwb_descriptor.rva
        ),
    }

    // 2. If `heap_feed_bridge` did not install core detours, arm standalone `+0x04E4_B670`
    //    and `+0x035A_3B80` detours so Tier-2 `ClwbDirtyLedger` still captures all ranges.
    if !crate::heap_feed_bridge::core_hooks_installed() && clwb::is_enabled() {
        for (label, target, hook_fn, slot) in [
            (
                "xmem_cache_writeback_range",
                &spec.clwb_range,
                hook_standalone_clwb_range as *const () as usize,
                &STANDALONE_CLWB_RANGE_ORIG,
            ),
            (
                "drawpacket_build",
                &spec.drawpacket_build,
                hook_standalone_drawpacket_build as *const () as usize,
                &STANDALONE_DRAWPACKET_ORIG,
            ),
        ] {
            // SAFETY: Verified prologues and `heap_feed_bridge` did not touch these sites.
            match unsafe { img.install_detour(target, hook_fn, slot) } {
                Ok(()) => tracing::info!(
                    "phoenix_clwb: installed standalone {label} detour at title+{:#x}",
                    target.rva
                ),
                Err(err) => tracing::warn!(
                    "phoenix_clwb: standalone {label} detour failed at title+{:#x}: {err}",
                    target.rva
                ),
            }
        }
    }

    // 3. Install direct `HostTextureHandle` & Stage `43A` native-book texture hooks
    //    (`+0x0193_DE10` & `+0x01E8_6440`) when either subsystem is enabled (zero double-detour).
    if direct_tex::is_enabled() || crate::title_hooks::native_seams::is_enabled() {
        for (label, target, hook_fn, slot) in [
            (
                "grcTexture::CreateResource",
                &spec.tex_create_resource,
                hook_tex_create_resource as *const () as usize,
                &TEX_CREATE_RESOURCE_ORIG,
            ),
            (
                "grcPlacedResource::Init",
                &spec.tex_create_placed,
                hook_tex_create_placed as *const () as usize,
                &TEX_CREATE_PLACED_ORIG,
            ),
        ] {
            // SAFETY: Verified non-RIP prologues and exact Win64 calling conventions.
            match unsafe { img.install_detour(target, hook_fn, slot) } {
                Ok(()) => tracing::info!(
                    "phoenix_clwb: detoured {label} at title+{:#x} for direct HostTextureHandle tagging",
                    target.rva
                ),
                Err(err) => tracing::warn!(
                    "phoenix_clwb: detour failed for {label} at title+{:#x}: {err}",
                    target.rva
                ),
            }
        }
    } else {
        tracing::info!("phoenix_clwb: PEGASUS_DIRECT_TEX_HANDLES=0; direct texture hooks skipped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn verify_spec_bytes_accepts_exact_retail_image_and_rejects_mismatches() {
        const RETAIL_BLAKE3: &str =
            "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
        let cat = game_hooks::hooks(RETAIL_BLAKE3).expect("retail catalog present");
        let spec = cat.phoenix_clwb.expect("phoenix_clwb spec present");

        let mut pages: HashMap<usize, Vec<u8>> = HashMap::new();
        pages.insert(spec.clwb_range.rva, spec.clwb_range_body.to_vec());
        pages.insert(
            spec.clwb_descriptor.rva,
            spec.clwb_descriptor_verify.to_vec(),
        );
        pages.insert(
            spec.clwb_descriptor.rva + spec.clwb_descriptor_verify.len(),
            spec.clwb_descriptor_gpu_verify.to_vec(),
        );
        pages.insert(
            spec.drawpacket_build.rva,
            spec.drawpacket_build.entry.to_vec(),
        );
        pages.insert(
            spec.tex_create_resource.rva,
            spec.tex_create_resource.entry.to_vec(),
        );
        pages.insert(
            spec.tex_create_placed.rva,
            spec.tex_create_placed.entry.to_vec(),
        );

        assert!(verify_spec_bytes(&spec, |rva, len| &pages[&rva][..len]).is_ok());

        // Corrupt a single byte in the GPU `CopyDescriptorsSimple` branch -> must fail closed.
        let gpu_rva = spec.clwb_descriptor.rva + spec.clwb_descriptor_verify.len();
        pages.get_mut(&gpu_rva).unwrap()[0] ^= 0xFF;
        assert_eq!(
            verify_spec_bytes(&spec, |rva, len| &pages[&rva][..len]),
            Err(("clwb_descriptor_gpu", gpu_rva))
        );
    }

    #[test]
    fn zero_address_and_zero_length_announcements_are_noops() {
        let before = clwb::stats_snapshot();
        on_clwb_range(0, 128);
        on_clwb_range(0x1000, 0);
        on_drawpacket_record(0, 0x5C);
        on_drawpacket_record(0x2000, 0);
        let after = clwb::stats_snapshot();
        assert_eq!(before.announced_calls, after.announced_calls);
    }
}
