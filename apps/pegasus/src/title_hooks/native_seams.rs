//! Wave 2 Stage `43A`: Zero-double-detour coordination bridge feeding verified
//! retail RAGE resource lifecycle hooks into `pegasus_hle::native_book`.
//!
//! # Zero-Double-Detour Invariant
//! This module NEVER installs duplicate detours on RVAs already owned by:
//! - `crate::stream_buffers` (`gbuf_create_resource` at `+0x0006_DC20`)
//! - `crate::title_hooks::memory` (`gbuf_release_parts` at `+0x04FA_FE10`)
//! - `crate::title_hooks::phoenix_clwb` (`grcTexture::CreateResource` at `+0x0193_DE10`
//!   and `grcPlacedResource::Init` at `+0x01E8_6440`)
//! - `crate::tex_readback` (GPU-to-CPU texture readback mirrors & item blocks)
//!
//! Instead, each existing verified hook invokes the corresponding notification
//! function here once its retail operation succeeds.

use std::sync::atomic::{AtomicBool, Ordering};

use pegasus_hle::native_book;

static STARTUP_LOGGED: AtomicBool = AtomicBool::new(false);

/// Returns `true` when Stage `43A` native resource book notifications are active
/// (`PEGASUS_NATIVE_BOOK`, default ON).
#[inline]
#[must_use]
pub fn is_enabled() -> bool {
    native_book::enabled()
}

/// Logs Stage `43A` native seam coordination configuration once during title startup.
pub fn init_startup(build_hash: &str) {
    native_book::log_startup_config();
    if STARTUP_LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::info!(
        build_hash,
        native_book = native_book::enabled(),
        seam_strict = native_book::seam_strict(),
        "title_hooks::native_seams: zero-double-detour coordination armed (stream_buffers + wcheap + phoenix_clwb + tex_readback)"
    );
}

/// Called from `stream_buffers::hook_create_buffer` (`gbuf_create_resource`,
/// `+0x0006_DC20`) after a primary allocation succeeds (`allocates_mem == true`).
///
/// Classifies `ResourcePurpose` once from verified retail `mem_flags`, `bind_flags`,
/// and active thread-local ring context, and registers in `NativeResourceBook`.
#[inline]
pub fn on_buffer_created(
    address: u64,
    bytes: u64,
    mem_flags: u16,
    bind_flags: u16,
    allocates_mem: bool,
) {
    if !allocates_mem || address == 0 || bytes == 0 || !native_book::enabled() {
        return;
    }
    let (is_ring, is_taken_ring, is_object_ring) = pegasus_hle::wcheap::current_ring_context();
    let is_readback = (mem_flags & native_book::purpose::RAGE_MEM_FLAG_READBACK) != 0;
    let _ = native_book::register_rage_buffer(native_book::RageBufferCreateInfo {
        title_va: address,
        bytes,
        mem_flags,
        bind_flags,
        is_ring,
        is_taken_ring,
        is_object_ring,
        is_readback,
        source_tag: "gbuf_create_resource",
    });
}

/// Called from `title_hooks::memory::hook_release_parts` (`gbuf_release_parts`,
/// `+0x04FA_FE10`) before returning buffer backing memory to the title heap.
///
/// Retires the entry from `NativeResourceBook` behind the current live 6-queue
/// `FenceTicket`.
#[inline]
pub fn on_buffer_released(address: u64) {
    if address == 0 || !native_book::enabled() {
        return;
    }
    let _ = native_book::retire_by_va_current(address);
}

/// Called from `phoenix_clwb::hook_tex_create_resource` (`grcTexture::CreateResource`,
/// `+0x0193_DE10`) once `d3d_res` is populated at `[grc_tex + 0x20]`.
#[inline]
pub fn on_texture_created(d3d_resource: usize) {
    if d3d_resource == 0 || !native_book::enabled() {
        return;
    }
    let _ = native_book::register_title_texture(d3d_resource, 0, "grcTexture::CreateResource");
}

/// Called from `phoenix_clwb::hook_tex_create_placed` (`grcPlacedResource::Init`,
/// `+0x01E8_6440`) once the placed resource and base VA are committed.
#[inline]
pub fn on_placed_texture_created(d3d_resource: usize, base_va: u64) {
    if d3d_resource == 0 || !native_book::enabled() {
        return;
    }
    let _ = native_book::register_title_texture(d3d_resource, base_va, "grcPlacedResource::Init");
}

/// Called from `tex_readback::hook_free_readback_copy_dest` when freeing a
/// title-allocated (non-`copyback::buffers` shelf) readback block.
#[inline]
pub fn on_readback_item_released(block_addr: u64) {
    if block_addr == 0 || !native_book::enabled() {
        return;
    }
    let _ = native_book::retire_by_va_current(block_addr);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_address_and_borrowed_notifications_are_noops() {
        let before = native_book::global_book().stats();
        on_buffer_created(0, 4096, 0x0004, 0x0080, true);
        on_buffer_created(0x1000, 0, 0x0004, 0x0080, true);
        on_buffer_created(0x1000, 4096, 0x0004, 0x0080, false);
        on_buffer_released(0);
        on_texture_created(0);
        on_placed_texture_created(0, 0);
        on_readback_item_released(0);
        let after = native_book::global_book().stats();
        assert_eq!(before.registered_total, after.registered_total);
    }
}
