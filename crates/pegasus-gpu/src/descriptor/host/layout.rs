//! How big a view heap is and where its regions begin.
//!
//! A host view heap, from slot 0: the title's slots; one null slot, which a
//! shader's computed index past the title's region is clamped to; the
//! single slots lists take ([`SINGLES`]); the staged views ([`STAGED`]);
//! null slots up to and with the last one, which every view index a shader
//! computes is clamped to. The size is the same for every view heap of a
//! run and is decided once, before the first shader is translated, because
//! translated shaders carry the clamp in their code. The replacement
//! shaders' `view_heap_layout.hlsli` mirrors these numbers (a test in
//! `crate::shader_replace` checks that they agree).

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::host;

/// The view heap size every host takes on resource binding tiers 1 and 2
/// (the size NVIDIA caps shader-visible view heaps at).
pub(crate) const PORTABLE_VIEWS: u32 = 1_000_000;

/// The view heap size on a host that takes more than [`PORTABLE_VIEWS`]
/// (AMD): the retail title's heap (a little over a million views) and the
/// host's own regions fit in it, and its last slot is the null slot every
/// view index at or past it reads.
pub(crate) const UNCAPPED_VIEWS: u32 = 2_097_152;

/// The single slots of a view heap: those a list takes for a constant view
/// or for a view it does not stage, the views of the scratch chunks lists
/// live in, the one-view tables of root UAVs and the runs of title memory's
/// copies (`crate::memory`). A list holds what it took until its
/// submissions have run, or until it is reset or released.
pub(super) const SINGLES: u32 = 131_072;

/// The slots past the single ones that hold the staged views
/// (`super::super::stage`).
pub(super) const STAGED: u32 = 262_144;

/// The most samplers a host sampler heap holds; shaders clamp a sampler
/// index they compute to one below it.
pub(super) const SAMPLERS: u32 = 2048;

/// Where the title's slots end in a view heap of `size` slots whose last is
/// null: the slot there is the null one a shader's computed index past the
/// title's region reads (`pegasus_shader::emit::set_view_title_limit`), and
/// the single slots and the staged views follow it.
pub(crate) fn title_end(size: u32) -> u32 {
    let host_own = SINGLES + STAGED + 2;
    size.saturating_sub(host_own)
}

/// Decides, once, how many slots every view heap of the run holds, and
/// tells the shader translator where view indices are clamped. It has to
/// be told before the first shader is translated, not when the title makes
/// its view heap: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines before its view heap. Called before a shader
/// is translated and before a view heap is made.
///
/// Every host clamps. One that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on an index past the heap's end; one that does not (AMD
/// RDNA3, an RX 7900 XT) faulted and removed the device on entering the
/// world, where a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328. Unclamped, such an index is undefined on any host.
pub(crate) fn probe_view_limit() {
    static DECIDED: std::sync::Once = std::sync::Once::new();
    DECIDED.call_once(|| {
        let Some(host) = host() else { return };
        // A trial heap of the larger size, released at once.
        let probe = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: UNCAPPED_VIEWS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: heap creation from a filled description.
        let trial: windows::core::Result<ID3D12DescriptorHeap> = unsafe { host.device.CreateDescriptorHeap(&probe) };
        let size = if trial.is_ok() { UNCAPPED_VIEWS } else { PORTABLE_VIEWS };
        drop(trial);
        tracing::info!(
            views = size,
            "view heaps: {size} slots each; from the first translated shader on, view indices past the end read its \
             last slot, a null one"
        );
        pegasus_shader::emit::set_view_heap_limit(size - 1);
        let title = title_end(size);
        tracing::debug!(
            title_slots = title,
            "view heaps: title slots below {title}, a null slot there, then {SINGLES} single slots for lists and \
             {STAGED} staged views"
        );
        pegasus_shader::emit::set_view_title_limit(title);
    });
}

/// One host heap's place on the card, for device-removed reports: a shader
/// that indexes past a heap's end faults.
#[derive(Clone, Copy)]
pub(super) struct GpuSpan {
    pub(super) start: u64,
    pub(super) bytes: u64,
    pub(super) step: u64,
    pub(super) sampler: bool,
}

/// Every host heap made so far.
pub(super) static GPU_SPANS: Mutex<Vec<GpuSpan>> = Mutex::new(Vec::new());

/// For device-removed reports: where GPU address `va` lies against each
/// host descriptor heap.
pub(crate) fn near_heaps(va: u64) -> String {
    use core::fmt::Write;
    let spans = GPU_SPANS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut report = String::new();
    for span in spans.iter() {
        let which = if span.sampler { "sampler" } else { "view" };
        let _ = write!(
            report,
            "; {which} heap {:#x}+{:#x}: ",
            span.start, span.bytes
        );
        let _ = match va.checked_sub(span.start) {
            None => write!(report, "{:#x} below", span.start - va),
            Some(into) if into < span.bytes => write!(report, "inside, slot {}", into / span.step),
            Some(into) => write!(
                report,
                "{:#x} past its end (slot {})",
                into - span.bytes,
                into / span.step
            ),
        };
    }
    report
}
