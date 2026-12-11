//! PegasusVI translated shader loop-limit ring reader (`PEGASUS_LOOP_REPORT=1`).
//!
//! When loop-limit instrumentation is active in `pegasus-shader`, shaders write
//! 4-dword records into a shared host-mapped UAV buffer whenever a loop exits
//! via the translator's iteration guard. This module binds that buffer into the
//! reserved heap slot and periodically drains records into diagnostics logs.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::descriptor::host::HostHeap;
use crate::host::{host, name};
use crate::hostmem;

const RECORD_DWORDS: usize = 4;
const ENTRY_COUNT: usize = pegasus_shader::emit::LOOP_REPORT_ENTRIES as usize;
const BUFFER_BYTES: u64 = (ENTRY_COUNT * RECORD_DWORDS * std::mem::size_of::<u32>()) as u64;

struct LoopReportRing {
    backing: ID3D12Resource,
    mapped_ptr: usize,
}

// SAFETY: D3D12 resources are thread-safe COM objects and `mapped_ptr` points to
// a persistent host mapping owned by `resource` for the lifetime of the static.
unsafe impl Send for LoopReportRing {}
// SAFETY: concurrent GPU writes and CPU volatile drains are tolerated via the
// record checksum tag verified by `pegasus_shader::emit::loop_report_read`.
unsafe impl Sync for LoopReportRing {}

static RING: OnceLock<Option<LoopReportRing>> = OnceLock::new();
static HIT_COUNTS: OnceLock<Mutex<BTreeMap<(u64, u32), u64>>> = OnceLock::new();

fn acquire_ring() -> Option<&'static LoopReportRing> {
    RING.get_or_init(|| {
        let (backing, ptr) = host()?.shared_buffer(hostmem::HostPool::Diagnostics, BUFFER_BYTES)?;
        name(&backing, || String::from("pegasus-loop-report"));
        tracing::debug!(
            uav_slot = pegasus_shader::emit::loop_report_slot(),
            entries = ENTRY_COUNT,
            "pegasus loop-limit diagnostic ring allocated"
        );
        Some(LoopReportRing {
            backing,
            mapped_ptr: ptr as usize,
        })
    })
    .as_ref()
}

/// Binds the loop-limit diagnostic UAV into `heap` if instrumentation is active
/// and the dynamic slot layout matches `pegasus_shader::emit::loop_report_slot`.
pub(crate) fn show(heap: &HostHeap, first_dynamic: u32) {
    let instrumentation_active = pegasus_shader::emit::loop_report();
    if !instrumentation_active {
        return;
    }
    let expected_slot = pegasus_shader::emit::loop_report_slot();
    if first_dynamic.saturating_add(1) != expected_slot {
        tracing::warn!(
            first_dynamic,
            expected_slot,
            "loop-report skipped: view heap dynamic base does not match shader slot"
        );
        return;
    }
    if let Some(ring) = acquire_ring() {
        heap.raw_uav_at(expected_slot, &ring.backing, 0, BUFFER_BYTES);
    }
}

/// Drains the shared ring and logs newly observed shader loop-limit exits.
pub(crate) fn emit_loop_report() {
    let Some(ring) = RING.get().and_then(Option::as_ref) else {
        return;
    };
    let base = ring.mapped_ptr as *mut u32;
    let table_lock = HIT_COUNTS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut table = table_lock.lock().unwrap_or_else(|p| p.into_inner());

    let mut repeat_hits = 0u64;
    let mut torn_reads = 0u64;

    for idx in 0..ENTRY_COUNT {
        let words: [u32; RECORD_DWORDS] = std::array::from_fn(|lane| {
            // SAFETY: `base` covers `ENTRY_COUNT * RECORD_DWORDS` u32 elements.
            unsafe { base.add(idx * RECORD_DWORDS + lane).read_volatile() }
        });
        if words == [0; RECORD_DWORDS] {
            continue;
        }
        for lane in 0..RECORD_DWORDS {
            // SAFETY: clear slot after snapshot so subsequent hits reuse it.
            unsafe { base.add(idx * RECORD_DWORDS + lane).write_volatile(0) };
        }
        let Some((shader_hash, loop_offset)) = pegasus_shader::emit::loop_report_read(words) else {
            torn_reads += 1;
            continue;
        };
        let count = table.entry((shader_hash, loop_offset)).or_insert(0);
        *count += 1;
        if *count == 1 {
            tracing::warn!(
                shader = format_args!("{shader_hash:016x}"),
                offset = format_args!("{loop_offset:#x}"),
                "shader loop hit translator iteration cap"
            );
        } else {
            repeat_hits += 1;
        }
    }

    let unique_shaders: BTreeSet<u64> = table.keys().map(|&(h, _)| h).collect();
    tracing::debug!(
        unique_loops = table.len(),
        unique_shaders = unique_shaders.len(),
        repeat_hits,
        torn_reads,
        "loop-report summary"
    );
}
