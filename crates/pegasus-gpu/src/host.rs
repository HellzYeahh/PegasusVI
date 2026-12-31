//! Everything this layer runs on the PC's graphics card: the D3D12 device,
//! its two queues (see `crate::queues`; the title's graphics work and our
//! own share one, its compute work goes to the other) and the window the
//! picture is shown in.
//!
//! A submission does not wait for the card. It goes out and is landed later
//! by a thread of its own ([`sending_ahead`]). The timing run is the exception: it
//! waits for each submission, so that card and processor never run at once.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR};

mod copy_stream;

mod copy_plan;
use copy_plan::copy_runs;
#[cfg(test)]
use copy_plan::copy_runs_core;

mod presenter_window;
pub use presenter_window::{
    PresenterMessageHook, alt_enter, on_presenter_message, pass_presenter_message,
};
use presenter_window::{WM_APP_BORDERLESS, hidden_window_on, window};

mod adapter_names;
pub(crate) use adapter_names::names_a_blackwell_card;

mod retirement;
use retirement::{FINISHED, RETIREMENTS, STARTED, bury, enter_submit_guard};
pub(crate) use retirement::{
    finished_through, reap_now, retire, retire_backlog, retire_for_reaper, started_through,
    submission_marks,
};

mod object_notes;
#[cfg(feature = "diagnostics")]
pub(crate) use object_notes::{let_go_at_null, shown_after_let_go, watch_shown};
pub(crate) use object_notes::{note_buffer, note_texture};

mod root_layouts;
pub(crate) use root_layouts::{
    compare_pass_layout, fetch_pass_layout, root_constants, root_signature_of, root_view,
};

mod list_assembly;

mod clock;
pub(crate) use clock::{long_ago, moment, next_unique_id, note_used, now_ms, tick};

mod ram;
pub(crate) use ram::{
    CommitStatus, available_physical_ram, commit_status, host_memory_ok, ram_idle_ms,
    total_physical_ram,
};

mod card_clock;
use card_clock::{
    CardClock, has_observed_gpu_work, note_present_sent, note_presents_landed, say_card_clock,
    say_presents_ahead, submitter_stood, submitter_working, total_idle_us,
};
#[cfg(test)]
mod card_clock_tests;

mod removal;
pub(crate) use removal::{
    dred_on, log_removal_context, now_us, submit_phase_now, thread_id, trail,
};
#[cfg(test)]
use removal::{fault_in, in_flight, removal_context};
use removal::{last_notes, note_submit_phase};
#[cfg(test)]
mod removal_tests;

mod title_memory;
#[cfg(test)]
use title_memory::pieces;
pub(crate) use title_memory::{copy_mapped, on_wine, read_into, read_title, write_mapped};
#[cfg(test)]
mod title_memory_tests;

mod cpu_buffers;

mod debug_messages;

mod hooks;
pub(crate) use hooks::{end_on_gpu_failure, mark_frame_thread};
pub use hooks::{on_every_report, on_failure, on_frame_thread, on_report};

// part A
mod device;
#[allow(unused_imports)]
pub(crate) use device::host_if_made;
#[cfg(test)]
use device::resolve_d3d_bg_opt;
pub(crate) use device::{host, host_slot, initialized};
mod adapter;
pub(crate) use adapter::GpuFamily;
mod buffers;
mod list_pools;
use list_pools::{COPY_LISTS, SMALL_LISTS, Small, keep_copy, keep_small, keep_small_for};
mod copy_counts;
use copy_counts::{
    COPIES_UNSIGNALLED, COPY_CLASSES, COPY_COUNTS, COPY_LIST_COUNT, COPY_SIGNAL_COUNT,
    COPY_SIGNAL_LOCK, COPY_SIGNALLED_SEQ, COPY_WAITS, COPY_WORK_SEQ,
};
pub(crate) use copy_counts::{SendKind, UploadCopy, UploadCopyRef, copy_line};
mod upkeep;
#[cfg(any(test, feature = "diagnostics"))]
use upkeep::SWEEP_SETTLE_MS;
pub(crate) use upkeep::references;
use upkeep::{should_sweep_before_submit, sweep};
mod target_views;
pub(crate) use target_views::texture_state;
#[cfg(test)]
use target_views::{TARGET_SLOTS, pc_state};
mod counters;
use counters::CARD_PASSES;
pub(crate) use counters::{ALIVE, LISTS, MADE, PREPARING, commit_bytes, resident_private_bytes};
mod naming;
#[cfg(all(test, not(feature = "aftermath")))]
use naming::aftermath_wanted;
#[cfg(feature = "diagnostics")]
pub(crate) use naming::memory_kind_of;
pub(crate) use naming::{name, naming_on};
mod scratch;
pub(crate) use scratch::SCRATCH_ON_CARD;
use scratch::{
    Counted, SCRATCH_CHUNK, SCRATCH_FIRST, Scratch, give_chunks, scratch_buffer, take_chunk,
};
#[cfg(test)]
use scratch::{SPARE_MOST, Spare};
mod reuse;
#[allow(unused_imports)]
pub(crate) use reuse::FastHash;
pub(crate) use reuse::KEEP_BYTES;
pub(crate) use reuse::{ClearKeepingRoom, FastMap, FastSet};
mod features;
mod layout_rules;
#[allow(unused_imports)]
pub(crate) use layout_rules::TEXTURE_READ;
pub(crate) use layout_rules::{legal_for, transition, use_class};
mod step_from;
pub(crate) use step_from::StepSource;
#[cfg(feature = "diagnostics")]
mod list_timing;
#[cfg(feature = "diagnostics")]
use list_timing::timing;
#[cfg(feature = "diagnostics")]
pub(crate) use list_timing::timing as timing_run;
#[cfg(test)]
mod part_a_tests;
// part C
mod depth_planes;
use depth_planes::{record_plane_pass, record_twin_copy};
mod frame_meter;
use frame_meter::Meter;
mod present_back;
use present_back::closing_steps;
mod presenting;
use presenting::Presenter;
pub(crate) use presenting::report_present_breakdown;
mod swap_chain_settings;
pub use swap_chain_settings::set_preferred_output_size;
use swap_chain_settings::{
    ACTIVE_BUFFERS, BUFFERS, OVERSIZED_SWAPCHAIN, PRESENT_SIZE, SHOWN_IN, TEARING,
    WAITABLE_SWAPCHAIN, swap_chain_buffer_count, swap_chain_flags, swap_chain_flags_for,
    swap_chain_is_low_vram, swap_chain_max_latency,
};
#[cfg(test)]
use swap_chain_settings::{
    MAX_SWAPCHAIN_LATENCY, PRESENT_BUFFERS_LOW_VRAM, PRESENT_BUFFERS_STANDARD,
};
pub(crate) use swap_chain_settings::{present_flags, present_size, swap_format};
mod texture_writes;
use texture_writes::WRITE_STATES;
mod window_lookup;
use window_lookup::{title_window, window_alive};
mod shader_compile;
pub(crate) use shader_compile::compile;
#[cfg(test)]
mod swap_settings_tests;
// part B
mod card_plan;
#[cfg(test)]
use card_plan::inflight_raise;
use card_plan::{
    CARD_WORK, CardInflight, CardPlan, CardWork, INFLIGHT_FETCH_BYTES, inflight_fetch,
    inflight_tickets_landed,
};
pub(crate) use card_plan::{
    INFLIGHT_NONE, INFLIGHT_SLOT, fallback_fetched_mark, inflight_gets_slot, inflight_piece_from,
    inflight_slots,
};
mod steps;
#[cfg(test)]
use steps::Batch;
use steps::Step;
// For the doc link on `KEEP_BYTES`: the type moved to `steps`.
#[cfg(doc)]
use steps::Deferred;
mod crossing;
#[cfg(test)]
pub(crate) mod fake_resource;
#[cfg(test)]
mod list_pins;
#[cfg(test)]
mod submission_pins;
#[cfg(test)]
use crossing::PreludeTally;
use crossing::{LazyTouch, QueueReach};
#[cfg(test)]
use crossing::{TexUse, across, bracketed, meet, ranges_meet, untold};
mod line;
#[cfg(test)]
use line::{Closed, landable};
use line::{
    Declared, FILL_LATE, INFLIGHT_STATS, LATE_STATS, LATE_WAITED, LINE, LINE_LANDED, LINE_MOVED,
    Late, Line, QUEUE_ORDER, RELAY_FETCH, RELAY_MOVED, RELAY_STATS, RelayMark, SentAhead,
    WHY_FENCE, WHY_READ, WHY_RUN, WHY_SYNC, WHY_VALUE, closed_in_line, flagged_pieces,
    in_air_changed, line, release,
};
pub(crate) use line::{
    copies_on_card, fills_on_card, flights_write, flights_write_only, refreshes_on_card,
    sending_ahead,
};
mod card_order;
use card_order::{CARD_COPIES, CARD_ORDER, CARD_PLAN, CardCopy, Planned, planned};
#[cfg(test)]
use card_order::{clone_step_shadow, plan_card_side, take};
mod blocking;
#[cfg(any(test, feature = "diagnostics"))]
use blocking::blocked_by_steps;
mod relay;
#[cfg(test)]
use blocking::blocked_by;
use blocking::{merge_copy_spans, merge_spans, touches, touches_other};
use relay::{LAND_STATS, RelayFetch, relay_hand_back};
pub(crate) use relay::{
    late_met, late_signal, settle_before_suspend, settle_for_diag_snapshot, settle_for_fence,
    settle_now,
};
mod line_report;
use line_report::late_line;
pub(crate) use line_report::{CARD_CONSTANTS, CONSTANTS_IN_PLACE};
mod write_back;
#[cfg(test)]
use write_back::push_declared_range;
use write_back::read_backs;
mod card_wait;
use card_wait::{flights_of, say_flights, wait_card};
mod list_card_side;
mod list_deferred;
mod list_holds;
pub(crate) use list_holds::AutoAsyncFootprint;
mod list_life;
mod list_notes;
mod list_scratch;
mod list_state;
mod list_textures;
#[cfg(feature = "diagnostics")]
pub(crate) use list_state::TIMESTAMP_SLOTS;
use list_state::{
    BEHIND_SLOT, DIRTY_AWAY, DIRTY_BARRIER_BUFFERS, DIRTY_CARD_CONSTANTS, DIRTY_CARD_FILLS,
    DIRTY_CARD_READS, DIRTY_CONST_EPOCHS, DIRTY_ENTRIES, DIRTY_NAMED, DIRTY_NOTES,
    DIRTY_PENDING_TLAS_READS, DIRTY_PIPELINES, DIRTY_SCRATCH, DIRTY_TLAS_BUILDS, DIRTY_TWINS,
    HELD_LATELY, PRELUDE_SLOT, Prelude, TextureUse,
};
pub(crate) use list_state::{HostList, LIST_SLOT, ResubmitMarks};
mod card_back;
mod card_back_rules;
mod card_before;
mod card_before_rules;
mod card_work;
mod execute;
mod queue_order;
mod queue_sends;
mod submission_notes;
mod submit;
#[cfg(test)]
mod submit_pins;
mod submit_rules;
use submission_notes::{COPY_BACK, SUBMISSION_US};
mod host_state;
#[cfg(test)]
mod lazy_touch_and_submit_tests;
pub(crate) use host_state::Host;
#[cfg(test)]
mod card_back_pins;
#[cfg(test)]
mod card_before_pins;
// part D
mod buffer_sends;
mod list_making;
mod queue_marks;
mod send_lists;
#[cfg(test)]
mod send_pins;
mod texture_sends;

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// How much of its indirect budget each list used, gathered like
/// [`MESH_GROUPS`] (read one run after the fact, emptied by the frame
/// line). Slot 0 is the highest use by a single run; slot 1 counts the runs
/// that used up the whole budget, whose remaining records then did nothing.
static BUDGET_SPENT: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The clamp's own tally of the records it bounded, copied from words 5
/// and 6 of each list's budget in the same way as [`MESH_GROUPS`]: slot 0
/// the records whose counts it had to lower, slot 1 every record it saw.
static CLAMP_NOTES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute shader that finds which 64 KiB pieces of a copy kept in the
/// card's memory changed since their bytes were last sent up. Pieces are
/// cut at 64 KiB boundaries of title memory, the same cut as
/// Compute shader that hashes 64 KiB card-memory pieces and compares them
/// against stored 128-bit digests (`compare_pass_layout`). Each threadgroup
/// of 64 lanes covers one piece with warp-coalesced stride-64 loads (unrolled
/// 4x for load latency hiding), then merges all 64 lane states via a 6-step
/// parallel binary-tree reduction in `groupshared` memory.
///
/// Root constants (`b0`, 6 dwords):
/// 0. `first_piece`: index of the first 64 KiB piece in this dispatch.
/// 1. `byte_skew`: byte offset where the copy begins inside piece 0.
/// 2. `copy_bytes`: total byte size of the copy buffer (multiple of 64 KiB).
/// 3. `piece_count`: number of pieces in this dispatch.
/// 4. `diff_byte_offset`: byte offset of the first piece's flag in `dirty_flags`.
/// 5. `op_mode`: `0` = store digest only, `1` = compare only, `2` = compare and update.
///
/// Piece bounds are widened outward to 16-byte boundaries (`4` dwords) to match
/// [`CARD_FETCH`]. Uses dword structured buffers and an explicit external root
/// signature for broad `cs_5_1` compiler compatibility (FXC and vkd3d-shader).
pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer CompareParams : register(b0) {
    uint first_piece;
    uint byte_skew;
    uint copy_bytes;
    uint piece_count;
    uint diff_byte_offset;
    uint op_mode;
};
StructuredBuffer<uint> source_words : register(t0);
RWStructuredBuffer<uint> digest_store : register(u0);
RWStructuredBuffer<uint> dirty_flags : register(u1);
groupshared uint4 lane_digests[64];

[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint lane : SV_GroupIndex) {
    if (group_id.x >= piece_count) {
        return;
    }

    uint piece_idx = first_piece + group_id.x;
    uint raw_lo = piece_idx << 16;
    uint start_byte = (raw_lo > byte_skew) ? (raw_lo - byte_skew) : 0u;
    uint raw_hi = (piece_idx + 1u) << 16;
    uint end_byte = (raw_hi > byte_skew) ? min(raw_hi - byte_skew, copy_bytes) : 0u;

    uint start_word = (start_byte & ~15u) >> 2;
    uint end_word = ((end_byte + 15u) & ~15u) >> 2;
    uint word_len = (end_word > start_word) ? (end_word - start_word) : 0u;

    uint4 acc = uint4(0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au);
    acc ^= uint4(
        (lane + 1u) * 0x2545F491u,
        (lane + 17u) * 0x4F6CDD1Du,
        (lane + 37u) * 0x7FEB352Du,
        (lane + 53u) * 0x846CA68Bu
    );

    uint cursor = lane;
    uint bulk_end = word_len & ~255u;
    [loop]
    while (cursor < bulk_end) {
        uint base = start_word + cursor;
        uint4 blk = uint4(
            source_words[base],
            source_words[base + 64u],
            source_words[base + 128u],
            source_words[base + 192u]
        );
        acc ^= blk;
        acc *= uint4(0x2545F491u, 0x4F6CDD1Du, 0x7FEB352Du, 0x846CA68Bu);
        acc = acc.yzwx ^ (acc >> 13);
        cursor += 256u;
    }

    [loop]
    while (cursor < word_len) {
        uint tail_word = source_words[start_word + cursor];
        acc.x ^= tail_word;
        acc = (acc * 0x7FEB352Du) ^ acc.wxyz;
        acc ^= acc >> 14;
        cursor += 64u;
    }

    acc ^= acc >> 16;
    acc *= 0x7FEB352Du;
    acc ^= acc.yzwx;
    acc ^= acc >> 15;
    acc *= 0x846CA68Bu;
    acc ^= acc.zwxy;
    acc ^= acc >> 16;

    lane_digests[lane] = acc;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint half_span = 32u; half_span > 0u; half_span >>= 1) {
        if (lane < half_span) {
            uint4 lhs = lane_digests[lane];
            uint4 rhs = lane_digests[lane + half_span];
            uint4 combined = (lhs ^ rhs.yzwx) * 0x2545F491u + rhs;
            lane_digests[lane] = combined ^ (combined >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u) {
        uint4 digest = lane_digests[0];
        uint digest_base = piece_idx << 2;
        if (op_mode != 0u) {
            uint4 prior = uint4(
                digest_store[digest_base],
                digest_store[digest_base + 1u],
                digest_store[digest_base + 2u],
                digest_store[digest_base + 3u]
            );
            uint flag_idx = (diff_byte_offset >> 2) + group_id.x;
            dirty_flags[flag_idx] = any(digest != prior) ? 1u : 0u;
        }
        if (op_mode != 1u) {
            digest_store[digest_base] = digest.x;
            digest_store[digest_base + 1u] = digest.y;
            digest_store[digest_base + 2u] = digest.z;
            digest_store[digest_base + 3u] = digest.w;
        }
    }
}
"#;

/// Compute shader for in-flight copyback of dirty 64 KiB card-memory pieces
/// (`fetch_pass_layout`). Dispatched immediately behind [`CARD_COMPARE_WIDE`]
/// with a UAV barrier between them. Each threadgroup strides across pieces by
/// `dispatch_groups`: lane 0 checks `dirty_flags`, atomically draws a ring
/// ticket from `ticket_table[0]` when dirty (or records [`INFLIGHT_NONE`]),
/// broadcasts it through `groupshared`, and if the ticket falls within the
/// active `[landed_ticket, landed_ticket + ring_slots)` window all 64 lanes
/// copy the piece's 16-byte-widened dword span into `ring_storage` with
/// warp-coalesced stride-64 loads and stores.
pub(crate) const CARD_FETCH: &str = r#"
static const uint RING_SLOT_DWORDS = 16388u;
static const uint NO_TICKET = 0xFFFFFFFFu;

cbuffer FetchParams : register(b0) {
    uint first_piece;
    uint byte_skew;
    uint copy_bytes;
    uint piece_count;
    uint diff_byte_offset;
    uint landed_ticket;
    uint ring_slots;
    uint dispatch_groups;
};
StructuredBuffer<uint> source_words : register(t0);
RWStructuredBuffer<uint> dirty_flags : register(u0);
RWStructuredBuffer<uint> ticket_table : register(u1);
RWStructuredBuffer<uint> ring_storage : register(u2);
groupshared uint shared_ticket;

[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint lane : SV_GroupIndex) {
    uint result_base = diff_byte_offset >> 2;
    [loop]
    for (uint rel_piece = group_id.x; rel_piece < piece_count; rel_piece += dispatch_groups) {
        if (lane == 0u) {
            uint drawn = NO_TICKET;
            if (dirty_flags[result_base + rel_piece] != 0u) {
                InterlockedAdd(ticket_table[0], 1u, drawn);
            }
            ticket_table[1u + result_base + rel_piece] = drawn;
            shared_ticket = drawn;
        }
        GroupMemoryBarrierWithGroupSync();
        uint claimed = shared_ticket;
        GroupMemoryBarrierWithGroupSync();

        if (claimed != NO_TICKET && (claimed - landed_ticket) < ring_slots) {
            uint piece_idx = first_piece + rel_piece;
            uint raw_lo = piece_idx << 16;
            uint start_byte = (raw_lo > byte_skew) ? (raw_lo - byte_skew) : 0u;
            uint raw_hi = (piece_idx + 1u) << 16;
            uint end_byte = (raw_hi > byte_skew) ? min(raw_hi - byte_skew, copy_bytes) : 0u;

            uint start_word = (start_byte & ~15u) >> 2;
            uint end_word = ((end_byte + 15u) & ~15u) >> 2;
            uint word_len = (end_word > start_word) ? (end_word - start_word) : 0u;
            uint dst_origin = (claimed % ring_slots) * RING_SLOT_DWORDS;

            uint offset = lane;
            uint bulk_end = word_len & ~255u;
            [loop]
            while (offset < bulk_end) {
                uint src_i = start_word + offset;
                uint dst_i = dst_origin + offset;
                ring_storage[dst_i] = source_words[src_i];
                ring_storage[dst_i + 64u] = source_words[src_i + 64u];
                ring_storage[dst_i + 128u] = source_words[src_i + 128u];
                ring_storage[dst_i + 192u] = source_words[src_i + 192u];
                offset += 256u;
            }
            [loop]
            while (offset < word_len) {
                ring_storage[dst_origin + offset] = source_words[start_word + offset];
                offset += 64u;
            }
        }
    }
}
"#;

impl Host {
    /// Makes a command list of the graphics kind, or of the compute kind
    /// when `compute` is set, already closed and without an allocator: the
    /// same state a list is in after [`HostList::give_back`]. It is opened by
    /// [`HostList::reset`].
    #[track_caller]
    pub(crate) fn new_closed_list_for(&self, compute: bool) -> windows::core::Result<HostList> {
        self.counted_list(false, compute)
    }

    /// Captures the live 6-queue submitted fence watermarks (`Direct`, `Compute`,
    /// `Copy`, `AsyncRt`, `DirectStorage`, `DirectStorageZstd`) for Stage `43A`
    /// retirement ticketing.
    ///
    /// Flushes any pending unsignalled copy-queue work (`COPIES_UNSIGNALLED`)
    /// through the leaf `COPY_SIGNAL_LOCK` first so retired resources can never
    /// outrun an unsignalled copy batch.
    pub(crate) fn native_book_submitted_ticket(&self) -> crate::native_book::FenceTicket {
        self.signal_copy_work();
        let direct = self.signalled[crate::queues::MAIN].load(Ordering::Acquire);
        let compute = self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire);
        let copy = self.copy_sent.load(Ordering::Acquire);
        let async_rt = crate::pegasus_async::submitted();
        let ds = crate::hyperion_dstorage::fence_watermarks();
        crate::native_book::FenceTicket::new([
            direct,
            compute,
            copy,
            async_rt,
            ds.primary_submitted,
            ds.zstd_submitted,
        ])
    }

    /// Samples live GPU-completed fence watermarks across all 6 queues.
    pub(crate) fn native_book_completed_marks(&self) -> [u64; crate::native_book::QUEUE_COUNT] {
        // SAFETY: Plain `GetCompletedValue` queries on live `Host` fences.
        let direct = unsafe { self.fences[crate::queues::MAIN].GetCompletedValue() };
        let compute = unsafe { self.fences[crate::queues::COMPUTE].GetCompletedValue() };
        let copy = unsafe { self.copy_fence.GetCompletedValue() };
        let async_rt = if crate::pegasus_async::is_active() {
            crate::pegasus_async::completed()
        } else {
            0
        };
        let ds = crate::hyperion_dstorage::fence_watermarks();
        [
            direct,
            compute,
            copy,
            async_rt,
            ds.primary_completed,
            ds.zstd_completed,
        ]
    }

    /// Advances Stage `43A`'s 6-queue retirement ring on host submission completion.
    pub(crate) fn tick_native_book_fences(&self) {
        if !crate::native_book::enabled() {
            return;
        }
        let completed = self.native_book_completed_marks();
        let _ = crate::native_book::advance_fences(completed);
    }

    /// Advances Stage `43A`'s 6-queue retirement ring and seals the active
    /// `CachedConstHeap` frame epoch at frame present.
    pub(crate) fn on_native_book_frame_present(&self) {
        if !crate::native_book::enabled() {
            return;
        }
        let submitted = self.native_book_submitted_ticket();
        let completed = self.native_book_completed_marks();
        crate::native_book::on_frame_present(submitted, completed);
    }
}

/// The window the swap chain shows its picture in, if there is one now.
fn presentation_window() -> Option<HWND> {
    match SHOWN_IN.load(Ordering::Acquire) {
        0 => None,
        raw => Some(HWND(raw as *mut _)),
    }
}

/// Width and height of `area`, if both are above zero.
fn extent_of(area: &RECT) -> Option<[u32; 2]> {
    let width = u32::try_from(area.right - area.left).unwrap_or(0);
    let height = u32::try_from(area.bottom - area.top).unwrap_or(0);
    (width != 0 && height != 0).then_some([width, height])
}

/// Width and height of the inside of the presentation window. `None` when
/// there is no such window, it is hidden or minimised, or it has no area.
pub(crate) fn shown_client_size() -> Option<[u32; 2]> {
    let window = presentation_window()?;
    // SAFETY: state queries about a window of this process.
    let out_of_sight = unsafe { !IsWindowVisible(window).as_bool() || IsIconic(window).as_bool() };
    if out_of_sight {
        return None;
    }
    let mut inside = RECT::default();
    // SAFETY: the same window, and a rectangle we own.
    unsafe { GetClientRect(window, &mut inside) }.ok()?;
    extent_of(&inside)
}

/// Width and height of the whole monitor the presentation window is on (the
/// nearest one, if it straddles several).
pub(crate) fn shown_monitor_size() -> Option<[u32; 2]> {
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    let window = presentation_window()?;
    let mut about = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: a window of this process, and a structure whose size field
    // is filled in as the call requires.
    let known = unsafe {
        let monitor = MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
        GetMonitorInfoW(monitor, &mut about).as_bool()
    };
    if !known {
        return None;
    }
    extent_of(&about.rcMonitor)
}

/// The vertical DPI of the monitor the presentation window is on, with the
/// height of the window's inside measured in that monitor's own pixels.
/// The overlay (`crate::overlay`) sizes what it draws from these. The
/// question is asked with this thread switched to per-monitor awareness for
/// its duration, because a process that never declared any awareness would
/// otherwise be told 96 and a height scaled to fit it.
pub(crate) fn window_dpi() -> Option<(u32, u32)> {
    use windows::Win32::Graphics::Gdi;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(awareness: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(
            screen: *mut std::ffi::c_void,
            which: u32,
            across: *mut u32,
            down: *mut u32,
        ) -> i32;
    }
    /// The awareness context value for "per monitor, version 2".
    const AWARE_PER_MONITOR_V2: isize = -4;
    /// The kind of DPI asked for: the effective one, as the user scaled it.
    const EFFECTIVE_DPI: u32 = 0;

    let window = presentation_window()?;
    // SAFETY: queries about a window of this process, into locals; the
    // thread's previous awareness goes back before the block ends.
    unsafe {
        let previous = SetThreadDpiAwarenessContext(AWARE_PER_MONITOR_V2);
        let screen = Gdi::MonitorFromWindow(window, Gdi::MONITOR_DEFAULTTONEAREST);
        let [mut across, mut down] = [0u32; 2];
        let dpi_status = GetDpiForMonitor(screen.0, EFFECTIVE_DPI, &mut across, &mut down);
        let mut inside = RECT::default();
        let inside_known = GetClientRect(window, &mut inside).is_ok();
        if previous != 0 {
            SetThreadDpiAwarenessContext(previous);
        }
        let tall = inside.bottom - inside.top;
        let usable = dpi_status >= 0 && down > 0 && inside_known && tall > 0;
        usable.then_some((down, tall as u32))
    }
}

/// Called after every Present of a swap chain. Anything but `S_OK` is
/// written to the log, once per distinct code: when a swap chain shows
/// nothing, its Present result is the only place that says why.
pub(crate) fn note_present_result(result: windows::core::HRESULT) {
    crate::overlay::perf::count_present();
    if result == windows::Win32::Foundation::S_OK {
        return;
    }
    static REPORTED: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    // A panic while the list was held leaves it whole, so a poisoned lock is
    // used as it is.
    let mut reported = match REPORTED.lock() {
        Ok(list) => list,
        Err(poisoned) => poisoned.into_inner(),
    };
    if reported.contains(&result.0) {
        return;
    }
    reported.push(result.0);
    tracing::warn!(
        code = format_args!("{:#010x}", result.0 as u32),
        meaning = %result.message(),
        "swap chain: Present returned something other than S_OK (logged once per code)"
    );
}

#[cfg(test)]
pub(crate) mod wait_test_support;

#[cfg(test)]
pub(crate) mod pix_test_support;

#[cfg(test)]
mod card_shader_tests {
    use super::{CARD_COMPARE_WIDE, CARD_FETCH};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::{PCSTR, s};

    fn compile_cs_5_1(source: &str, name: PCSTR) -> usize {
        let mut bytecode: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let entry_point = s!("main");
        let target_profile = s!("cs_5_1");
        let no_flags = 0u32;
        // SAFETY: `source` and static C strings outlive the FFI call; output slots are local.
        let res = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                name,
                None,
                None,
                entry_point,
                target_profile,
                no_flags,
                no_flags,
                &mut bytecode,
                Some(&mut errors),
            )
        };
        if let Err(err) = res {
            let msg = errors
                .as_ref()
                .map(|blob| {
                    // SAFETY: `blob` is a live `ID3DBlob` returned by `D3DCompile`.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            blob.GetBufferPointer().cast::<u8>(),
                            blob.GetBufferSize(),
                        )
                    };
                    String::from_utf8_lossy(bytes).into_owned()
                })
                .unwrap_or_default();
            panic!("D3DCompile cs_5_1 failed: {err}: {msg}");
        }
        let blob = bytecode.expect("D3DCompile returned S_OK without bytecode");
        // SAFETY: `blob` is valid and owned by this function.
        unsafe { blob.GetBufferSize() }
    }

    #[test]
    fn card_compute_shaders_compile_under_cs_5_1() {
        assert!(compile_cs_5_1(CARD_COMPARE_WIDE, s!("card_compare_wide")) > 0);
        assert!(compile_cs_5_1(CARD_FETCH, s!("card_fetch")) > 0);
    }
}
