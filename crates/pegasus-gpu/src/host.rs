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
    CardClock, note_present_sent, note_presents_landed, say_card_clock, say_presents_ahead,
    submitter_stood, submitter_working,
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
mod buffers;
mod list_pools;
use list_pools::{COPY_LISTS, SMALL_LISTS, Small, keep_copy, keep_small, keep_small_for};
mod copy_counts;
use copy_counts::{
    COPIES_UNSIGNALLED, COPY_CLASSES, COPY_COUNTS, COPY_LIST_COUNT, COPY_SIGNAL_COUNT, COPY_WAITS,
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
#[cfg(feature = "diagnostics")]
pub(crate) use counters::commit_bytes;
pub(crate) use counters::{ALIVE, LISTS, MADE, PREPARING, resident_private_bytes};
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
use swap_chain_settings::{
    BUFFERS, MAX_SWAPCHAIN_LATENCY, OVERSIZED_SWAPCHAIN, PRESENT_SIZE, SHOWN_IN, TEARING,
    WAITABLE_SWAPCHAIN, swap_chain_flags, swap_chain_flags_for,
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
use list_state::{BEHIND_SLOT, HELD_LATELY, LIST_SLOT, PRELUDE_SLOT, Prelude, TextureUse};
pub(crate) use list_state::{HostList, ResubmitMarks};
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
/// `Shadow::card_piece`, and each gets one group of 64 threads.
///
/// Constants, in order: the first piece of the pass; how far into its piece
/// 0 the copy begins; the copy's buffer size in bytes (always a whole
/// number of 64 KiB); the number of pieces; the byte offset of the first
/// piece's dword in `differs`; and the mode. Mode 0 only stores each
/// piece's hash, mode 1 compares with the stored hash, mode 2 compares and
/// then stores. `hashes` keeps 16 bytes per piece, and `differs` gets one
/// dword per piece, 1 when the hash no longer matches.
///
/// Each piece's range is rounded out to 16-byte steps, so a piece can be
/// flagged for bytes just outside the copied range; that only costs a
/// fetch that finds nothing new. The 64 threads stride through the steps
/// and each keeps its own running hash; the group's first thread then adds
/// the 64 hashes up from shared memory. Spreading the loads this way keeps
/// the card's load units busy, where one thread per piece made 4,096
/// dependent loads and took milliseconds. A changed step always changes
/// its thread's running hash, and the final per-thread mixing stops changes
/// in different threads from cancelling in the sum, though, as that mixing
/// is not one-to-one, it does not make a miss impossible.
///
/// It uses dword structured buffers and the root signature from
/// [`compare_pass_layout`] rather than `ByteAddressBuffer` loads
/// and a root signature inside the shader: Wine's own compiler
/// (vkd3d-shader, chosen with `D3DCOMPILER_DLL=`) rejects those; by
/// default Wine loads Microsoft's compiler instead. Whether
/// vkd3d-shader accepts the shared memory and group barrier has not been
/// tried. If the shader fails to compile, `make_card_work` fails and copies
/// are not kept in the card's memory at all.
pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> hashes : register(u0);
RWStructuredBuffer<uint> differs : register(u1);
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(now[w], now[w + 1u], now[w + 2u], now[w + 3u]);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(hashes[hw], hashes[hw + 1u], hashes[hw + 2u], hashes[hw + 3u]);
        differs[(out_at / 4u) + group.x] = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            hashes[hw] = all.x;
            hashes[hw + 1u] = all.y;
            hashes[hw + 2u] = all.z;
            hashes[hw + 3u] = all.w;
        }
    } else {
        hashes[hw] = all.x;
        hashes[hw + 1u] = all.y;
        hashes[hw + 2u] = all.z;
        hashes[hw + 3u] = all.w;
    }
}
"#;

/// Compute shader for the fetch inside a flight ([`inflight_fetch`]). It
/// runs in the same list as the compare, straight after it with a UAV
/// barrier between, one group per piece; when a range has more than 65,535
/// pieces the groups loop over the rest. For a piece the compare flagged in
/// `differs`, the group's first thread draws a ticket from the counter in
/// dword 0 of `table`, and if that ticket gets a slot
/// ([`inflight_gets_slot`]) the whole group copies the piece, cut and
/// rounded exactly as the compare hashed it, into slot `ticket % slots` of
/// `fetched`. Every piece's entry in `table` (at 1 plus its dword index in
/// `differs`) is written either way: its ticket, including one that got no
/// slot (the landing makes the same check against the plan's `landed`), or
/// [`INFLIGHT_NONE`].
///
/// Like [`CARD_COMPARE_WIDE`] it uses dword structured buffers and the root
/// signature from [`fetch_pass_layout`], because Wine's own
/// compiler rejects `ByteAddressBuffer` with a root signature inside the
/// shader.
pub(crate) const CARD_FETCH: &str = r#"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> differs : register(u0);
RWStructuredBuffer<uint> table : register(u1);
RWStructuredBuffer<uint> fetched : register(u2);
groupshared uint ticket;
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs[(out_at / 4u) + i] != 0u) {
                uint k;
                InterlockedAdd(table[0], 1u, k);
                entry = k;
            }
            table[1u + (out_at / 4u) + i] = entry;
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                fetched[d] = now[w];
                fetched[d + 1u] = now[w + 1u];
                fetched[d + 2u] = now[w + 2u];
                fetched[d + 3u] = now[w + 3u];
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
        usable.then(|| (down, tall as u32))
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
