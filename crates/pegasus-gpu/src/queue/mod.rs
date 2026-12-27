//! The title's command queues.
//!
//! A queue object takes the title's submissions, fence signals, fence waits
//! and PIX markers. Work it is given while nothing stands in its way goes to
//! the host at once. After a wait that is not met yet (a fence short of its
//! value, or a list that waits for a value in memory), everything the queue
//! is given lines up behind the wait and goes in order once the wait is met
//! ([`line`]). Presents are in [`present`], bottom-of-pipe writes in
//! [`written`].
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::framewaits::{self, Call};
use crate::submitzones::{self, Place};
use crate::{host, pix};
use pegasus_tracy as tracy;

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};

mod line;
mod present;
mod written;

pub(crate) use line::{PassReleaser, pass_waits, release_held, standing_report};
pub use present::on_present;
pub(crate) use present::presented;
pub(crate) use written::Written;

use line::{Mark, Pending, first_few, lock};

/// What a queue answers `QueryInterface` for: `ID3D12CommandQueue`, then the
/// pageable, device child and object interfaces every resource answers.
const QUEUE_IIDS: [Iid; 4] = {
    let pageable = crate::resource::PAGEABLE_IIDS;
    let command_queue = guid(
        0x0ec8_70a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    );
    [command_queue, pageable[0], pageable[1], pageable[2]]
};

/// `D3D12_COMMAND_QUEUE_DESC` as the title passes it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    list_type: u32,
    priority: i32,
    flags: u32,
    node_mask: u32,
}

/// The console's queue description: the same type and flags, with an engine
/// (or pipe) and a queue index on it where the PC has a priority and a node
/// mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    list_type: u32,
    flags: u32,
    engine: u32,
    index: u32,
}

/// One title queue. The title reads the list type straight after the COM
/// header, so `kind` has to stay at offset 0x10.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What waits behind an unmet wait, oldest first ([`line`]).
    line: Mutex<VecDeque<Pending>>,
    pix: PixTag,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// A queue's name on its host queue's PIX event stack. Several title queues
/// share one host queue, so each one's open events are told apart by `id`
/// and closed by it when the queue goes away.
struct PixTag {
    id: u64,
    /// The host queue's stack holds something of this queue's: an open event
    /// or a begin it turned away for depth.
    open: AtomicBool,
}

impl PixTag {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            open: AtomicBool::new(false),
        }
    }

    /// Runs a begin; marks the tag open if the stack kept track of it.
    fn begin(&self, push: impl FnOnce(u64) -> crate::pix::BeginOutcome) {
        if push(self.id).holds_state() {
            self.open.store(true, Ordering::Release);
        }
    }

    /// Runs an end, if the stack holds anything of this queue's.
    fn end(&self, pop: impl FnOnce(u64)) {
        if self.open.load(Ordering::Acquire) {
            pop(self.id);
        }
    }

    /// Clears the tag; runs `close` with the id if it was open.
    fn forget(&mut self, close: impl FnOnce(u64)) {
        let was_open = std::mem::replace(self.open.get_mut(), false);
        if was_open {
            close(self.id);
        }
    }
}

impl Queue {
    /// Closes what the queue left open on its host queue's PIX stack, if a
    /// host exists in `cell`. Never makes one: a queue going away is no
    /// reason to start D3D12.
    fn close_pix(&mut self, cell: &std::sync::OnceLock<Option<crate::host::Host>>) {
        let kind = self.kind;
        self.pix.forget(|id| {
            if let Some(live) = host::initialized(cell) {
                live.queue_pix_drop_owner(kind, id);
            }
        });
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.close_pix(host::host_slot());
    }
}

/// A pass over the lines after a call of the title's on a queue that may
/// have met a wait or added something to a line.
fn after_queue_call() {
    line::release_held(PassReleaser::QueueCall);
}

/// The queue behind a title pointer.
fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: only queue methods call this, with their own object.
    unsafe { &*this.cast::<Queue>() }
}

// ---- creation and lifetime ----

/// Device method `CreateCommandQueue`.
pub(crate) extern "system" fn create(
    _device: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description or null.
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "queues: a title queue was created");
    let table = if crate::device::newer() {
        &NEWER_TABLE
    } else {
        &OLDER_TABLE
    };
    let made = Box::new(Queue {
        object: Object::new(table),
        kind: desc.list_type,
        desc,
        line: Mutex::new(VecDeque::new()),
        pix: PixTag::new(),
    });
    object::hand_out(QUEUE, made, iid, &QUEUE_IIDS, out)
}

/// Device method `CreateCommandQueueX`. The host chooses its own engines, so
/// the queue is made from the PC fields the console description shares.
pub(crate) extern "system" fn create_x(
    device: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description or null.
    let Some(&console) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?console, "queues: a title queue was created from a console description");
    let pc = QueueDesc {
        list_type: console.list_type,
        flags: console.flags,
        priority: 0,
        node_mask: 1,
    };
    create(device, &pc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &QUEUE_IIDS).then_some(this);
    object::answer(QUEUE, iid, found, out)
}

/// `Release`. The last reference frees the queue while it may still be on
/// the list of standing queues ([`line`]). Readers of that list hold either
/// the pass lock or the list's own lock, so the last release takes both (the
/// pass lock first, as a pass does), takes the queue off the list and frees
/// it before letting go of either.
extern "system" fn release(this: This) -> u32 {
    let mut took_pass = false;
    let left = object::release_boxed_held::<Queue, _>(this, || {
        let pass = line::take_pass(PassReleaser::QueueCall);
        took_pass = true;
        let standing = line::remove_standing(this);
        (pass, standing)
    });
    // A pass that found the lock taken by this release left a request to
    // look again; this release answers it.
    if took_pass && line::look_again_asked() {
        after_queue_call();
    }
    left
}

// ---- submissions ----

/// `ExecuteCommandLists`.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _timing = framewaits::call(Call::Execute);
    let Some(device) = host::host() else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                count,
                "queues: lists were submitted, but there is no host device to run them"
            );
        }
        return;
    };
    // SAFETY: the title passes `count` list pointers.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    tracy::title_thread_name("title: submits");
    let _zone = submitzones::enter(Place::Queue);
    #[cfg(feature = "diagnostics")]
    {
        let kind = if this.is_null() {
            u32::MAX
        } else {
            queue(this).kind
        };
        let parts = lists.iter().flat_map(|&each| crate::list::host_parts(each));
        crate::passes::submitted(this as usize, kind, parts);
    }
    if this.is_null() {
        run_without_queue(device, lists);
    } else {
        submit(this, device, lists);
    }
}

/// A submission made with no queue object: it runs on the graphics host
/// queue at once. Nothing can hold it, since only a queue object holds.
fn run_without_queue(device: &host::Host, lists: &[This]) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(0, || {
        format!(
            "SUBMIT without a queue, not held, lists {:?}",
            named_lists(lists)
        )
    });
    let runs: Vec<_> = lists
        .iter()
        .flat_map(|&each| crate::list::host_lists_of(each))
        .collect();
    device.execute_on(&runs, crate::queues::MAIN);
    crate::list::tables_done(lists);
    // A bottom-of-pipe write of these lists may be a fence another queue
    // waits for.
    after_queue_call();
}

/// The lists by the names the frame's other capture lines use: their host
/// sides' addresses.
#[cfg(feature = "diagnostics")]
fn named_lists(lists: &[This]) -> Vec<String> {
    lists
        .iter()
        .map(|&l| {
            crate::list::host_list(l).map_or_else(
                || format!("title {l:?}"),
                |h| format!("{:#x}", std::ptr::from_ref(h) as usize),
            )
        })
        .collect()
}

/// A submission to a queue object.
///
/// The title's lists are cut at their waits for memory values
/// (`crate::list::cut_list`). When the queue stands at nothing, the lists in
/// front of the first one that waits go to the host now. The rest becomes
/// parts, each its waits followed by its lists, which go to the back of the
/// queue's line; a pass ([`line`]) then sends what it can.
///
/// Holding whole submissions, or whole lists, behind their first wait made
/// queues wait for each other: the title's lists are chains of jobs with a
/// wait for another queue's progress in the middle, so two lists could each
/// stand behind a write the other had not reached, and only the forced pass
/// at the present moved them (seconds per frame before the cut).
fn submit(this: This, device: &host::Host, batch: &[This]) {
    let ours = queue(this);
    let line_empty = lock(&ours.line).is_empty();
    let first_waiting = || batch.iter().position(|&each| crate::list::cut_list(each));
    let now = if line_empty {
        first_waiting().unwrap_or(batch.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        format!(
            "SUBMIT queue kind {} lists {:?}: {now} sent at once, the rest held part by part: {}",
            ours.kind,
            named_lists(batch),
            now < batch.len()
        )
    });
    let (ahead, behind) = batch.split_at(now);
    if !ahead.is_empty() {
        if host::sending_ahead() {
            // Sent without waiting for the card: the host sides move out of
            // the title's lists (which the title may reset at once) and come
            // back with their table slots when the host settles them.
            let (moved, order) = crate::list::detach(ahead);
            device.execute_late(moved, order, crate::queues::for_kind(ours.kind), [0; 2]);
        } else {
            let runs: Vec<_> = ahead
                .iter()
                .flat_map(|&each| crate::list::host_lists_of(each))
                .collect();
            device.execute_on(&runs, crate::queues::for_kind(ours.kind));
            // They have run, so their descriptor table slots can be reused
            // now rather than at the title's reset; keeping them until then
            // ran the table ring dry.
            crate::list::tables_done(ahead);
        }
    }
    // Frame generation for the next present goes by the upscaler dispatch in
    // this submission, whether its list ran now or waits in the line: the
    // present sends everything still waiting before it shows the frame.
    crate::dlssfg::submitted(batch, crate::queues::for_kind(ours.kind));
    if !behind.is_empty() {
        let parts = crate::list::detach_parts(behind);
        static PARTED: AtomicU64 = AtomicU64::new(0);
        if first_few(&PARTED, 8) {
            tracing::debug!(
                kind = ours.kind,
                lists = batch.len(),
                sent_now = now,
                parts = parts.len(),
                waits = parts.iter().map(|(w, _, _)| w.len()).sum::<usize>(),
                "queues: a submission whose lists wait for memory values joins its queue's line in parts"
            );
        }
        {
            let mut queued = lock(&ours.line);
            for (waits, moved, order) in parts {
                queued.extend(waits.into_iter().map(Pending::Memory));
                queued.push_back(Pending::Lists {
                    lists: moved,
                    order,
                    follows: [0; 2],
                });
            }
        }
        line::stand(this);
    }
    // What was sent may meet another queue's wait, and the parts just added
    // may be free to go already.
    after_queue_call();
}

/// `ExecuteCommandListsX`: a submission tagged with its frame token and
/// flags. Frames are paced elsewhere, so it is an ordinary submission.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}

// ---- fences ----

/// `Signal`.
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _zone = submitzones::enter(Place::Signal);
    let _timing = framewaits::call(Call::Signal);
    let fence_at = fence as usize;
    framewaits::signalled(fence_at, value);
    // A queue with a line signals after everything in it.
    let queued = line::join_if_standing(this, || Pending::Signal {
        fence: fence_at,
        value,
    });
    // Behind work sent to the card and not yet settled, the host sets the
    // fence when that work is; with neither, it is set now.
    if queued || host::late_signal(fence_at, value) {
        S_OK
    } else {
        crate::fence::signal(fence, value)
    }
}

/// `SignalX`: a signal with top- and bottom-of-pipe sync settings, which
/// change nothing here.
extern "system" fn signal_x(
    this: This,
    fence: This,
    value: u64,
    _bottom_sync: *const u8,
    _top_sync: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}

/// `Wait`: the queue runs nothing more until `fence` reaches `value`. This
/// is how the title orders its queues (the compute queue waits for depth the
/// graphics queue draws). A value the fence has reached, with nothing in the
/// line, is no wait at all; otherwise the wait joins the line and holds what
/// follows it until a signal or a list's bottom-of-pipe write moves the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _zone = submitzones::enter(Place::Wait);
    let _timing = framewaits::call(Call::Wait);
    if this.is_null() {
        return S_OK;
    }
    let ours = queue(this);
    let reached = crate::fence::value(fence);
    static ASKED: AtomicU64 = AtomicU64::new(0);
    if first_few(&ASKED, 8) {
        tracing::debug!(
            kind = ours.kind,
            reached,
            value,
            "queues: a title queue waits for a fence"
        );
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        format!(
            "WAIT queue kind {} for fence {fence:?} to reach {value} (at {reached})",
            ours.kind
        )
    });
    let behind_wait = {
        let mut queued = lock(&ours.line);
        let must_wait = reached < value || !queued.is_empty();
        if must_wait {
            queued.push_back(Pending::Fence {
                fence: fence as usize,
                value,
            });
        }
        must_wait
    };
    if behind_wait {
        static STOOD: AtomicU64 = AtomicU64::new(0);
        if first_few(&STOOD, 8) {
            tracing::debug!(
                kind = ours.kind,
                reached,
                value,
                "queues: the fence is short of the value, so the queue holds what follows"
            );
        }
        line::stand(this);
        // The fence may have got there in the meantime.
        after_queue_call();
    }
    S_OK
}

/// `GetTimestampFrequency`: ticks per second of [`Written::GpuClock`].
extern "system" fn ticks_per_second(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: not null; the title passes room for a u64.
    unsafe { out.write(written::GPU_TICKS_PER_SECOND) };
    S_OK
}

// ---- PIX markers ----

/// `SetMarker`.
extern "system" fn pix_marker(this: This, meta: u32, bytes: *const c_void, len: u32) {
    // SAFETY: the title passes `len` readable bytes at `bytes`, or nothing.
    let decoded = unsafe { pix::decode_marker_ptr(pix::EventKind::SetMarker, meta, bytes, len) };
    if let Some(found) = decoded {
        mark(this, found);
    }
}

/// `BeginEvent`.
extern "system" fn pix_begin(this: This, meta: u32, bytes: *const c_void, len: u32) {
    // SAFETY: as in `pix_marker`.
    let decoded = unsafe { pix::decode_marker_ptr(pix::EventKind::BeginEvent, meta, bytes, len) };
    if let Some(found) = decoded {
        mark(this, found);
    }
}

/// `EndEvent`.
extern "system" fn pix_end(this: This) {
    if pix::enabled() {
        mark(this, pix::DecodedMarker::closing());
    }
}

/// `InsertGpuMarker` (newer layout only).
extern "system" fn pix_gpu_marker(this: This, code: u8, bytes: *const c_void, len: u32) {
    // SAFETY: as in `pix_marker`.
    let decoded = unsafe { pix::decode_gpu_marker_ptr(code, bytes, len) };
    if let Some(found) = decoded {
        mark(this, found);
    }
}

/// `InsertTimingMarker` (newer layout only): logged, not forwarded.
extern "system" fn pix_timing_marker(_: This, code: u8) {
    if !pix::enabled() {
        return;
    }
    pix::log_timing_marker("queue", code);
}

fn mark(this: This, decoded: pix::DecodedMarker) {
    let forward = pix::forward_enabled();
    mark_with(this, decoded, forward, send_mark);
}

/// Logs a marker and, when markers are forwarded, sends it to the host now
/// with `send`, or puts it in the queue's line if the queue stands at a wait
/// so it keeps its place among the queue's work.
fn mark_with(
    this: This,
    decoded: pix::DecodedMarker,
    forward: bool,
    send: impl FnOnce(&Queue, Mark),
) {
    pix::log_marker("queue", &decoded);
    if this.is_null() || !forward {
        return;
    }
    let ours = queue(this);
    let mark = Mark::from(decoded);
    {
        let mut queued = lock(&ours.line);
        if !queued.is_empty() {
            queued.push_back(Pending::Mark(mark));
            return;
        }
    }
    send(ours, mark);
}

/// Sends a marker to the host queue the title queue runs on.
fn send_mark(ours: &Queue, mark: Mark) {
    let Some(device) = host::host() else {
        return;
    };
    let kind = ours.kind;
    match mark {
        Mark::Point(name) => device.queue_pix_set_marker(kind, &name),
        Mark::Open(name) => ours
            .pix
            .begin(|id| device.begin_queue_pix_event(kind, id, &name)),
        Mark::Close => ours.pix.end(|id| device.queue_pix_end_event(kind, id)),
    }
}

// ---- the rest of the methods ----

/// `SuspendX`: the title calls it on its way to being suspended (window
/// closed). Work sent to the card is settled so the queue is idle, as a
/// suspended queue is. Before the slot existed the title got `E_NOTIMPL`
/// and a warning on every exit.
extern "system" fn suspend_x(_: This) -> HRESULT {
    host::settle_before_suspend();
    S_OK
}

/// `ResumeX`: [`suspend_x`] stopped nothing, so there is nothing to restart.
extern "system" fn resume_x(_: This) -> HRESULT {
    S_OK
}

/// `GetDesc`.
extern "system" fn get_desc(this: This, out: *mut QueueDesc) {
    if out.is_null() {
        return;
    }
    // SAFETY: not null; the title passes room for a description.
    unsafe { out.write(queue(this).desc) };
}

// ---- method tables ----

/// The methods by their slot in the older titles' layout: IUnknown (3),
/// ID3D12Object (4), ID3D12DeviceChild (1), then the queue's own, the twelve
/// the PC has followed by the console's. Slot 29, `CopyPageMappingsBatchX`,
/// is left to the missing-method report: the title's streaming pager calls
/// it, and that pager does not run (`crate::pager`).
const BY_OLDER_SLOT: [(usize, *const ()); 16] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()),
    (10, execute as *const ()),
    (11, pix_marker as *const ()),
    (12, pix_begin as *const ()),
    (13, pix_end as *const ()),
    (14, signal as *const ()),
    (15, wait as *const ()),
    (16, ticks_per_second as *const ()),
    (21, suspend_x as *const ()),
    (22, resume_x as *const ()),
    (26, get_desc as *const ()),
    (30, present::present as *const ()),
    (32, signal_x as *const ()),
    (33, execute_x as *const ()),
];

/// Newer titles' queues have `InsertGpuMarker` and `InsertTimingMarker` at
/// slots 14 and 15, right after `EndEvent`, and every method from `Signal`
/// on sits two slots later. Seen in the title's own calls: `Signal` at
/// 0x80, the timestamp frequency at 0x90, suspend and resume at 0xb8 and
/// 0xc0, `PresentX` at 0x100 and the frame-tagged submission at 0x118.
const NEWER_ONLY: [(usize, *const ()); 2] = [
    (14, pix_gpu_marker as *const ()),
    (15, pix_timing_marker as *const ()),
];

const fn in_newer_layout(older: usize) -> usize {
    match older {
        0..14 => older,
        _ => older + 2,
    }
}

/// The table, 38 slots long (the newer layout's length, to 0x128), so a call
/// to a method we lack is answered and reported instead of running off the
/// end of the table.
const fn method_table(newer: bool) -> [*const (); 38] {
    let mut table = object::d3d12_object(object::missing_table::<QUEUE, 38>());
    let mut n = 0;
    while n < BY_OLDER_SLOT.len() {
        let (older, method) = BY_OLDER_SLOT[n];
        let at = if newer { in_newer_layout(older) } else { older };
        table[at] = method;
        n += 1;
    }
    if newer {
        let mut n = 0;
        while n < NEWER_ONLY.len() {
            table[NEWER_ONLY[n].0] = NEWER_ONLY[n].1;
            n += 1;
        }
    }
    table
}

static OLDER_TABLE: Table<38> = Table(method_table(false));
static NEWER_TABLE: Table<38> = Table(method_table(true));

#[cfg(test)]
mod checks;
#[cfg(test)]
mod pins;
