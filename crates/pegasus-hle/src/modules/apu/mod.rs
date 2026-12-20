//! Xbox hardware Opus & pitch-conversion runtime (`xapu.dll`).
//!
//! Titles open a connection for one of three processing modes (raw 48 kHz Opus
//! decoding, Opus decode plus variable-pitch sample-rate conversion, or float
//! PCM pitch conversion), receive a shared working slab and optional Win32
//! result event, enqueue per-stream commands (`Activate`, `Process`, `Reset`,
//! `Notify`, `Deactivate`), and dequeue matching `ApuResult` records in order.
//!
//! By default commands run synchronously on the caller's audio thread (saving
//! CPU scheduling contention on 8-core rigs). Setting `PEGASUS_ASYNC_APU=1`
//! enables a static-sharded worker pool (`stream % N`) hardened with MMCSS
//! real-time priority while preserving strict per-stream FIFO execution.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod pipeline;
mod resampler;

#[cfg(test)]
mod tests;

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::{
    Foundation::{CloseHandle, HANDLE},
    System::Threading::{CreateEventW, SetEvent},
};

use super::{
    xasync::E_INVALIDARG,
    xgameruntime::{HRESULT, S_OK},
};
use crate::{HleModule, hle_export};
use pipeline::StreamProcessor;
use resampler::OpusScratch;

const HR_E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const HR_E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const APU_E_QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// Returned by `XApuDequeueResult` while no completed results are ready.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const APU_E_INVALID_CMD: HRESULT = 0x8AC8_1002_u32 as i32;
const APU_E_INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const APU_E_ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const APU_E_BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

const MODE_OPUS_DECODE: u32 = 1;
const MODE_OPUS_SRC: u32 = 2;
const MODE_PCM_SRC: u32 = 3;

const OP_ACTIVATE: u32 = 1;
const OP_DEACTIVATE: u32 = 2;
const OP_PROCESS: u32 = 3;
const OP_NOTIFY: u32 = 4;
const OP_RESET: u32 = 5;

const CMD_OPT_SIGNAL: u32 = 1;
const CMD_OPT_FLUSH: u32 = 2;
const CMD_OPT_DECODER_ONLY: u32 = 4;

const CONN_OPT_PLANAR_IN: u32 = 2;
const CONN_OPT_PLANAR_OUT: u32 = 4;
const CONN_OPT_EVENT: u32 = 8;

const STATE_OUTPUT_READY: u32 = 1;
const STATE_NEED_INPUT: u32 = 2;
const STATE_MORE_OUTPUT: u32 = 4;

const ASYNC_WORKER_CAP: usize = 3;

fn unpoisoned<T>(mu: &Mutex<T>) -> MutexGuard<'_, T> {
    mu.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn async_pool_enabled() -> bool {
    static ASYNC_MODE: OnceLock<bool> = OnceLock::new();
    *ASYNC_MODE.get_or_init(|| {
        let on = pegasus_core::env::var("PEGASUS_ASYNC_APU")
            .ok()
            .is_some_and(|raw| {
                let tok = raw.trim();
                tok == "1" || tok.eq_ignore_ascii_case("on") || tok.eq_ignore_ascii_case("true")
            });
        tracing::info!(
            on,
            workers = ASYNC_WORKER_CAP,
            "apu: async sharded worker pool configuration (PEGASUS_ASYNC_APU)"
        );
        on
    })
}

// ---------------------------------------------------------------------------
// Console ABI Structures (`xapu.h`)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: pointer fields echo caller buffer addresses and are never dereferenced after creation.
unsafe impl Send for ApuResult {}

impl Default for ApuResult {
    fn default() -> Self {
        // SAFETY: `ApuResult` is a `#[repr(C, packed)]` plain-old-data ABI struct;
        // zeroed bytes yield valid zero integers, `0.0` float, and null pointers.
        unsafe { std::mem::zeroed() }
    }
}

// ---------------------------------------------------------------------------
// Connection Management, Command Dispatch & Optional Sharded Async Workers
// ---------------------------------------------------------------------------

struct ResultBroker {
    in_flight: Vec<u32>,
    completed: VecDeque<ApuResult>,
    enqueued_total: u32,
    dequeued_total: u32,
}

struct ConnectionCore {
    options: u32,
    mode: u32,
    block_frames: usize,
    event_handle: usize,
    broker: Mutex<ResultBroker>,
}

enum CommandOp {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset { decoder_only: bool },
    Notify,
    Process(Process),
}

struct WorkItem {
    id: CommandId,
    op: CommandOp,
    #[cfg(feature = "diagnostics")]
    conn_key: usize,
}

// SAFETY: pointers inside `Process` point into the connection slab which lives
// until `XApuDisconnect` joins all workers, and callers never reuse slots until dequeue.
unsafe impl Send for WorkItem {}

struct ShardMailbox {
    items: VecDeque<WorkItem>,
    stop: bool,
}

struct ShardedWorkers {
    mailboxes: Vec<Arc<(Mutex<ShardMailbox>, Condvar)>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

struct InlineExecutor {
    streams: Vec<Option<StreamProcessor>>,
    scratch: OpusScratch,
}

enum Dispatcher {
    Inline(Mutex<InlineExecutor>),
    Sharded(ShardedWorkers),
}

pub struct Connection {
    slab: *mut u8,
    slab_layout: Layout,
    event: HANDLE,
    max_cmds_per_stream: u32,
    core: Arc<ConnectionCore>,
    dispatcher: Dispatcher,
}

fn log_command_outcome(id: &CommandId, mode: u32, res: &ApuResult) {
    static LOGGED_FIRST_OK: AtomicBool = AtomicBool::new(false);
    static ERR_BUDGET: AtomicU32 = AtomicU32::new(0);

    let (op_kind, stream_idx, err) = (id.kind, id.stream, res.error);
    let (frames, in_len, in_ptr) = (res.frames, res.input_length, res.input);
    if err == S_OK {
        if op_kind == OP_PROCESS && frames > 0 && !LOGGED_FIRST_OK.swap(true, Ordering::Relaxed) {
            tracing::info!(mode, frames, in_len, "apu: decoded first audio packet");
        }
        return;
    }
    if ERR_BUDGET.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let preview: Vec<u8> = if in_ptr.is_null() || in_len == 0 {
        Vec::new()
    } else {
        // SAFETY: input slice inside live connection memory.
        unsafe { std::slice::from_raw_parts(in_ptr, (in_len as usize).min(8)) }.to_vec()
    };
    tracing::warn!(
        mode,
        stream_idx,
        op_kind,
        error = format_args!("{err:#x}"),
        in_len,
        preview = format_args!("{preview:02x?}"),
        "apu: command returned error (first 16 logged)"
    );
}

#[cfg(feature = "diagnostics")]
fn trace_opus_stream(conn_key: usize, stream: usize, frames: Option<u32>) {
    use std::collections::BTreeMap;
    use std::time::Instant;

    struct Tracker {
        last_log: Option<Instant>,
        totals: BTreeMap<(usize, usize), u64>,
    }
    static TRACKER: Mutex<Tracker> = Mutex::new(Tracker {
        last_log: None,
        totals: BTreeMap::new(),
    });

    let Some(interval_ms) = super::audio::voice_log_interval_ms() else {
        return;
    };
    let mut state = unpoisoned(&TRACKER);
    let key = (conn_key, stream);
    match frames {
        None => {
            state.totals.remove(&key);
            return;
        }
        Some(n) => {
            *state.totals.entry(key).or_default() += u64::from(n);
        }
    }
    if state
        .last_log
        .is_some_and(|t| t.elapsed().as_millis() < interval_ms)
    {
        return;
    }
    state.last_log = Some(Instant::now());
    for (&(conn, st), &count) in &state.totals {
        tracing::info!(
            connection = format_args!("{conn:#x}"),
            stream = st,
            frames = count,
            "apu: Opus stream progress"
        );
    }
}

fn run_work_item(
    core: &ConnectionCore,
    slot: &mut Option<StreamProcessor>,
    scratch: &mut OpusScratch,
    item: WorkItem,
) -> ApuResult {
    let id = item.id;
    let stream_idx = id.stream as usize;
    let mut result = ApuResult {
        id,
        error: S_OK,
        pitch: 1.0,
        ..Default::default()
    };

    match item.op {
        CommandOp::Activate {
            channels,
            start_pitch,
        } => {
            tracing::debug!(
                stream = stream_idx,
                channels,
                mode = core.mode,
                "apu: activating stream"
            );
            match slot {
                Some(_) => result.error = APU_E_ALREADY_ACTIVE,
                None => match StreamProcessor::open(core.mode, channels, start_pitch) {
                    Some(proc) => *slot = Some(proc),
                    None => {
                        tracing::warn!(
                            stream = stream_idx,
                            channels,
                            mode = core.mode,
                            "apu: unsupported stream channel configuration"
                        );
                        result.error = E_INVALIDARG;
                    }
                },
            }
        }
        CommandOp::Deactivate => {
            slot.take();
            #[cfg(feature = "diagnostics")]
            trace_opus_stream(item.conn_key, stream_idx, None);
        }
        CommandOp::Reset { decoder_only } => {
            if let Some(proc) = slot.as_mut() {
                proc.reset_pipeline(decoder_only);
            }
        }
        CommandOp::Notify => {}
        CommandOp::Process(req) => {
            if let Some(proc) = slot.as_mut() {
                proc.process_command(core.options, core.block_frames, &req, scratch, &mut result);
            } else {
                result.error = APU_E_INVALID_STREAM;
            }
            #[cfg(feature = "diagnostics")]
            trace_opus_stream(item.conn_key, stream_idx, Some(result.frames));
        }
    }

    log_command_outcome(&id, core.mode, &result);
    result
}

fn start_sharded_workers(core: &Arc<ConnectionCore>, stream_count: usize) -> ShardedWorkers {
    let worker_count = stream_count.clamp(1, ASYNC_WORKER_CAP);
    let mut mailboxes = Vec::with_capacity(worker_count);
    let mut threads = Vec::with_capacity(worker_count);

    for shard_id in 0..worker_count {
        let mailbox = Arc::new((
            Mutex::new(ShardMailbox {
                items: VecDeque::new(),
                stop: false,
            }),
            Condvar::new(),
        ));
        let mb_clone = Arc::clone(&mailbox);
        let core_clone = Arc::clone(core);
        let shard_slots = stream_count.div_ceil(worker_count);

        let handle = std::thread::Builder::new()
            .name(format!("pegasus-apu-{shard_id}"))
            .spawn(move || {
                let _rt = crate::audio_rt::AudioRtGuard::enter("pegasus-apu-worker", None);
                let mut local_streams: Vec<Option<StreamProcessor>> =
                    (0..shard_slots).map(|_| None).collect();
                let mut scratch = OpusScratch::new();
                let mut pending = Vec::new();
                let mut done = Vec::new();

                loop {
                    {
                        let mut guard = unpoisoned(&mb_clone.0);
                        while guard.items.is_empty() && !guard.stop {
                            guard = mb_clone.1.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.items.is_empty() && guard.stop {
                            break;
                        }
                        pending.extend(guard.items.drain(..));
                    }

                    done.clear();
                    for item in pending.drain(..) {
                        let wants_signal = (item.id.options & CMD_OPT_SIGNAL) != 0;
                        let local_idx = (item.id.stream as usize) / worker_count;
                        let res = run_work_item(
                            &core_clone,
                            &mut local_streams[local_idx],
                            &mut scratch,
                            item,
                        );
                        done.push((res, wants_signal));
                    }

                    let mut pulse_event = false;
                    {
                        let mut broker = unpoisoned(&core_clone.broker);
                        for (res, sig) in done.drain(..) {
                            broker.completed.push_back(res);
                            pulse_event |= sig;
                        }
                    }
                    if pulse_event && core_clone.event_handle != 0 {
                        // SAFETY: event stays open until after worker join in `XApuDisconnect`.
                        unsafe { SetEvent(core_clone.event_handle as HANDLE) };
                    }
                }
            })
            .expect("spawn pegasus-apu shard thread");

        mailboxes.push(mailbox);
        threads.push(handle);
    }

    ShardedWorkers { mailboxes, threads }
}

fn open_connection(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
    use_async_pool: bool,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: validated non-null input descriptor.
    let cfg = unsafe { &*input };
    if !(1..=500).contains(&cfg.streams)
        || !(1..=16).contains(&cfg.commands_per_stream)
        || cfg.memory == 0
    {
        return E_INVALIDARG;
    }

    match (cfg.process, cfg.frames_per_output) {
        (MODE_OPUS_DECODE, 0) => {}
        (MODE_OPUS_SRC | MODE_PCM_SRC, 256 | 480 | 512 | 960 | 1024) => {}
        (MODE_OPUS_DECODE | MODE_OPUS_SRC | MODE_PCM_SRC, _) => return E_INVALIDARG,
        (unknown, _) => {
            tracing::warn!(mode = unknown, "apu: unrecognized processing mode");
            return HR_E_NOTIMPL;
        }
    }

    let Ok(slab_layout) = Layout::from_size_align(cfg.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: `cfg.memory > 0`.
    let slab = unsafe { std::alloc::alloc_zeroed(slab_layout) };
    if slab.is_null() {
        return HR_E_OUTOFMEMORY;
    }

    let event = if (cfg.options & CONN_OPT_EVENT) != 0 {
        // SAFETY: unnamed auto-reset Win32 event.
        let ev = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if ev.is_null() {
            // SAFETY: free slab allocated above.
            unsafe { std::alloc::dealloc(slab, slab_layout) };
            return HR_E_OUTOFMEMORY;
        }
        ev
    } else {
        std::ptr::null_mut()
    };

    let stream_count = cfg.streams as usize;
    tracing::info!(
        streams = stream_count,
        memory = cfg.memory,
        options = cfg.options,
        async_workers = if use_async_pool {
            stream_count.clamp(1, ASYNC_WORKER_CAP)
        } else {
            0
        },
        "apu: opened xapu.dll connection"
    );

    let core = Arc::new(ConnectionCore {
        options: cfg.options,
        mode: cfg.process,
        block_frames: cfg.frames_per_output as usize,
        event_handle: event as usize,
        broker: Mutex::new(ResultBroker {
            in_flight: vec![0; stream_count],
            completed: VecDeque::new(),
            enqueued_total: 0,
            dequeued_total: 0,
        }),
    });
    let dispatcher = if use_async_pool {
        Dispatcher::Sharded(start_sharded_workers(&core, stream_count))
    } else {
        Dispatcher::Inline(Mutex::new(InlineExecutor {
            streams: (0..stream_count).map(|_| None).collect(),
            scratch: OpusScratch::new(),
        }))
    };

    let conn = Box::new(Connection {
        slab,
        slab_layout,
        event,
        max_cmds_per_stream: cfg.commands_per_stream,
        core,
        dispatcher,
    });
    // SAFETY: both `output` and `handle` checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: slab.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(conn));
    }
    S_OK
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    open_connection(input, output, handle, async_pool_enabled())
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: transfers ownership of a connection created by `XApuConnect`.
    let conn = unsafe { Box::from_raw(handle) };
    if let Dispatcher::Sharded(pool) = conn.dispatcher {
        for mb in &pool.mailboxes {
            unpoisoned(&mb.0).stop = true;
            mb.1.notify_one();
        }
        for t in pool.threads {
            let _ = t.join();
        }
    }
    if !conn.event.is_null() {
        // SAFETY: owned Win32 event; all workers have exited.
        unsafe { CloseHandle(conn.event) };
    }
    // SAFETY: slab allocated in `open_connection`; all workers have exited.
    unsafe { std::alloc::dealloc(conn.slab, conn.slab_layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: validated connection handle and packed command header.
    let (conn, id) = unsafe { (&*handle, command.read_unaligned()) };
    let op = match id.kind {
        OP_ACTIVATE => {
            // SAFETY: activate command payload layout.
            let act = unsafe { command.cast::<Activate>().read_unaligned() };
            CommandOp::Activate {
                channels: act.channels,
                start_pitch: act.start_pitch,
            }
        }
        OP_DEACTIVATE => CommandOp::Deactivate,
        OP_RESET => CommandOp::Reset {
            decoder_only: (id.options & CMD_OPT_DECODER_ONLY) != 0,
        },
        OP_NOTIFY => CommandOp::Notify,
        OP_PROCESS => {
            // SAFETY: process command payload layout.
            let proc_cmd = unsafe { command.cast::<Process>().read_unaligned() };
            CommandOp::Process(proc_cmd)
        }
        _ => return APU_E_INVALID_CMD,
    };

    let stream = id.stream as usize;
    let total_seen = {
        let mut broker = unpoisoned(&conn.core.broker);
        if stream >= broker.in_flight.len() {
            return APU_E_INVALID_STREAM;
        }
        if broker.in_flight[stream] >= conn.max_cmds_per_stream {
            return APU_E_QUEUE_FULL;
        }
        broker.in_flight[stream] += 1;
        broker.enqueued_total = broker.enqueued_total.wrapping_add(1);
        broker.enqueued_total
    };
    if !total.is_null() {
        // SAFETY: optional output parameter validated non-null.
        unsafe { total.write(total_seen) };
    }

    let item = WorkItem {
        id,
        op,
        #[cfg(feature = "diagnostics")]
        conn_key: handle as usize,
    };
    match &conn.dispatcher {
        Dispatcher::Inline(exec_mu) => {
            let wants_signal = (item.id.options & CMD_OPT_SIGNAL) != 0;
            let res = {
                let mut exec = unpoisoned(exec_mu);
                let ex = &mut *exec;
                run_work_item(&conn.core, &mut ex.streams[stream], &mut ex.scratch, item)
            };
            unpoisoned(&conn.core.broker).completed.push_back(res);
            if wants_signal && !conn.event.is_null() {
                // SAFETY: live connection event handle.
                unsafe { SetEvent(conn.event) };
            }
        }
        Dispatcher::Sharded(pool) => {
            let shard = stream % pool.mailboxes.len();
            let mb = &pool.mailboxes[shard];
            unpoisoned(&mb.0).items.push_back(item);
            mb.1.notify_one();
        }
    }
    S_OK
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: live connection handle from `XApuConnect`.
    let mut broker = unpoisoned(&unsafe { &*handle }.core.broker);
    let Some(res) = broker.completed.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = res.id.stream as usize;
    broker.in_flight[stream] -= 1;
    broker.dequeued_total = broker.dequeued_total.wrapping_add(1);
    // SAFETY: caller provides room for one packed `ApuResult`.
    unsafe { out.write_unaligned(res) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: live connection handle from `XApuConnect`.
    let broker = unpoisoned(&unsafe { &*handle }.core.broker);
    if !total.is_null() {
        // SAFETY: optional out parameter validated non-null.
        unsafe { total.write(broker.dequeued_total) };
    }
    broker.completed.len() as u32
}

pub(crate) fn module() -> HleModule {
    let exports = vec![
        hle_export!(XApuConnect),
        hle_export!(XApuDisconnect),
        hle_export!(XApuEnqueueCommand),
        hle_export!(XApuDequeueResult),
        hle_export!(XApuGetResultCount),
    ];
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports,
    }
}
