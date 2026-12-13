//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out,
//! and its sample-rate converter (Opus decoded then converted, or float PCM
//! converted), driven by a pitch that ramps toward a target.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We decode each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

/// Parallel APU worker count (static stream sharding `stream % N` preserves
/// strict per-stream FIFO ordering with zero per-stream locks).
const APU_WORKERS: usize = 3;

/// Opt-in flag for async multi-worker APU offload (`PEGASUS_ASYNC_APU=1|on`).
/// Default off on 8-core CPUs: RAGE's audio thread already runs asynchronously
/// (`Sleep(14)`, ~62% idle) and spawning 3 extra decode threads preempts the
/// 8 parallel command-list recording workers on 8C/16T hardware.
#[inline]
fn async_apu_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pegasus_core::env::var("PEGASUS_ASYNC_APU")
            .ok()
            .is_some_and(|raw| {
                let trimmed = raw.trim();
                trimmed == "1"
                    || trimmed.eq_ignore_ascii_case("on")
                    || trimmed.eq_ignore_ascii_case("true")
            });
        tracing::info!(
            on,
            workers = APU_WORKERS,
            "audio: async multi-worker APU decode (PEGASUS_ASYNC_APU)"
        );
        on
    })
}

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds (`XApuProcessType`).
const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command options: signal the connection's event when the result is ready;
/// give out converted frames without waiting for a whole output; (with a
/// reset) reset the decoder only.
const SIGNAL: u32 = 1;
const FLUSH: u32 = 2;
const RESET_DECODER: u32 = 4;
/// Connect options.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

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

/// What every command starts with, and what its result echoes.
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

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    per_stream: u32,
    core: Arc<Shared>,
    mode: ExecMode,
}

struct Shared {
    options: u32,
    /// `XApuProcessType`, and the frames of each converted output.
    process: u32,
    output_block_frames: usize,
    /// Windows `HANDLE` as integer (`0` if none); valid until after all workers join in `XApuDisconnect`.
    event: usize,
    results: Mutex<ResultState>,
}

struct ResultState {
    /// Commands currently queued or awaiting dequeue, per stream.
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
}

struct SyncState {
    streams: Vec<Option<VoicePipeline>>,
    decode_scratch: DecodeScratch,
}

enum CmdPayload {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset { decoder_only: bool },
    Notify,
    Process(Process),
}

struct QueuedCmd {
    id: CommandId,
    payload: CmdPayload,
    #[cfg(feature = "diagnostics")]
    conn_ptr: usize,
}

// SAFETY: raw input/output pointers inside `Process` point into `Connection::memory`,
// which remains allocated until `XApuDisconnect` joins every worker thread, and the
// title does not reuse a command's buffer slot before dequeuing its `ApuResult`.
unsafe impl Send for QueuedCmd {}

struct WorkerQueue {
    pending: VecDeque<QueuedCmd>,
    shutdown: bool,
}

struct AsyncPool {
    queues: Vec<Arc<(Mutex<WorkerQueue>, Condvar)>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

enum ExecMode {
    Sync(Mutex<SyncState>),
    Async(AsyncPool),
}

fn lock_results(shared: &Shared) -> std::sync::MutexGuard<'_, ResultState> {
    shared.results.lock().unwrap_or_else(|e| e.into_inner())
}

fn execute_cmd(
    shared: &Shared,
    slot: &mut Option<VoicePipeline>,
    decode_scratch: &mut DecodeScratch,
    cmd: QueuedCmd,
) -> ApuResult {
    let id = cmd.id;
    let stream = id.stream as usize;
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    match cmd.payload {
        CmdPayload::Activate {
            channels,
            start_pitch: pitch,
        } => {
            tracing::debug!(
                stream,
                channels,
                process = shared.process,
                "audio stream activated"
            );
            result.error = if slot.is_some() {
                ALREADY_ACTIVE
            } else {
                match VoicePipeline::create(shared.process, channels, pitch) {
                    Some(pipeline) => {
                        *slot = Some(pipeline);
                        S_OK
                    }
                    None => {
                        tracing::warn!(
                            stream,
                            channels,
                            process = shared.process,
                            "audio decoder: a stream of these channels is not taken"
                        );
                        E_INVALIDARG
                    }
                }
            };
        }
        CmdPayload::Deactivate => {
            drop(slot.take());
            #[cfg(feature = "diagnostics")]
            opus_log(cmd.conn_ptr as *const Connection, stream, None);
        }
        CmdPayload::Reset { decoder_only } => {
            if let Some(pipeline) = slot {
                pipeline.reset(decoder_only);
            }
        }
        CmdPayload::Notify => {}
        CmdPayload::Process(command) => {
            let out_res = &mut result;
            match slot {
                Some(pipeline) => {
                    pipeline.run_process(
                        shared.options,
                        shared.output_block_frames,
                        &command,
                        decode_scratch,
                        out_res,
                    );
                }
                None => out_res.error = INVALID_STREAM,
            }
            #[cfg(feature = "diagnostics")]
            opus_log(
                cmd.conn_ptr as *const Connection,
                stream,
                Some(result.frames),
            );
        }
    }
    report(&id, shared.process, &result);
    result
}

fn spawn_async_pool(shared: &Arc<Shared>, streams: usize) -> AsyncPool {
    let workers = streams.clamp(1, APU_WORKERS);
    let mut queues = Vec::with_capacity(workers);
    let mut handles = Vec::with_capacity(workers);
    for worker_id in 0..workers {
        let queue = Arc::new((
            Mutex::new(WorkerQueue {
                pending: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let q_clone = Arc::clone(&queue);
        let shared_clone = Arc::clone(shared);
        let local_slots = streams.div_ceil(workers);
        let handle = std::thread::Builder::new()
            .name(format!("pegasus-apu-{worker_id}"))
            .spawn(move || {
                let _audio_rt = crate::audio_rt::AudioRtGuard::enter("pegasus-apu-worker", None);
                let mut local_streams: Vec<Option<VoicePipeline>> =
                    (0..local_slots).map(|_| None).collect();
                let mut decode_scratch = DecodeScratch::new();
                let mut batch: Vec<QueuedCmd> = Vec::new();
                let mut out_batch: Vec<(ApuResult, bool)> = Vec::new();
                loop {
                    {
                        let mut q = q_clone.0.lock().unwrap_or_else(|e| e.into_inner());
                        while q.pending.is_empty() && !q.shutdown {
                            q = q_clone.1.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        if q.pending.is_empty() && q.shutdown {
                            break;
                        }
                        batch.extend(q.pending.drain(..));
                    }
                    out_batch.clear();
                    for cmd in batch.drain(..) {
                        let signal = cmd.id.options & SIGNAL != 0;
                        let local_idx = (cmd.id.stream as usize) / workers;
                        let res = execute_cmd(
                            &shared_clone,
                            &mut local_streams[local_idx],
                            &mut decode_scratch,
                            cmd,
                        );
                        out_batch.push((res, signal));
                    }
                    let mut should_signal = false;
                    {
                        let mut rs = lock_results(&shared_clone);
                        for (res, signal) in out_batch.drain(..) {
                            rs.results.push_back(res);
                            should_signal |= signal;
                        }
                    }
                    if should_signal && shared_clone.event != 0 {
                        // SAFETY: event handle stays open until after this thread is joined in `XApuDisconnect`.
                        unsafe { SetEvent(shared_clone.event as HANDLE) };
                    }
                }
            })
            .expect("spawn pegasus-apu worker thread");
        queues.push(queue);
        handles.push(handle);
    }
    AsyncPool { queues, handles }
}

fn connect_with_mode(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
    use_async: bool,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    // Converted outputs come in one of these sizes; decoding alone has none.
    match (input.process, input.frames_per_output) {
        (DECODE_OPUS, 0) => {}
        (DECODE_CONVERT_OPUS | CONVERT_PCM, 256 | 480 | 512 | 960 | 1024) => {}
        (DECODE_OPUS | DECODE_CONVERT_OPUS | CONVERT_PCM, _) => return E_INVALIDARG,
        (process, _) => {
            tracing::warn!(process, "audio decoder: unknown processing kind");
            return E_NOTIMPL;
        }
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        async_workers = if use_async {
            streams.clamp(1, APU_WORKERS)
        } else {
            0
        },
        "audio decoder connected"
    );
    let core = Arc::new(Shared {
        options: input.options,
        process: input.process,
        output_block_frames: input.frames_per_output as usize,
        event: event as usize,
        results: Mutex::new(ResultState {
            queued: vec![0; streams],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }),
    });
    let mode = if use_async {
        ExecMode::Async(spawn_async_pool(&core, streams))
    } else {
        ExecMode::Sync(Mutex::new(SyncState {
            streams: (0..streams).map(|_| None).collect(),
            decode_scratch: DecodeScratch::new(),
        }))
    };
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        per_stream: input.commands_per_stream,
        core,
        mode,
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    connect_with_mode(input, output, handle, async_apu_on())
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    // Join all async workers BEFORE closing the event handle or freeing connection memory.
    if let ExecMode::Async(pool) = connection.mode {
        for q in &pool.queues {
            q.0.lock().unwrap_or_else(|e| e.into_inner()).shutdown = true;
            q.1.notify_one();
        }
        for h in pool.handles {
            let _ = h.join();
        }
    }
    if !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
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
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let payload = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            CmdPayload::Activate {
                channels: activate.channels,
                start_pitch: activate.start_pitch,
            }
        }
        DEACTIVATE => CmdPayload::Deactivate,
        RESET => CmdPayload::Reset {
            decoder_only: id.options & RESET_DECODER != 0,
        },
        NOTIFY => CmdPayload::Notify,
        PROCESS => {
            // SAFETY: a process command is this struct.
            let proc = unsafe { command.cast::<Process>().read_unaligned() };
            CmdPayload::Process(proc)
        }
        _ => return INVALID_COMMAND,
    };
    let stream = id.stream as usize;
    let cmd_total = {
        let mut rs = lock_results(&connection.core);
        if stream >= rs.queued.len() {
            return INVALID_STREAM;
        }
        if rs.queued[stream] >= connection.per_stream {
            return QUEUE_FULL;
        }
        rs.queued[stream] += 1;
        rs.commands = rs.commands.wrapping_add(1);
        rs.commands
    };
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(cmd_total) };
    }
    let cmd = QueuedCmd {
        id,
        payload,
        #[cfg(feature = "diagnostics")]
        conn_ptr: handle as usize,
    };
    match &connection.mode {
        ExecMode::Sync(sync_mu) => {
            let signal = cmd.id.options & SIGNAL != 0;
            let result = {
                let mut sync = sync_mu.lock().unwrap_or_else(|e| e.into_inner());
                let sync_ref = &mut *sync;
                execute_cmd(
                    &connection.core,
                    &mut sync_ref.streams[stream],
                    &mut sync_ref.decode_scratch,
                    cmd,
                )
            };
            lock_results(&connection.core).results.push_back(result);
            if signal && !connection.event.is_null() {
                // SAFETY: our event.
                unsafe { SetEvent(connection.event) };
            }
        }
        ExecMode::Async(pool) => {
            let worker = stream % pool.queues.len();
            let q = &pool.queues[worker];
            {
                let mut guard = q.0.lock().unwrap_or_else(|e| e.into_inner());
                guard.pending.push_back(cmd);
            }
            q.1.notify_one();
        }
    }
    S_OK
}

/// The first commands of each outcome are logged (CodeFloe #243: music silent while voices and
/// effects play, with nothing in the log): the first packet decoded, and the first 16 refused
/// with what they were.
fn report(id: &CommandId, process: u32, result: &ApuResult) {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static DECODED: AtomicBool = AtomicBool::new(false);
    static REFUSED: AtomicU32 = AtomicU32::new(0);
    let (kind, stream, error) = (id.kind, id.stream, result.error);
    let (frames, bytes, input) = (result.frames, result.input_length, result.input);
    if error == S_OK {
        if kind == PROCESS && frames > 0 && !DECODED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                process,
                frames,
                bytes,
                "audio decoder: first packet decoded"
            );
        }
        return;
    }
    if REFUSED.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let head: Vec<u8> = if input.is_null() || bytes == 0 {
        Vec::new()
    } else {
        // SAFETY: the title's input in its connection memory, as decoded above.
        unsafe { std::slice::from_raw_parts(input, (bytes as usize).min(8)) }.to_vec()
    };
    tracing::warn!(
        kind,
        stream,
        process,
        error = format_args!("{error:#x}"),
        bytes,
        head = format_args!("{head:02x?}"),
        "audio decoder: command refused (the first 16 are logged)"
    );
}

/// Reusable scratch buffer holding decoded 48 kHz float PCM for one Opus
/// packet so per-command execution stays allocation-free after warm-up.
struct DecodeScratch {
    samples: Vec<f32>,
}

impl DecodeScratch {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    /// Decodes `packet` at 48 kHz and returns the requested sub-window starting
    /// at `first_frame` (capped at `limit_frames`), or `None` if Opus rejects
    /// the packet.
    fn decode_window(
        &mut self,
        opus: &mut OpusDecoder,
        encoded: &[u8],
        first_frame: u32,
        limit_frames: usize,
    ) -> Option<&[f32]> {
        let ch = opus.channels();
        let cap_samples = MAX_FRAMES * ch;
        if self.samples.len() < cap_samples {
            self.samples.resize(cap_samples, 0.0);
        }
        let decoded_frames = opus
            .decode(encoded, MAX_FRAMES, &mut self.samples[..cap_samples])
            .ok()?;
        let skip = (first_frame as usize).min(decoded_frames);
        let take = (decoded_frames - skip).min(limit_frames);
        Some(&self.samples[skip * ch..(skip + take) * ch])
    }
}

/// Type-safe stream pipeline representing the three valid Xbox APU modes
/// (`DECODE_OPUS`, `DECODE_CONVERT_OPUS`, `CONVERT_PCM`).
enum VoicePipeline {
    OpusOnly(OpusDecoder),
    OpusAndResample {
        decoder: OpusDecoder,
        resampler: PitchResampler,
    },
    PcmResample(PitchResampler),
}

impl VoicePipeline {
    fn create(process: u32, channels: u32, start_pitch: f32) -> Option<Self> {
        if !(1..=2).contains(&channels) {
            return None;
        }
        let ch = channels as usize;
        match process {
            DECODE_OPUS => Some(Self::OpusOnly(OpusDecoder::new(48_000, ch).ok()?)),
            DECODE_CONVERT_OPUS => Some(Self::OpusAndResample {
                decoder: OpusDecoder::new(48_000, ch).ok()?,
                resampler: PitchResampler::new(ch, start_pitch),
            }),
            CONVERT_PCM => Some(Self::PcmResample(PitchResampler::new(ch, start_pitch))),
            _ => None,
        }
    }

    /// Resets decoder state and, unless `XApuCommandOptions::Decoder` is set,
    /// clears resampler buffers and restores the initial activation pitch.
    fn reset(&mut self, decoder_only: bool) {
        match self {
            Self::OpusOnly(dec) => {
                let _ = dec.reset_state();
            }
            Self::OpusAndResample { decoder, resampler } => {
                let _ = decoder.reset_state();
                if !decoder_only {
                    resampler.reset();
                }
            }
            Self::PcmResample(resampler) => {
                if !decoder_only {
                    resampler.reset();
                }
            }
        }
    }

    fn run_process(
        &mut self,
        conn_options: u32,
        out_block_frames: usize,
        cmd: &Process,
        scratch: &mut DecodeScratch,
        res: &mut ApuResult,
    ) {
        let _mxcsr = crate::audio_rt::MxcsrGuard::enter();
        match self {
            Self::OpusOnly(decoder) => {
                run_opus_direct(decoder, conn_options, cmd, scratch, res);
            }
            Self::OpusAndResample { decoder, resampler } => {
                run_resampled(
                    Some(decoder),
                    resampler,
                    conn_options,
                    out_block_frames,
                    cmd,
                    scratch,
                    res,
                );
            }
            Self::PcmResample(resampler) => {
                run_resampled(
                    None,
                    resampler,
                    conn_options,
                    out_block_frames,
                    cmd,
                    scratch,
                    res,
                );
            }
        }
    }
}

#[inline]
unsafe fn write_le_f32_unaligned(dst: *mut u8, float_idx: usize, val: f32) {
    let bytes = val.to_le_bytes();
    // SAFETY: caller verified `float_idx * 4 + 4 <= output_length`.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(float_idx * 4), 4) };
}

/// Writes float samples into `out_ptr` as little-endian bytes without requiring
/// 4-byte alignment; supports interleaved output or planar stereo (with the
/// right channel placed at `planar_stride_frames` floats from `out_ptr`).
#[inline]
unsafe fn store_pcm_unaligned(
    out_ptr: *mut u8,
    samples: &[f32],
    planar_stereo: bool,
    planar_stride_frames: usize,
) {
    if planar_stereo {
        for (frame_idx, pair) in samples.chunks_exact(2).enumerate() {
            // SAFETY: bounded by caller's `cap_frames` check.
            unsafe {
                write_le_f32_unaligned(out_ptr, frame_idx, pair[0]);
                write_le_f32_unaligned(out_ptr, planar_stride_frames + frame_idx, pair[1]);
            }
        }
    } else {
        for (idx, &val) in samples.iter().enumerate() {
            // SAFETY: bounded by caller's `cap_frames` check.
            unsafe { write_le_f32_unaligned(out_ptr, idx, val) };
        }
    }
}

/// Executes one `DECODE_OPUS` packet decode directly into the command's output
/// region (no sample-rate conversion).
fn run_opus_direct(
    opus: &mut OpusDecoder,
    conn_options: u32,
    cmd: &Process,
    scratch: &mut DecodeScratch,
    res: &mut ApuResult,
) {
    let ch = opus.channels();
    let (in_ptr, in_len) = (cmd.input, cmd.input_length);
    let (out_ptr, out_len) = (cmd.output, cmd.output_length);
    res.input = in_ptr;
    res.input_length = in_len;
    res.output = out_ptr;
    if in_ptr.is_null() || out_ptr.is_null() || in_len == 0 {
        res.error = E_INVALIDARG;
        return;
    }
    // SAFETY: `in_ptr` is non-null and references `in_len` bytes in connection memory.
    let packet = unsafe { std::slice::from_raw_parts(in_ptr, in_len as usize) };
    let cap_frames = (cmd.frame_count as usize).min((out_len as usize) / (4 * ch));
    let Some(pcm_window) = scratch.decode_window(opus, packet, cmd.first_frame, cap_frames) else {
        res.error = BAD_PACKET;
        return;
    };
    let out_frames = pcm_window.len() / ch;
    let out_bytes = pcm_window.len() * 4;
    if out_bytes > 0 {
        let planar = (conn_options & DEINTERLEAVED_OUTPUT != 0) && ch == 2;
        // SAFETY: `out_bytes <= out_len`, checked via `cap_frames` above.
        unsafe { store_pcm_unaligned(out_ptr, pcm_window, planar, out_frames) };
    }
    res.frames = out_frames as u32;
    res.output_length = out_bytes as u32;
}

/// Executes one `DECODE_CONVERT_OPUS` or `CONVERT_PCM` command: ingests new
/// input (when `input_length > 0`, never invoking Opus PLC on empty input),
/// steps the pitch resampler, and emits one full output block (or partial tail
/// when `FLUSH` is set).
fn run_resampled(
    decoder: Option<&mut OpusDecoder>,
    resampler: &mut PitchResampler,
    conn_options: u32,
    out_block_frames: usize,
    cmd: &Process,
    scratch: &mut DecodeScratch,
    res: &mut ApuResult,
) {
    let ch = resampler.channels;
    let (in_ptr, in_len) = (cmd.input, cmd.input_length);
    let (out_ptr, out_len) = (cmd.output, cmd.output_length);
    (res.input, res.input_length, res.output) = (in_ptr, in_len, out_ptr);
    if out_ptr.is_null() || (in_len != 0 && in_ptr.is_null()) {
        res.error = E_INVALIDARG;
        return;
    }

    if in_len != 0 {
        // SAFETY: `in_ptr` is non-null and references `in_len` bytes in connection memory.
        let raw_input = unsafe { std::slice::from_raw_parts(in_ptr, in_len as usize) };
        if let Some(dec) = decoder {
            let Some(window) =
                scratch.decode_window(dec, raw_input, cmd.first_frame, cmd.frame_count as usize)
            else {
                res.error = BAD_PACKET;
                return;
            };
            resampler.staging.push_interleaved(window);
        } else {
            let planar_in = (conn_options & DEINTERLEAVED_INPUT != 0) && ch == 2;
            resampler
                .staging
                .push_le_f32_bytes(raw_input, ch, planar_in);
        }
    }

    let available_in = resampler.staging.pending_frames(ch);
    let consumed_in = resampler
        .step_resample(cmd.target_pitch, cmd.pitch_ramp)
        .min(available_in);

    let planar_out = (conn_options & DEINTERLEAVED_OUTPUT != 0) && ch == 2;
    let ready_frames = resampler.ready_pcm.len() / ch;
    let flush_requested = cmd.id.options & FLUSH != 0;
    let target_emit = if ready_frames >= out_block_frames {
        out_block_frames
    } else if flush_requested {
        ready_frames
    } else {
        0
    };

    // Capacity bound: planar stereo places right channel at offset `out_block_frames`.
    let out_floats = (out_len as usize) / 4;
    let max_fit = if planar_out {
        out_floats
            .saturating_sub(out_block_frames)
            .min(out_block_frames)
    } else {
        out_floats / ch
    };
    let emit_frames = target_emit.min(max_fit);

    if emit_frames > 0 {
        let mut drained = resampler.ready_pcm.drain(..emit_frames * ch);
        if planar_out {
            for frame_idx in 0..emit_frames {
                if let (Some(left), Some(right)) = (drained.next(), drained.next()) {
                    // SAFETY: bounded by `max_fit <= out_floats`.
                    unsafe {
                        write_le_f32_unaligned(out_ptr, frame_idx, left);
                        write_le_f32_unaligned(out_ptr, out_block_frames + frame_idx, right);
                    }
                }
            }
        } else {
            for (idx, sample) in drained.enumerate() {
                // SAFETY: bounded by `max_fit <= out_floats`.
                unsafe { write_le_f32_unaligned(out_ptr, idx, sample) };
            }
        }
    }

    let remaining_out = resampler.ready_pcm.len() / ch;
    res.frames = emit_frames as u32;
    res.output_length = if emit_frames == 0 {
        0
    } else if planar_out {
        ((out_block_frames + emit_frames) * 4) as u32
    } else {
        (emit_frames * ch * 4) as u32
    };
    res.pitch = resampler.current_pitch;
    res.state = (u32::from(emit_frames > 0) * OUTPUT_READY)
        | if remaining_out >= out_block_frames {
            MORE_OUTPUT_AVAILABLE
        } else {
            NEED_MORE_INPUT
        };
    // Packed u16 telemetry: [0..16] buffered output frames, [16..32] input frames
    // consumed this command, [48..64] remaining unconverted input frames.
    let remaining_in = resampler.staging.pending_frames(ch) as u64;
    res.state_data = (remaining_out as u64).min(0xffff)
        | ((consumed_in as u64).min(0xffff) << 16)
        | (remaining_in.min(0xffff) << 48);
}

/// `XApuStateOptions`.
const OUTPUT_READY: u32 = 1;
const NEED_MORE_INPUT: u32 = 2;
const MORE_OUTPUT_AVAILABLE: u32 = 4;

/// The pitches the converter takes (1/8 to 8/1).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;

/// Interleaved float staging FIFO with lazy prefix compaction to avoid
/// per-command shifting while keeping heap capacity steady.
struct SampleStaging {
    buf: Vec<f32>,
    read_offset: usize,
}

impl SampleStaging {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            read_offset: 0,
        }
    }

    fn reset_storage(&mut self) {
        self.buf.clear();
        self.read_offset = 0;
    }

    fn pending_frames(&self, channels: usize) -> usize {
        (self.buf.len() - self.read_offset) / channels
    }

    fn active_samples(&self) -> &[f32] {
        &self.buf[self.read_offset..]
    }

    fn push_interleaved(&mut self, samples: &[f32]) {
        self.buf.extend_from_slice(samples);
    }

    fn push_le_f32_bytes(&mut self, raw: &[u8], channels: usize, planar_stereo: bool) {
        let words = raw.as_chunks::<4>().0;
        let frames = words.len() / channels;
        self.buf.reserve(frames * channels);
        if planar_stereo && channels == 2 {
            for idx in 0..frames {
                self.buf.push(f32::from_le_bytes(words[idx]));
                self.buf.push(f32::from_le_bytes(words[frames + idx]));
            }
        } else {
            for word in &words[..frames * channels] {
                self.buf.push(f32::from_le_bytes(*word));
            }
        }
    }

    /// Consumes `frames` interleaved frames and reclaims leading dead space
    /// only when empty or at least half of the backing vector is consumed.
    fn consume_frames(&mut self, frames: usize, channels: usize) {
        self.read_offset += frames * channels;
        self.reclaim_prefix();
    }

    fn reclaim_prefix(&mut self) {
        if self.read_offset == 0 {
            return;
        }
        let live = self.buf.len() - self.read_offset;
        if live == 0 {
            self.buf.clear();
            self.read_offset = 0;
        } else if self.read_offset >= live {
            self.buf.copy_within(self.read_offset.., 0);
            self.buf.truncate(live);
            self.read_offset = 0;
        }
    }
}

/// Linear-interpolating variable-pitch resampler advancing `current_pitch`
/// input frames per output frame with optional linear pitch ramping.
struct PitchResampler {
    channels: usize,
    initial_pitch: f32,
    current_pitch: f32,
    staging: SampleStaging,
    phase: f64,
    ready_pcm: VecDeque<f32>,
}

impl PitchResampler {
    fn new(channels: usize, start_pitch: f32) -> Self {
        let clamped = if start_pitch.is_finite() {
            start_pitch.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            1.0
        };
        Self {
            channels,
            initial_pitch: clamped,
            current_pitch: clamped,
            staging: SampleStaging::new(),
            phase: 0.0,
            ready_pcm: VecDeque::new(),
        }
    }

    fn reset(&mut self) {
        self.current_pitch = self.initial_pitch;
        self.staging.reset_storage();
        self.phase = 0.0;
        self.ready_pcm.clear();
    }

    /// Resamples as many output frames as the staged input allows (each output
    /// frame interpolates between integer floor `i` and `i + 1`), returning the
    /// number of whole input frames consumed.
    fn step_resample(&mut self, target: f32, ramp: f32) -> usize {
        let ch = self.channels;
        let samples = self.staging.active_samples();
        let avail_frames = samples.len() / ch;
        let goal = if target.is_finite() {
            target.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            self.current_pitch
        };
        let step = ramp.abs();
        while (self.phase as usize) + 1 < avail_frames {
            let base = self.phase as usize;
            let frac = (self.phase - (base as f64)) as f32;
            let row0 = base * ch;
            let row1 = row0 + ch;
            for c in 0..ch {
                let s0 = samples[row0 + c];
                let s1 = samples[row1 + c];
                self.ready_pcm.push_back(s0 + (s1 - s0) * frac);
            }
            self.phase += f64::from(self.current_pitch);
            self.current_pitch = if step == 0.0 {
                goal
            } else if self.current_pitch < goal {
                (self.current_pitch + step).min(goal)
            } else {
                (self.current_pitch - step).max(goal)
            };
        }
        let consumed = (self.phase as usize).min(avail_frames);
        self.phase -= consumed as f64;
        self.staging.consume_frames(consumed, ch);
        consumed
    }
}

/// `PEGASUS_VOICE_LOG=<ms>`: every `ms`, a line per active stream with the
/// frames decoded for it since it was activated (`None`: deactivated).
#[cfg(feature = "diagnostics")]
fn opus_log(connection: *const Connection, stream: usize, frames: Option<u32>) {
    use std::collections::BTreeMap;
    use std::time::Instant;
    type Log = (Option<Instant>, BTreeMap<(usize, usize), u64>);
    static LOG: Mutex<Log> = Mutex::new((None, BTreeMap::new()));
    let Some(ms) = super::audio::voice_log_ms() else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    let key = (connection as usize, stream);
    let Some(frames) = frames else {
        log.1.remove(&key);
        return;
    };
    *log.1.entry(key).or_default() += u64::from(frames);
    if log.0.is_some_and(|t| t.elapsed().as_millis() < ms) {
        return;
    }
    log.0 = Some(Instant::now());
    for (&(connection, stream), &frames) in &log.1 {
        tracing::info!(
            connection = format_args!("{connection:#x}"),
            stream,
            frames,
            "Opus stream position"
        );
    }
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock_results(&unsafe { &*handle }.core);
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock_results(&unsafe { &*handle }.core);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.len() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn resampler_tracks_pitch_ratios_ramps_and_clamps() {
        // Unit pitch 1.0: outputs every sample except the lookahead tail frame.
        let mut r = PitchResampler::new(1, 1.0);
        r.staging.buf.extend((0..100).map(|i| i as f32));
        assert_eq!(r.step_resample(1.0, 0.0), 99);
        assert_eq!(
            r.ready_pcm.iter().copied().collect::<Vec<_>>(),
            (0..99).map(|i| i as f32).collect::<Vec<_>>()
        );
        // Pitch 2.0 stereo: decimates by 2x across both channels.
        let mut r = PitchResampler::new(2, 2.0);
        r.staging
            .buf
            .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        r.step_resample(2.0, 0.0);
        assert_eq!(r.ready_pcm.len() / 2, 100);
        assert_eq!((r.ready_pcm[2], r.ready_pcm[3]), (2.0, -2.0));
        // Pitch 0.5 mono: linear midpoint interpolation doubles frame count.
        let mut r = PitchResampler::new(1, 0.5);
        r.staging.buf.extend([0.0, 1.0, 2.0]);
        r.step_resample(0.5, 0.0);
        assert_eq!(
            r.ready_pcm.iter().copied().collect::<Vec<_>>(),
            [0.0, 0.5, 1.0, 1.5]
        );
        // Positive pitch ramp steps smoothly toward target and saturates.
        let mut r = PitchResampler::new(1, 1.0);
        r.staging.buf.extend(std::iter::repeat_n(0.0, 50));
        r.step_resample(1.5, 0.01);
        assert!(
            (r.current_pitch - 1.4).abs() < 0.02 || r.current_pitch == 1.5,
            "{}",
            r.current_pitch
        );
        r.staging.buf.extend(std::iter::repeat_n(0.0, 500));
        r.step_resample(1.5, 0.01);
        assert_eq!(r.current_pitch, 1.5);
        // Out-of-range and non-finite initial pitches clamp safely.
        assert_eq!(PitchResampler::new(1, 20.0).current_pitch, 8.0);
        assert_eq!(PitchResampler::new(1, 0.01).current_pitch, 0.125);
        assert_eq!(PitchResampler::new(1, f32::NAN).current_pitch, 1.0);
    }

    fn connect(process: u32, chunk: u32, options: u32) -> (*mut Connection, *mut u8) {
        let input = ConnectInput {
            process,
            streams: 2,
            commands_per_stream: 4,
            memory: 0x4_0000,
            frames_per_output: chunk,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        (handle, output.memory.cast())
    }

    fn wait_dequeue(handle: *mut Connection) -> ApuResult {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        loop {
            let hr = XApuDequeueResult(handle, result.as_mut_ptr());
            if hr == S_OK {
                // SAFETY: written above.
                return unsafe { result.assume_init() };
            }
            assert_eq!(hr, PENDING_RESULTS, "unexpected dequeue error {hr:#x}");
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for async APU result"
            );
            std::thread::yield_now();
        }
    }

    fn wait_result_count(handle: *mut Connection, want: u32) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while XApuGetResultCount(handle, std::ptr::null_mut()) < want {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {want} async APU results"
            );
            std::thread::yield_now();
        }
    }

    fn run(handle: *mut Connection, command: *const CommandId) -> ApuResult {
        assert_eq!(
            XApuEnqueueCommand(handle, command, std::ptr::null_mut()),
            S_OK
        );
        wait_dequeue(handle)
    }

    fn activate(stream: u32, channels: u32, pitch: f32) -> Activate {
        Activate {
            id: id(ACTIVATE, stream),
            channels,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: pitch,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        }
    }

    fn encode_mono_tone_packet(freq_hz: f32) -> Vec<u8> {
        let pcm: Vec<f32> = (0..960)
            .map(|n| ((n as f32) * freq_hz * std::f32::consts::TAU / 48_000.0).sin() * 0.45)
            .collect();
        let mut enc = OpusEncoder::new(48_000, 1, Application::Audio).expect("opus encoder");
        let mut wire = [0u8; 1500];
        let len = enc.encode(&pcm, 960, &mut wire).expect("opus encode");
        wire[..len].to_vec()
    }

    /// Float PCM conversion emits fixed output blocks and flushes partial tails.
    #[test]
    fn pcm_conversion_chunks_and_flushes_both_layouts() {
        let invalid = ConnectInput {
            process: CONVERT_PCM,
            streams: 1,
            commands_per_stream: 1,
            memory: 0x1000,
            frames_per_output: 300,
            options: 0,
        };
        let mut out_cfg = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut conn = std::ptr::null_mut();
        assert_eq!(XApuConnect(&invalid, &mut out_cfg, &mut conn), E_INVALIDARG);

        // Both layouts, with the output right after the input region (where it was
        // before the rewrite) and a page further on.
        let layouts = [false, true]
            .into_iter()
            .flat_map(|p| [(p, 0x1_0000), (p, 0x1_2000)]);
        for (planar, out_offset) in layouts {
            let opts = if planar { DEINTERLEAVED_OUTPUT } else { 0 };
            let (handle, base) = connect(CONVERT_PCM, 256, opts);
            let act_cmd = activate(0, 2, 1.0);
            assert_eq!({ run(handle, (&raw const act_cmd).cast()).error }, S_OK);

            let in_frames = 200usize;
            let stereo_pcm: Vec<f32> = (0..in_frames)
                .flat_map(|i| [i as f32, -(i as f32)])
                .collect();
            // SAFETY: within allocated connection slab.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    stereo_pcm.as_ptr().cast::<u8>(),
                    base,
                    stereo_pcm.len() * 4,
                );
            }
            let out_region = base.wrapping_add(out_offset);
            let proc_req = Process {
                id: id(PROCESS, 0),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: in_frames as u32,
                input_length: (stereo_pcm.len() * 4) as u32,
                input: base,
                output_length: 256 * 2 * 4,
                output: out_region,
            };
            // First 200 frames produce 199 resampled frames (< 256 -> held).
            let r1 = run(handle, (&raw const proc_req).cast());
            let (e1, f1, s1, d1) = (r1.error, r1.frames, r1.state, r1.state_data);
            assert_eq!((e1, f1, s1 & NEED_MORE_INPUT), (S_OK, 0, NEED_MORE_INPUT));
            assert_eq!(d1 & 0xffff, 199);

            // Second 200 frames reach 399 total -> emit 256, retain 143.
            let r2 = run(handle, (&raw const proc_req).cast());
            let (f2, s2, d2) = (r2.frames, r2.state, r2.state_data);
            assert_eq!((f2, s2 & OUTPUT_READY), (256, OUTPUT_READY));
            assert_eq!(d2 & 0xffff, 143);
            // SAFETY: 512 f32s were written into `out_region`.
            let out_f32 = unsafe { std::slice::from_raw_parts(out_region.cast::<f32>(), 512) };
            let sample_pair = |idx: usize| {
                if planar {
                    (out_f32[idx], out_f32[256 + idx])
                } else {
                    (out_f32[2 * idx], out_f32[2 * idx + 1])
                }
            };
            for idx in [0, 1, 199, 200, 255] {
                assert_eq!(
                    sample_pair(idx),
                    ((idx % 200) as f32, -((idx % 200) as f32))
                );
            }

            // FLUSH drains the 143 retained frames cleanly.
            let mut flush_req = proc_req;
            flush_req.id.options = FLUSH;
            flush_req.input_length = 0;
            let r3 = run(handle, (&raw const flush_req).cast());
            assert_eq!({ r3.frames }, 143);
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// Opus decode + 2x pitch conversion halves frame count to one full 480-frame block.
    #[test]
    fn opus_decode_and_double_pitch_emits_full_block() {
        let pkt = encode_mono_tone_packet(440.0);
        // A frame count of `u32::MAX` asks for no limit; 960 is the packet's own length.
        for frame_limit in [960, u32::MAX] {
            let (handle, base) = connect(DECODE_CONVERT_OPUS, 480, 0);
            let stream_id = 1u32;
            let act_cmd = activate(stream_id, 1, 2.0);
            assert_eq!({ run(handle, (&raw const act_cmd).cast()).error }, S_OK);
            // SAFETY: within connection slab.
            unsafe { std::ptr::copy_nonoverlapping(pkt.as_ptr(), base, pkt.len()) };
            let req = Process {
                id: id(PROCESS, stream_id),
                pitch_ramp: 0.0,
                target_pitch: 2.0,
                first_frame: 0,
                frame_count: frame_limit,
                input_length: pkt.len() as u32,
                input: base,
                output_length: 480 * 4,
                output: base.wrapping_add(0x1_2000),
            };
            let res = run(handle, (&raw const req).cast());
            let outcome = (res.error, res.frames, res.pitch);
            assert_eq!(outcome, (S_OK, 480, 2.0), "frame limit {frame_limit}");
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// Empty-input drain/flush commands on `DECODE_CONVERT_OPUS` must never
    /// synthesize Opus PLC frames or reject null pointers when `input_length == 0`.
    #[test]
    fn opus_resampler_drains_empty_input_without_plc() {
        let pkt = encode_mono_tone_packet(520.0);
        let block_frames = 256u32;
        let (handle, base) = connect(DECODE_CONVERT_OPUS, block_frames, 0);
        let act_cmd = activate(0, 1, 1.0);
        assert_eq!({ run(handle, (&raw const act_cmd).cast()).error }, S_OK);

        // SAFETY: inside connection slab.
        unsafe { std::ptr::copy_nonoverlapping(pkt.as_ptr(), base, pkt.len()) };
        let out_ptr = base.wrapping_add(0x1_4000);
        let mut req = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 4096,
            input_length: pkt.len() as u32,
            input: base,
            output_length: block_frames * 4,
            output: out_ptr,
        };
        let r_init = run(handle, (&raw const req).cast());
        let kept_1 = ({ r_init.state_data } & 0xffff) as u32;
        assert_eq!({ (r_init.error, r_init.frames) }, (S_OK, 256));
        assert_ne!({ r_init.state } & MORE_OUTPUT_AVAILABLE, 0);
        assert!(kept_1 >= 512);

        // Null pointer + zero length drains next 256 frames without invoking PLC.
        let mut drain_req = req;
        drain_req.input = std::ptr::null();
        drain_req.input_length = 0;
        let r_null = run(handle, (&raw const drain_req).cast());
        let kept_2 = ({ r_null.state_data } & 0xffff) as u32;
        assert_eq!({ (r_null.error, r_null.frames) }, (S_OK, 256));
        assert_eq!(kept_2, kept_1 - 256);

        // Non-null pointer + zero length also skips Opus PLC.
        drain_req.input = base;
        let r_zero = run(handle, (&raw const drain_req).cast());
        let kept_3 = ({ r_zero.state_data } & 0xffff) as u32;
        assert_eq!({ (r_zero.error, r_zero.frames) }, (S_OK, 256));
        assert_eq!(kept_3, kept_2 - 256);

        // FLUSH empties remaining tail to zero.
        drain_req.id.options = FLUSH;
        drain_req.input = std::ptr::null();
        let r_flush = run(handle, (&raw const drain_req).cast());
        let left_after_flush = ({ r_flush.state_data } & 0xffff) as u32;
        assert_eq!({ (r_flush.error, r_flush.frames) }, (S_OK, kept_3));
        assert_eq!(left_after_flush, 0);

        // Non-zero byte count with null pointer must fail with E_INVALIDARG.
        req.input = std::ptr::null();
        req.input_length = 8;
        let r_bad = run(handle, (&raw const req).cast());
        assert_eq!({ r_bad.error }, E_INVALIDARG);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        wait_result_count(handle, 2);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        let error = wait_dequeue(handle).error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let err = wait_dequeue(handle).error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let err = wait_dequeue(handle).error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let decoded = wait_dequeue(handle);
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn sample_staging_reclaims_prefix_lazily_preserving_allocation() {
        let mut resampler = PitchResampler::new(2, 1.0);
        for idx in 0..8 {
            resampler
                .staging
                .push_interleaved(&[idx as f32, -(idx as f32)]);
        }
        let initial_cap = resampler.staging.buf.capacity();
        let consumed = resampler.step_resample(1.0, 0.0);
        assert_eq!(consumed, 7);
        assert_eq!(resampler.staging.read_offset, 0);
        assert_eq!(resampler.staging.pending_frames(2), 1);
        assert_eq!(resampler.staging.active_samples(), &[7.0, -7.0]);
        assert_eq!(resampler.staging.buf.capacity(), initial_cap);

        // Consuming strictly less than half must defer shifting.
        for idx in 8..20 {
            resampler
                .staging
                .push_interleaved(&[idx as f32, -(idx as f32)]);
        }
        resampler.staging.consume_frames(2, 2);
        assert_eq!(resampler.staging.read_offset, 4);
        assert_eq!(resampler.staging.pending_frames(2), 11);
        // The reclaim step on its own, with the offset placed directly as the
        // pre-rewrite test did: 4 of 26 samples read stays unshifted.
        resampler.staging.read_offset = 4;
        resampler.staging.reclaim_prefix();
        assert_eq!(resampler.staging.read_offset, 4);
        assert_eq!(resampler.staging.pending_frames(2), 11);

        resampler.reset();
        assert_eq!(resampler.staging.read_offset, 0);
        assert_eq!(resampler.staging.pending_frames(2), 0);
        assert!(resampler.ready_pcm.is_empty());
    }

    #[test]
    fn decode_scratch_keeps_allocation_across_packets() {
        let pkt = encode_mono_tone_packet(330.0);
        let mut dec = OpusDecoder::new(48_000, 1).expect("mono decoder");
        let mut scratch = DecodeScratch::new();

        let w1 = scratch
            .decode_window(&mut dec, &pkt, 0, 960)
            .expect("initial decode");
        assert_eq!(w1.len(), 960);
        let cap_after_first = scratch.samples.capacity();
        let ptr_after_first = scratch.samples.as_ptr();
        assert!(cap_after_first >= MAX_FRAMES);

        let w2 = scratch
            .decode_window(&mut dec, &pkt, 16, 128)
            .expect("reuse decode");
        assert_eq!(w2.len(), 128);
        assert_eq!(scratch.samples.capacity(), cap_after_first);
        assert_eq!(scratch.samples.as_ptr(), ptr_after_first);
    }

    #[test]
    fn async_parallel_multi_stream_matches_sync_bit_for_bit() {
        const STREAMS: usize = 12;
        const PACKETS: usize = 4;
        const FRAMES: usize = 960;
        const OUT_STRIDE: usize = FRAMES * 8;

        let mut encoded: Vec<Vec<Vec<u8>>> = Vec::with_capacity(STREAMS);
        for s in 0..STREAMS {
            let mut enc = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
            let freq = 220.0 + (s as f32) * 55.0;
            let mut stream_pkts = Vec::with_capacity(PACKETS);
            for p in 0..PACKETS {
                let tone: Vec<f32> = (0..FRAMES * 2)
                    .map(|i| {
                        let sample = (p * FRAMES + i / 2) as f32;
                        let phase = sample * freq * std::f32::consts::TAU / 48_000.0;
                        if i % 2 == 0 {
                            phase.sin() * 0.4
                        } else {
                            (phase * 1.5).cos() * 0.3
                        }
                    })
                    .collect();
                let mut buf = [0u8; 1500];
                let n = enc.encode(&tone, FRAMES, &mut buf).unwrap();
                stream_pkts.push(buf[..n].to_vec());
            }
            encoded.push(stream_pkts);
        }

        let run_all = |use_async: bool| -> Vec<(u32, u32, Vec<u8>)> {
            let mem_bytes = 0x4_0000 + STREAMS * PACKETS * OUT_STRIDE;
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: STREAMS as u32,
                commands_per_stream: (PACKETS + 2) as u32,
                memory: mem_bytes as u32,
                frames_per_output: 0,
                options: RESULT_EVENT,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(
                connect_with_mode(&input, &mut output, &mut handle, use_async),
                S_OK
            );
            let base = output.memory.cast::<u8>();

            // Copy all input packets into distinct offsets at the front of connection memory.
            let mut pkt_ptrs = vec![vec![(std::ptr::null::<u8>(), 0u32); PACKETS]; STREAMS];
            let mut in_off = 0usize;
            for s in 0..STREAMS {
                for p in 0..PACKETS {
                    let pkt = &encoded[s][p];
                    let ptr = base.wrapping_add(in_off);
                    // SAFETY: inside connection memory.
                    unsafe { std::ptr::copy_nonoverlapping(pkt.as_ptr(), ptr, pkt.len()) };
                    pkt_ptrs[s][p] = (ptr.cast_const(), pkt.len() as u32);
                    in_off += pkt.len().next_multiple_of(16);
                }
            }
            let out_base = 0x4_0000usize;

            // Enqueue all activates, then interleaved packets across streams.
            for s in 0..STREAMS {
                let mut act = activate(s as u32, 2, 1.0);
                act.id.sequence = 0;
                act.id.options = SIGNAL;
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const act).cast(), std::ptr::null_mut()),
                    S_OK
                );
            }
            for p in 0..PACKETS {
                for s in 0..STREAMS {
                    let (in_ptr, in_len) = pkt_ptrs[s][p];
                    let out_off = out_base + (s * PACKETS + p) * OUT_STRIDE;
                    let proc_cmd = Process {
                        id: CommandId {
                            kind: PROCESS,
                            stream: s as u32,
                            sequence: (p + 1) as u32,
                            options: SIGNAL,
                            context: ((s as u64) << 16) | (p as u64),
                        },
                        pitch_ramp: 0.0,
                        target_pitch: 1.0,
                        first_frame: 0,
                        frame_count: FRAMES as u32,
                        input_length: in_len,
                        input: in_ptr,
                        output_length: OUT_STRIDE as u32,
                        output: base.wrapping_add(out_off),
                    };
                    assert_eq!(
                        XApuEnqueueCommand(
                            handle,
                            (&raw const proc_cmd).cast(),
                            std::ptr::null_mut()
                        ),
                        S_OK
                    );
                }
            }

            let total_cmds = (STREAMS * (1 + PACKETS)) as u32;
            wait_result_count(handle, total_cmds);
            let mut got: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(STREAMS * PACKETS);
            for _ in 0..total_cmds {
                let r = wait_dequeue(handle);
                let (err, kind, stream, seq, frames, out_len) = (
                    r.error,
                    r.id.kind,
                    r.id.stream,
                    r.id.sequence,
                    r.frames,
                    r.output_length,
                );
                assert_eq!(err, S_OK);
                if kind == PROCESS {
                    assert_eq!((frames, out_len), (FRAMES as u32, OUT_STRIDE as u32));
                    // SAFETY: decoded bytes inside connection memory.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(r.output, out_len as usize) }.to_vec();
                    got.push((stream, seq, bytes));
                }
            }
            assert_eq!(XApuDisconnect(handle), S_OK);
            got.sort_by_key(|(s, seq, _)| (*s, *seq));
            got
        };

        let sync_out = run_all(false);
        let async_out = run_all(true);
        assert_eq!(sync_out.len(), STREAMS * PACKETS);
        assert_eq!(
            async_out, sync_out,
            "async parallel decode must match sync bit-for-bit"
        );
    }
}

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod console_abi {
    use super::*;

    #[test]
    fn verify_console_apu_struct_layouts() {
        assert_layout!(ConnectInput, 24, {
            process: 0, streams: 4, commands_per_stream: 8, memory: 12, frames_per_output: 16, options: 20,
        });
        assert_layout!(ConnectOutput, 16, { memory: 0, result_event: 8 });
        assert_layout!(CommandId, 24, { kind: 0, stream: 4, sequence: 8, options: 12, context: 16 });
        assert_layout!(Activate, 56, {
            id: 0, channels: 24, init_length: 28, init: 32, start_pitch: 40, processing_length: 44,
            processing: 48,
        });
        assert_layout!(Process, 64, {
            id: 0, pitch_ramp: 24, target_pitch: 28, first_frame: 32, frame_count: 36,
            input_length: 40, input: 44, output_length: 52, output: 56,
        });
        assert_layout!(ApuResult, 80, {
            id: 0, state: 24, state_data: 28, usec: 36, error: 44, frames: 48, output_length: 52,
            output: 56, pitch: 64, input_length: 68, input: 72,
        });
    }
}
