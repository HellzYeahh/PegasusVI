//! Xbox audio DSP runtime (`chad.dll`): partitioned overlap-save convolution
//! reverb and asynchronous off-thread DSP command dispatch (`async_dsp`).
//!
//! Titles establish a DSP session over a backing buffer, activate individual
//! processing streams (receiving a polled completion status header), and submit
//! fixed-size float blocks paired with linear start/end gain ramps. Mono
//! 1024-sample convolution streams execute through our radix-4 real FFT
//! ([`fft`]) and runtime-dispatched partitioned convolver ([`convolution`]) on
//! a dedicated background DSP worker pool (`pegasus-dsp-*`), preserving strict
//! per-stream FIFO ordering, zero title-thread FFT stalls, and synchronous drain
//! on `XDspDeactivate`; unimplemented transform modes emit silence while
//! publishing normal completion tickets.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};

mod convolution;
mod fft;
#[cfg(test)]
mod tests;

use self::convolution::PartitionedReverb;
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const HR_E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const HR_E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const MIN_BACKING_BYTES: u32 = 0x1_0000;
const MAX_BACKING_BYTES: u32 = 0x1F40_0000;
const MAX_IR_SECONDS: u32 = 0x80;
const MAX_STREAM_CAP: u32 = 0x100;
const MAX_CHANNEL_CAP: u32 = 2;

const CONVOLUTION: u32 = 1;
const OPT_REQUIRES_STEREO_MASK: u32 = 0x2 | 0x8;
const OPT_DISALLOWED_ON_CONVOLUTION: u32 = 0x4;

/// Number of mono samples processed per 2048-point overlap-save FFT block.
const BLOCK_SIZE: usize = 1 << 10;

/// Dedicated background worker thread count for `async_dsp` (parallelizes
/// independent streams without competing with render/subrender threads).
const DSP_WORKER_THREADS: usize = 2;

static ASYNC_DSP_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static ASYNC_DSP_COMPLETED: AtomicU64 = AtomicU64::new(0);

fn parse_async_dsp_env(raw: Option<&std::ffi::OsStr>) -> bool {
    match raw {
        None => true,
        Some(v) => {
            let trimmed = v.to_string_lossy();
            let s = trimmed.trim();
            !(s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false"))
        }
    }
}

/// Returns whether asynchronous off-thread DSP execution is enabled (`PEGASUS_ASYNC_DSP=1` default).
#[inline]
fn async_dsp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_async_dsp_env(pegasus_core::env::var_os("PEGASUS_ASYNC_DSP").as_deref());
        tracing::info!(
            enabled = on,
            workers = DSP_WORKER_THREADS,
            "dsp: async_dsp off-thread audio convolution pool policy"
        );
        on
    })
}

/// Returns `(submitted_blocks, completed_blocks)` telemetry for `async_dsp`.
#[allow(dead_code)]
pub fn async_dsp_stats() -> (u64, u64) {
    (
        ASYNC_DSP_SUBMITTED.load(Ordering::Relaxed),
        ASYNC_DSP_COMPLETED.load(Ordering::Relaxed),
    )
}

/// Live `chad.dll` connection tracking the stream slot ceiling atomically.
pub struct Dsp {
    stream_limit: u32,
    live_streams: AtomicU32,
}

impl Dsp {
    fn try_reserve_stream(&self) -> bool {
        let mut used = self.live_streams.load(Ordering::Acquire);
        loop {
            if used >= self.stream_limit {
                return false;
            }
            match self.live_streams.compare_exchange_weak(
                used,
                used + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => used = actual,
            }
        }
    }

    fn release_stream(&self) {
        self.live_streams.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Packed stream activation parameters (`XDspStreamDescription`).
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// Polled per-stream completion block shared with title audio threads.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

/// Single queued DSP work item executed in strict FIFO order per stream.
#[derive(Clone, Copy)]
struct QueuedDspJob {
    seq: u32,
    gains: [f32; 2],
    input_va: usize,
    output_va: usize,
}

struct StreamQueueState {
    convolver: Option<PartitionedReverb>,
    queue: VecDeque<QueuedDspJob>,
    /// True while a DSP worker owns `convolver` and is actively draining `queue`.
    in_flight: bool,
    /// Number of queued + running jobs not yet published to `status_block.completed`.
    pending_count: usize,
    #[cfg(test)]
    last_worker_thread: Option<std::thread::ThreadId>,
}

/// Shared per-stream execution core keeping `status_block` at a fixed address
/// while allowing lock-free title-thread enqueues and unlocked worker FFT execution.
struct StreamCore {
    block_frames: u32,
    channel_count: u32,
    status_block: Box<Status>,
    state: Mutex<StreamQueueState>,
    drained: Condvar,
}

// SAFETY: `status_block` is updated strictly via atomic/volatile stores with
// `Release` completion semantics, and `StreamCore` stays alive until `XDspDeactivate`
// drains all queued/running jobs on this stream.
unsafe impl Send for StreamCore {}
// SAFETY: all mutable stream state is synchronized via `state` mutex and atomic completion.
unsafe impl Sync for StreamCore {}

impl StreamCore {
    fn status_ptr(&self) -> *const Status {
        &*self.status_block
    }

    fn next_ticket_and_publish_submitted(&self) -> u32 {
        let base = (&*self.status_block as *const Status).cast_mut();
        // SAFETY: `XDspSubmitCommand` is serialized per stream by title callers;
        // atomic fetch_add on `submitted` produces strictly monotonic tickets.
        let prev = unsafe {
            AtomicU32::from_ptr(&raw mut (*base).submitted).fetch_add(1, Ordering::AcqRel)
        };
        prev.wrapping_add(1)
    }

    fn publish_completed(&self, seq: u32) {
        let base = (&*self.status_block as *const Status).cast_mut();
        // SAFETY: `Status` is `#[repr(C)]`; `Release` orders all written output
        // PCM floats ahead of title polling `status.completed >= seq`.
        unsafe {
            std::ptr::write_volatile(&raw mut (*base).result, S_OK);
            AtomicU32::from_ptr(&raw mut (*base).completed).store(seq, Ordering::Release);
        }
    }

    /// Executes one DSP block completely unlocked using `convolver` (or emits silence
    /// for unimplemented stream shapes).
    fn run_job(&self, convolver: &mut Option<PartitionedReverb>, job: QueuedDspJob) {
        let out_ptr = job.output_va as *mut f32;
        if !out_ptr.is_null() {
            let in_ptr = job.input_va as *const f32;
            let ran_convolver = match convolver.as_mut() {
                Some(engine) if !in_ptr.is_null() => {
                    // Separate read and write scopes so in-place commands (`input == output`)
                    // never form simultaneous shared and mutable references.
                    {
                        // SAFETY: mono 1024-sample convolution stream provides `BLOCK_SIZE` f32s;
                        // caller retains buffer ownership until `status.completed >= job.seq`.
                        let input_block = unsafe { &*in_ptr.cast::<[f32; BLOCK_SIZE]>() };
                        engine.ingest_and_convolve(input_block);
                    }
                    {
                        // SAFETY: input borrow ended; output buffer holds `BLOCK_SIZE` f32s.
                        let output_block = unsafe { &mut *out_ptr.cast::<[f32; BLOCK_SIZE]>() };
                        engine.synthesize_output(output_block, job.gains);
                    }
                    true
                }
                _ => false,
            };
            if !ran_convolver {
                let total_floats = (self.block_frames as usize) * (self.channel_count as usize);
                let total_bytes = total_floats * size_of::<f32>();
                // SAFETY: caller's output buffer spans one block for this stream configuration.
                unsafe { std::ptr::write_bytes(out_ptr.cast::<u8>(), 0, total_bytes) };
            }
        }
        self.publish_completed(job.seq);
    }

    /// Blocks until every job submitted on this stream has completed and been published.
    fn drain(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.pending_count > 0 || st.in_flight {
            st = self.drained.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Dedicated background worker pool offloading DSP convolution passes off title threads.
struct DspWorkerPool {
    ready_streams: Mutex<VecDeque<Arc<StreamCore>>>,
    wake: Condvar,
}

static DSP_WORKERS: LazyLock<Arc<DspWorkerPool>> = LazyLock::new(|| {
    let pool = Arc::new(DspWorkerPool {
        ready_streams: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    });
    for idx in 0..DSP_WORKER_THREADS {
        let worker_pool = Arc::clone(&pool);
        let _ = std::thread::Builder::new()
            .name(format!("pegasus-dsp-{idx}"))
            .spawn(move || {
                pegasus_tracy::thread_name("pegasus-dsp-worker");
                crate::modules::placement::pin_title_thread();
                worker_pool.worker_loop();
            });
    }
    pool
});

impl DspWorkerPool {
    fn schedule(&self, stream: Arc<StreamCore>) {
        let mut q = self.ready_streams.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(stream);
        drop(q);
        self.wake.notify_one();
    }

    fn worker_loop(&self) {
        // Elevate DSP convolution workers with MMCSS "Pro Audio" + TIME_CRITICAL + MXCSR FTZ/DAZ
        // once for the lifetime of the thread so reverb never starves behind render/pacer threads.
        let _audio_rt = crate::audio_rt::AudioRtGuard::enter("pegasus-dsp-worker", None);
        loop {
            let stream = {
                let mut q = self.ready_streams.lock().unwrap_or_else(|e| e.into_inner());
                while q.is_empty() {
                    q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                q.pop_front()
            };
            let Some(core) = stream else {
                continue;
            };
            loop {
                let (job, mut convolver) = {
                    let mut st = core.state.lock().unwrap_or_else(|e| e.into_inner());
                    match st.queue.pop_front() {
                        Some(next_job) => {
                            let conv = st.convolver.take();
                            (next_job, conv)
                        }
                        None => {
                            st.in_flight = false;
                            if st.pending_count == 0 {
                                core.drained.notify_all();
                            }
                            break;
                        }
                    }
                };
                // Execute full 2048-pt FFT + partitioned MAC + IFFT strictly unlocked!
                core.run_job(&mut convolver, job);
                ASYNC_DSP_COMPLETED.fetch_add(1, Ordering::Relaxed);

                let mut st = core.state.lock().unwrap_or_else(|e| e.into_inner());
                st.convolver = convolver;
                #[cfg(test)]
                {
                    st.last_worker_thread = Some(std::thread::current().id());
                }
                st.pending_count = st.pending_count.saturating_sub(1);
                if st.queue.is_empty() {
                    st.in_flight = false;
                    if st.pending_count == 0 {
                        core.drained.notify_all();
                    }
                    break;
                }
            }
        }
    }
}

/// Active DSP stream binding its shared off-thread core and owning `Dsp` connection.
pub struct Stream {
    owner: *mut Dsp,
    core: Arc<StreamCore>,
    use_async: bool,
}

/// Single submitted DSP work item (`XDspCommand`).
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved_tail: u64,
}

fn validate_stream_desc(desc: &StreamDesc) -> bool {
    let mode = desc.kind;
    let flags = desc.options;
    let block_len = desc.frames;
    let ch = desc.channels;

    let geometry_valid = if mode == CONVOLUTION {
        let valid_ch = ch == 1 || ch == 2;
        let valid_len = block_len == 512 || block_len == 1024;
        valid_ch && valid_len && (flags & OPT_DISALLOWED_ON_CONVOLUTION) == 0
    } else {
        ch == 1 && matches!(block_len, 512 | 1024 | 2048)
    };
    if !geometry_valid {
        return false;
    }
    if (flags & OPT_REQUIRES_STEREO_MASK) != 0 && ch != 2 {
        return false;
    }
    true
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    let invalid_backing =
        base.is_null() || !(MIN_BACKING_BYTES..=MAX_BACKING_BYTES).contains(&base_length);
    let invalid_caps = ir_seconds > MAX_IR_SECONDS
        || max_streams > MAX_STREAM_CAP
        || max_channels > MAX_CHANNEL_CAP;
    if invalid_backing || invalid_caps {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return HR_E_POINTER;
    }

    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "dsp: connected chad.dll instance"
    );
    let instance = Box::new(Dsp {
        stream_limit: max_streams,
        live_streams: AtomicU32::new(0),
    });
    // SAFETY: `out` was checked non-null above.
    unsafe { out.write(Box::into_raw(instance)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller surrenders ownership of a handle produced by connect.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return HR_E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` is non-null and references the caller's stream descriptor.
    let cfg = unsafe { &*desc };
    if !validate_stream_desc(cfg) {
        return E_INVALIDARG;
    }

    let (mode, flags, block_frames, channel_count) =
        (cfg.kind, cfg.options, cfg.frames, cfg.channels);
    tracing::trace!(
        mode,
        flags,
        block_frames,
        channel_count,
        "dsp: activating stream"
    );

    // SAFETY: `dsp` is a live instance created by connect.
    if !unsafe { &*dsp }.try_reserve_stream() {
        return HR_E_OUTOFMEMORY;
    }

    let use_async = async_dsp_enabled();
    if use_async {
        // Ensure background DSP worker pool is started ahead of first command submission.
        let _ = &*DSP_WORKERS;
    }

    let core = Arc::new(StreamCore {
        block_frames,
        channel_count,
        status_block: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        state: Mutex::new(StreamQueueState {
            convolver: PartitionedReverb::try_from_desc(cfg),
            queue: VecDeque::new(),
            in_flight: false,
            pending_count: 0,
            #[cfg(test)]
            last_worker_thread: None,
        }),
        drained: Condvar::new(),
    });
    let status_ptr = core.status_ptr();
    let activated = Box::new(Stream {
        owner: dsp,
        core,
        use_async,
    });
    // SAFETY: both output slots were validated non-null on entry.
    unsafe {
        status.write(status_ptr);
        stream.write(Box::into_raw(activated));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller transfers ownership of an activated stream back to us.
    let owned = unsafe { Box::from_raw(stream) };
    // Synchronously drain every in-flight DSP command before freeing `Stream` & `Status`.
    owned.core.drain();
    // SAFETY: the owning `Dsp` connection outlives every active stream.
    unsafe { &*owned.owner }.release_stream();
    S_OK
}

/// Submits a DSP block to the off-thread `async_dsp` worker pool (or executes
/// synchronously when `PEGASUS_ASYNC_DSP=0`) and returns its completion ticket.
///
/// The worker writes all PCM output floats before publishing `status.completed = ticket`
/// with `Release` memory ordering so title polling threads observe complete output.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: validated non-null handles from `XDspActivate` and caller command.
    let (active, req) = unsafe { (&mut *stream, &*command) };

    let seq = active.core.next_ticket_and_publish_submitted();
    if !ticket.is_null() {
        // SAFETY: optional output ticket parameter verified non-null.
        unsafe { ticket.write(seq) };
    }
    let job = QueuedDspJob {
        seq,
        gains: req.gains,
        input_va: req.input as usize,
        output_va: req.output as usize,
    };
    ASYNC_DSP_SUBMITTED.fetch_add(1, Ordering::Relaxed);

    if active.use_async {
        let should_schedule = {
            let mut st = active.core.state.lock().unwrap_or_else(|e| e.into_inner());
            st.queue.push_back(job);
            st.pending_count += 1;
            if !st.in_flight {
                st.in_flight = true;
                true
            } else {
                false
            }
        };
        if should_schedule {
            DSP_WORKERS.schedule(Arc::clone(&active.core));
        }
    } else {
        let _ftz = crate::audio_rt::MxcsrGuard::enter();
        let mut st = active.core.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut conv = st.convolver.take();
        drop(st);
        active.core.run_job(&mut conv, job);
        ASYNC_DSP_COMPLETED.fetch_add(1, Ordering::Relaxed);
        let mut st = active.core.state.lock().unwrap_or_else(|e| e.into_inner());
        st.convolver = conv;
        #[cfg(test)]
        {
            st.last_worker_thread = Some(std::thread::current().id());
        }
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    let exports = vec![
        hle_export!(XDspConnectWithMaximumStreamLimit),
        hle_export!(XDspDisconnect),
        hle_export!(XDspActivate),
        hle_export!(XDspDeactivate),
        hle_export!(XDspSubmitCommand),
    ];
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports,
    }
}

/// Builds a default-options `StreamDesc` for unit tests in `dsp` and `convolution`.
#[cfg(test)]
pub(super) fn make_stream_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    let ir_ptr = if ir.is_empty() {
        core::ptr::null()
    } else {
        ir.as_ptr()
    };
    let ir_count = ir.len() as u32;
    StreamDesc {
        ir: ir_ptr,
        ir_floats: ir_count,
        channels,
        frames,
        options: 0,
        kind,
    }
}
