//! Live Tracy backend compiled when `--features tracy` is enabled.

use std::cell::Cell;
use std::fmt::{self, Arguments};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::{Duration, Instant};

use tracy_client as tc;

/// Internal re-export consumed by macro expansions.
pub use tracy_client as client_api;

/// Returns whether a Tracy profiler client is currently attached.
#[inline]
pub fn is_connected() -> bool {
    tc::Client::is_connected()
}

/// Waits up to `PEGASUS_TRACY_WAIT` seconds at startup for a profiler client to attach.
pub fn await_client() {
    let Ok(raw_secs) = std::env::var("PEGASUS_TRACY_WAIT") else {
        return;
    };
    let Ok(secs) = raw_secs.trim().parse::<f64>() else {
        return;
    };
    if !(secs > 0.0 && secs.is_finite()) {
        return;
    }
    let budget = Duration::from_secs_f64(secs);
    let started = Instant::now();
    eprintln!("pegasus-tracy: waiting up to {secs:.2}s for profiler client");
    while !is_connected() && started.elapsed() < budget {
        std::thread::sleep(Duration::from_millis(10));
    }
    let outcome = if is_connected() {
        "attached"
    } else {
        "timed out"
    };
    eprintln!(
        "pegasus-tracy: {outcome} after {:.2}s",
        started.elapsed().as_secs_f64()
    );
}

/// Evaluates `PEGASUS_TRACY_FINE=1` once per process to gate high-frequency zones.
#[inline]
pub fn fine_zones_enabled() -> bool {
    static FINE_ENABLED: OnceLock<bool> = OnceLock::new();
    *FINE_ENABLED.get_or_init(|| {
        std::env::var_os("PEGASUS_TRACY_FINE")
            .is_some_and(|raw| raw.to_string_lossy().trim() == "1")
    })
}

/// Static span source location backed by `tracy_client::SpanLocation`.
pub type SpanLoc = tracy_client::SpanLocation;

/// Active or inactive RAII CPU span guard.
#[must_use = "profiler zone closes immediately if not bound"]
pub struct ProfilerZone {
    active_span: Option<tc::Span>,
}

impl ProfilerZone {
    /// Creates an inactive no-op zone.
    #[inline]
    pub fn off() -> Self {
        Self { active_span: None }
    }

    /// Starts a zone at a static source location if a profiler is connected.
    #[inline]
    pub fn at(loc: &'static SpanLoc) -> Self {
        if is_connected() {
            Self {
                active_span: tc::Client::running().map(|c| c.span(loc, 0)),
            }
        } else {
            Self::off()
        }
    }

    /// Starts a dynamically named zone if a profiler is connected.
    #[inline]
    pub fn named(label: &str) -> Self {
        if is_connected() {
            Self {
                active_span: tc::Client::running().map(|c| c.span_alloc(Some(label), "", "", 0, 0)),
            }
        } else {
            Self::off()
        }
    }

    /// Starts a static zone only when fine-grained tracing is enabled.
    #[inline]
    pub fn fine_at(loc: &'static SpanLoc) -> Self {
        if fine_zones_enabled() {
            Self::at(loc)
        } else {
            Self::off()
        }
    }

    /// Returns true if this guard holds an active profiler span.
    #[inline]
    pub fn on(self: &Self) -> bool {
        self.active_span.is_some()
    }

    /// Attaches formatted text (up to 255 UTF-8 bytes on the stack) to an active zone.
    #[inline]
    pub fn text(&self, fmt_args: Arguments<'_>) {
        if let Some(active) = self.active_span.as_ref() {
            let mut buf = crate::InlineUtf8Buf::<255>::new();
            let _ = fmt::write(&mut buf, fmt_args);
            active.emit_text(buf.as_slice());
        }
    }

    /// Attaches an unsigned 64-bit value tag to an active zone.
    #[inline]
    pub fn value(&self, numeric_tag: u64) {
        if let Some(active) = self.active_span.as_ref() {
            active.emit_value(numeric_tag);
        }
    }
}

/// Signals completion of the primary presentation frame.
#[inline]
pub fn mark_primary_frame() {
    if is_connected() {
        tc::frame_mark();
    }
}

/// Internal timeline message bridge used by [`crate::message!`].
pub fn emit_timeline_msg(payload: &str) {
    if let Some(active_client) = tc::Client::running() {
        active_client.message(payload, 0);
    }
}

/// Sets the calling thread's profiler name unconditionally.
#[inline]
pub fn set_current_thread_name(label: &str) {
    if let Some(active_client) = tracy_client::Client::running() {
        active_client.set_thread_name(label);
    }
}

/// Assigns a fallback thread name once per thread without clobbering any
/// Win32 thread description already assigned by the guest title.
#[inline]
pub fn set_guest_thread_name(label: &str) {
    thread_local! {
        static INSPECTED: Cell<bool> = const { Cell::new(false) };
    }
    if INSPECTED.with(|done| done.replace(true)) {
        return;
    }
    if !has_os_thread_description() {
        set_current_thread_name(label);
    }
}

fn has_os_thread_description() -> bool {
    use windows_sys::Win32::Foundation as win_found;
    use windows_sys::Win32::System::Threading as win_thr;

    let mut desc_ptr = std::ptr::null_mut();
    // SAFETY: Queries the current thread's UTF-16 description and frees the OS buffer immediately.
    unsafe {
        if win_thr::GetThreadDescription(win_thr::GetCurrentThread(), &mut desc_ptr) < 0
            || desc_ptr.is_null()
        {
            return false;
        }
        let populated = *desc_ptr != 0;
        win_found::LocalFree(desc_ptr.cast());
        populated
    }
}

/// Direct3D 12 GPU command-queue timestamp lane for Tracy.
pub struct GpuTimelineRow {
    gpu_ctx: tracy_client::GpuContext,
    query_seq: AtomicU16,
}

impl GpuTimelineRow {
    /// Creates a new D3D12 GPU timeline row calibrated to `now` with `tick_ns` per tick.
    pub fn new(queue_label: &str, now: i64, tick_ns: f32) -> Option<Self> {
        let active_client = tracy_client::Client::running()?;
        let gpu_ctx = active_client
            .new_gpu_context(
                Some(queue_label),
                tracy_client::GpuContextType::Direct3D12,
                now,
                tick_ns,
            )
            .ok()?;
        Some(Self {
            gpu_ctx,
            query_seq: AtomicU16::new(0),
        })
    }

    /// Re-synchronizes the GPU clock domain against host time.
    #[inline]
    pub fn sync(&self, gpu_now: i64) {
        self.gpu_ctx.sync_gpu_time(gpu_now);
    }

    fn next_query_slot(&self) -> u16 {
        self.query_seq.fetch_add(1, Ordering::Relaxed)
    }

    /// Records the start timestamp of a GPU work item on this row.
    #[inline]
    pub fn begin(&self, label: &str, timestamp: i64) {
        let slot = self.next_query_slot();
        self.gpu_ctx.begin_span_alloc(label, "", "", 0, slot);
        self.gpu_ctx.upload_gpu_timestamp(slot, timestamp);
    }

    /// Records the end timestamp closing the most recent GPU work item on this row.
    #[inline]
    pub fn end(&self, timestamp: i64) {
        let slot = self.next_query_slot();
        self.gpu_ctx.end_span(slot);
        self.gpu_ctx.upload_gpu_timestamp(slot, timestamp);
    }
}

/// Emits a `&'static Location` for a string literal zone name.
#[macro_export]
macro_rules! location {
    ($label:literal) => {
        $crate::__client::span_location!($label)
    };
}

/// Creates a scoped [`Zone`] with a static label and optional formatted payload.
#[macro_export]
macro_rules! zone { ($label:literal) => { if $crate::connected() { $crate::Zone::at($crate::location!($label)) } else { $crate::Zone::off() } }; ($label:literal, $($fmt:tt)+) => {{ let guard = $crate::zone!($label); if guard.on() { guard.text(format_args!($($fmt)+)); } guard }}; }

/// High-frequency [`zone!`] gated behind `PEGASUS_TRACY_FINE=1`.
#[macro_export]
macro_rules! zone_fine { ($label:literal) => { if $crate::fine() { $crate::zone!($label) } else { $crate::Zone::off() } }; ($label:literal, $($fmt:tt)+) => { if $crate::fine() { $crate::zone!($label, $($fmt)+) } else { $crate::Zone::off() } }; }

/// Marks completion of a secondary named frame timeline.
#[macro_export]
macro_rules! frame_mark_named {
    ($series:literal) => {
        if $crate::connected() {
            $crate::__client::secondary_frame_mark!($series);
        }
    };
}

/// Records a scalar sample on the named Tracy plot when connected.
#[macro_export]
macro_rules! plot {
    ($series:literal, $sample:expr) => {
        if $crate::connected() {
            $crate::__client::plot!($series, ($sample) as f64);
        }
    };
}

/// Logs a formatted timeline message when a profiler is attached.
#[macro_export]
macro_rules! message { ($($fmt:tt)+) => { if $crate::connected() { $crate::__emit_message(&format!($($fmt)+)); } }; }
