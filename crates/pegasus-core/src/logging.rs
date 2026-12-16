//! Unified `tracing` subscriber setup for PegasusVI binaries.
//!
//! Reads `PEGASUS_LOG` (falling back to `RUST_LOG`). Standard release builds
//! cap output at `INFO`, while builds enabling the `diagnostics` Cargo feature
//! unlock `DEBUG`/`TRACE` and default PegasusVI crate targets to `debug`.
//!
//! Also installs a lightweight always-on 512-line in-memory log ring buffer
//! (`tail_lines()`) so on-demand `F10` forensic snapshots include the exact
//! recent warnings and events leading up to capture with zero per-event heap
//! allocation once slots are warmed.

use std::cell::RefCell;
use std::fmt::{self, Write as _};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;

/// Capacity of the always-on in-memory log tail ring buffer.
pub const LOG_RING_CAPACITY: usize = 512;

/// Maximum formatted byte length retained per ring buffer line.
const MAX_LINE_BYTES: usize = 1024;

/// Maximum log verbosity permitted by the active Cargo feature profile.
const MAX_LEVEL: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// Fallback `EnvFilter` directive applied when neither `PEGASUS_LOG` nor `RUST_LOG` is set.
const DEFAULT_DIRECTIVES: &str = if cfg!(feature = "diagnostics") {
    "info,pegasus=debug"
} else {
    "info,pegasus=info"
};

static ERROR_COUNT: AtomicU64 = AtomicU64::new(0);
static WARN_COUNT: AtomicU64 = AtomicU64::new(0);

struct LogRing {
    slots: Vec<String>,
    next: usize,
    filled: bool,
}

impl LogRing {
    const fn empty() -> Self {
        Self {
            slots: Vec::new(),
            next: 0,
            filled: false,
        }
    }

    fn push_str(&mut self, line: &str) {
        if self.slots.len() < LOG_RING_CAPACITY {
            let mut buf = String::with_capacity(line.len().min(MAX_LINE_BYTES).max(160));
            append_bounded(&mut buf, line, MAX_LINE_BYTES);
            self.slots.push(buf);
            if self.slots.len() == LOG_RING_CAPACITY {
                self.next = 0;
                self.filled = true;
            } else {
                self.next = self.slots.len();
            }
            return;
        }
        let slot = &mut self.slots[self.next];
        slot.clear();
        append_bounded(slot, line, MAX_LINE_BYTES);
        self.next += 1;
        if self.next >= LOG_RING_CAPACITY {
            self.next = 0;
            self.filled = true;
        }
    }

    fn snapshot(&self) -> Vec<String> {
        if !self.filled {
            return self.slots.clone();
        }
        let mut out = Vec::with_capacity(self.slots.len());
        out.extend_from_slice(&self.slots[self.next..]);
        out.extend_from_slice(&self.slots[..self.next]);
        out
    }
}

fn append_bounded(dst: &mut String, src: &str, max_bytes: usize) {
    if src.len() <= max_bytes {
        dst.push_str(src);
        return;
    }
    let mut end = max_bytes;
    while end > 0 && !src.is_char_boundary(end) {
        end -= 1;
    }
    dst.push_str(&src[..end]);
}

static LOG_RING: Mutex<LogRing> = Mutex::new(LogRing::empty());

thread_local! {
    static FORMAT_SCRATCH: RefCell<String> = RefCell::new(String::with_capacity(256));
}

struct LineVisitor<'a> {
    out: &'a mut String,
    has_message: bool,
    extra_start: usize,
}

impl<'a> LineVisitor<'a> {
    fn new(out: &'a mut String) -> Self {
        let extra_start = out.len();
        Self {
            out,
            has_message: false,
            extra_start,
        }
    }

    fn push_field(&mut self, field: &Field, value: fmt::Arguments<'_>) {
        if self.out.len() >= MAX_LINE_BYTES {
            return;
        }
        if field.name() == "message" && !self.has_message {
            self.has_message = true;
            if self.out.len() > self.extra_start {
                // Prefix message before any previously formatted structured fields.
                let tail = self.out.split_off(self.extra_start);
                let _ = write!(self.out, "{value}{tail}");
            } else {
                let _ = write!(self.out, "{value}");
            }
        } else {
            let _ = write!(self.out, " {}={value}", field.name());
        }
    }
}

impl Visit for LineVisitor<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.push_field(field, format_args!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.push_field(field, format_args!("{value}"));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.push_field(field, format_args!("{value}"));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.push_field(field, format_args!("{value}"));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.push_field(field, format_args!("{value}"));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.push_field(field, format_args!("{value}"));
    }
}

/// Converts Unix epoch seconds into civil UTC `(year, month, day, hour, minute, second)`.
pub fn unix_secs_to_utc(secs: u64) -> (i32, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = (rem / 3_600) as u32;
    let minute = ((rem % 3_600) / 60) as u32;
    let second = (rem % 60) as u32;

    // Howard Hinnant's civil-from-days algorithm (proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + i64::from(m <= 2)) as i32;
    (year, m as u32, d as u32, hour, minute, second)
}

fn write_utc_timestamp(dst: &mut String) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let (y, mo, d, h, mi, s) = unix_secs_to_utc(dur.as_secs());
    let ms = dur.subsec_millis();
    let _ = write!(dst, "{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{ms:03}Z");
}

struct RingBufferLayer;

impl<S: Subscriber> Layer<S> for RingBufferLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        match *meta.level() {
            Level::ERROR => {
                ERROR_COUNT.fetch_add(1, Ordering::Relaxed);
            }
            Level::WARN => {
                WARN_COUNT.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }

        let _ = FORMAT_SCRATCH.try_with(|cell| {
            let Ok(mut scratch) = cell.try_borrow_mut() else {
                return;
            };
            scratch.clear();
            write_utc_timestamp(&mut scratch);
            let _ = write!(scratch, " {:>5} {}: ", meta.level(), meta.target());
            let mut visitor = LineVisitor::new(&mut scratch);
            event.record(&mut visitor);
            // Flatten any embedded newlines so one event stays on one log line.
            if scratch.contains('\n') || scratch.contains('\r') {
                let flattened = scratch.replace(['\r', '\n'], " ");
                scratch.clear();
                scratch.push_str(&flattened);
            }
            let mut ring = LOG_RING.lock().unwrap_or_else(|p| p.into_inner());
            ring.push_str(&scratch);
        });
    }
}

/// Returns up to the most recent [`LOG_RING_CAPACITY`] (512) formatted tracing
/// lines in chronological order (oldest to newest).
pub fn tail_lines() -> Vec<String> {
    LOG_RING
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .snapshot()
}

/// Returns cumulative `(error_count, warn_count)` seen by the tracing ring layer.
pub fn severity_counts() -> (u64, u64) {
    (
        ERROR_COUNT.load(Ordering::Relaxed),
        WARN_COUNT.load(Ordering::Relaxed),
    )
}

/// Installs the global stderr `tracing` subscriber (idempotent on repeat calls).
pub fn init_subscriber() {
    let env_filter = crate::env::var("PEGASUS_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|spec| EnvFilter::try_new(spec).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT_DIRECTIVES));

    let _ = tracing_subscriber::registry()
        .with(MAX_LEVEL)
        .with(env_filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .with(RingBufferLayer)
        .try_init();
}

pub use init_subscriber as init;

#[cfg(test)]
mod tests {
    use super::{LOG_RING_CAPACITY, LogRing, unix_secs_to_utc};

    #[test]
    fn log_ring_preserves_order_and_wraps_at_512() {
        let mut ring = LogRing::empty();
        assert!(ring.snapshot().is_empty());

        for i in 0..10 {
            ring.push_str(&format!("line-{i}"));
        }
        let early = ring.snapshot();
        assert_eq!(early.len(), 10);
        assert_eq!(early[0], "line-0");
        assert_eq!(early[9], "line-9");

        for i in 10..(LOG_RING_CAPACITY + 37) {
            ring.push_str(&format!("line-{i}"));
        }
        let wrapped = ring.snapshot();
        assert_eq!(wrapped.len(), LOG_RING_CAPACITY);
        assert_eq!(wrapped[0], "line-37");
        assert_eq!(
            wrapped[LOG_RING_CAPACITY - 1],
            format!("line-{}", LOG_RING_CAPACITY + 36)
        );
    }

    #[test]
    fn unix_secs_to_utc_matches_known_dates() {
        assert_eq!(unix_secs_to_utc(0), (1970, 1, 1, 0, 0, 0));
        // 2026-12-15T07:38:25Z
        assert_eq!(unix_secs_to_utc(1_797_320_305), (2026, 12, 15, 7, 38, 25));
        // Leap day 2024-02-29T23:59:59Z
        assert_eq!(unix_secs_to_utc(1_709_251_199), (2024, 2, 29, 23, 59, 59));
    }
}
