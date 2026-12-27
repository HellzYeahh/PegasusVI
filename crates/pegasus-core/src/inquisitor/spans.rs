//! Lock-free per-thread span & engine subsystem tracer.
//!
//! - When `!inquisitor::is_enabled()`, [`span`] executes a single relaxed atomic
//!   load (`~0.5 ns`) and returns an inert [`SpanGuard`] with zero TLS access and
//!   zero allocations.
//! - When enabled, each participating thread lazily registers one fixed-capacity
//!   [`ThreadSpanBuffer`] (`16` active nested slots + `256` completed ring slots)
//!   into a global registry so the Watchdog thread can lock-freely snapshot every
//!   thread's **currently open (in-flight)** span stack and recent completed spans
//!   (`>= 0.5 ms`) with zero per-frame heap allocations and zero UB (all shared
//!   fields use atomic loads/stores guarded by per-slot seqlock sequence numbers).

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock};

use super::config::is_enabled;
use super::{current_tid, qpc_now, qpc_to_ms};

/// Maximum concurrently nested active spans tracked per thread.
pub const ACTIVE_SPAN_DEPTH: usize = 16;

/// Fixed completed-span ring capacity per thread (must be a power of two).
pub const COMPLETED_RING_CAPACITY: usize = 256;
const RING_MASK: usize = COMPLETED_RING_CAPACITY - 1;

const SLOT_INACTIVE: u8 = u8::MAX;
const SLOT_OVERFLOW: u8 = u8::MAX - 1;
const THREAD_NAME_CAP: usize = 48;

/// Engine and RAGE subsystem boundaries traced by Inquisitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpanKind {
    SimTick = 0,
    QueueSubmit = 1,
    QueueLockWait = 2,
    PresentWait = 3,
    FenceWait = 4,
    SubrenderSched = 5,
    FgLead = 6,
    CpuTurbo = 7,
    ClwbFlush = 8,
    DirectRage = 9,
    RtBlasBuild = 10,
    RtTlasBuild = 11,
    RtSlotRemake = 12,
    OmmBake = 13,
    PsoCompile = 14,
    ShaderTranslate = 15,
    DStorageIo = 16,
    ResidentBarUpload = 17,
    RrObjectMvs = 18,
    BarrierFlush = 19,
    FramegraphCompile = 20,
    HudOverlay = 21,
    SentinelReduce = 22,
    ExternalTitleHook = 23,
    Custom = 24,
}

impl SpanKind {
    /// Canonical subsystem name for verdicts, tables, and JSON dossiers.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SimTick => "SimTick",
            Self::QueueSubmit => "QueueSubmit",
            Self::QueueLockWait => "QueueLockWait",
            Self::PresentWait => "PresentWait",
            Self::FenceWait => "FenceWait",
            Self::SubrenderSched => "SubrenderSched",
            Self::FgLead => "FgLead",
            Self::CpuTurbo => "CpuTurbo",
            Self::ClwbFlush => "ClwbFlush",
            Self::DirectRage => "DirectRage",
            Self::RtBlasBuild => "RtBlasBuild",
            Self::RtTlasBuild => "RtTlasBuild",
            Self::RtSlotRemake => "RtSlotRemake",
            Self::OmmBake => "OmmBake",
            Self::PsoCompile => "PsoCompile",
            Self::ShaderTranslate => "ShaderTranslate",
            Self::DStorageIo => "DStorageIo",
            Self::ResidentBarUpload => "ResidentBarUpload",
            Self::RrObjectMvs => "RrObjectMvs",
            Self::BarrierFlush => "BarrierFlush",
            Self::FramegraphCompile => "FramegraphCompile",
            Self::HudOverlay => "HudOverlay",
            Self::SentinelReduce => "SentinelReduce",
            Self::ExternalTitleHook => "ExternalTitleHook",
            Self::Custom => "Custom",
        }
    }

    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::SimTick,
            1 => Self::QueueSubmit,
            2 => Self::QueueLockWait,
            3 => Self::PresentWait,
            4 => Self::FenceWait,
            5 => Self::SubrenderSched,
            6 => Self::FgLead,
            7 => Self::CpuTurbo,
            8 => Self::ClwbFlush,
            9 => Self::DirectRage,
            10 => Self::RtBlasBuild,
            11 => Self::RtTlasBuild,
            12 => Self::RtSlotRemake,
            13 => Self::OmmBake,
            14 => Self::PsoCompile,
            15 => Self::ShaderTranslate,
            16 => Self::DStorageIo,
            17 => Self::ResidentBarUpload,
            18 => Self::RrObjectMvs,
            19 => Self::BarrierFlush,
            20 => Self::FramegraphCompile,
            21 => Self::HudOverlay,
            22 => Self::SentinelReduce,
            23 => Self::ExternalTitleHook,
            _ => Self::Custom,
        }
    }
}

/// Snapshot of a span currently in-flight on a thread at watchdog capture time.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveSpanSample {
    pub tid: u32,
    pub depth: u8,
    pub kind: SpanKind,
    pub tag: &'static str,
    pub detail: u64,
    pub elapsed_ms: f32,
    pub start_qpc: u64,
}

/// Snapshot of a recently completed span from a thread's fixed ring buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedSpanSample {
    pub tid: u32,
    pub depth: u8,
    pub kind: SpanKind,
    pub tag: &'static str,
    pub detail: u64,
    pub duration_ms: f32,
    pub start_qpc: u64,
    pub end_qpc: u64,
}

/// Per-thread snapshot of active in-flight and recent completed spans.
#[derive(Debug, Clone)]
pub struct ThreadSpanSnapshot {
    pub tid: u32,
    pub thread_name: String,
    pub role_tag: Option<&'static str>,
    pub alive: bool,
    pub active_spans: Vec<ActiveSpanSample>,
    pub completed_spans: Vec<CompletedSpanSample>,
}

struct AtomicActiveSlot {
    seq: AtomicU64,
    active: AtomicBool,
    kind: AtomicU8,
    tag_ptr: AtomicUsize,
    tag_len: AtomicUsize,
    detail: AtomicU64,
    start_qpc: AtomicU64,
}

impl AtomicActiveSlot {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            active: AtomicBool::new(false),
            kind: AtomicU8::new(SpanKind::Custom as u8),
            tag_ptr: AtomicUsize::new(0),
            tag_len: AtomicUsize::new(0),
            detail: AtomicU64::new(0),
            start_qpc: AtomicU64::new(0),
        }
    }

    #[inline]
    fn write_open(&self, kind: SpanKind, tag: &'static str, detail: u64, start_qpc: u64) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        self.kind.store(kind as u8, Ordering::Relaxed);
        self.tag_ptr.store(tag.as_ptr() as usize, Ordering::Relaxed);
        self.tag_len.store(tag.len(), Ordering::Relaxed);
        self.detail.store(detail, Ordering::Relaxed);
        self.start_qpc.store(start_qpc, Ordering::Relaxed);
        self.active.store(true, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn write_close(&self) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        self.active.store(false, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    fn read_consistent(&self, tid: u32, depth: u8, now_qpc: u64) -> Option<ActiveSpanSample> {
        for _ in 0..6 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            if !self.active.load(Ordering::Relaxed) {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return None;
                }
                continue;
            }
            let kind = SpanKind::from_u8(self.kind.load(Ordering::Relaxed));
            let ptr = self.tag_ptr.load(Ordering::Relaxed);
            let len = self.tag_len.load(Ordering::Relaxed);
            let detail = self.detail.load(Ordering::Relaxed);
            let start_qpc = self.start_qpc.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                let tag = reconstruct_static_str(ptr, len);
                let elapsed_ms = qpc_to_ms(now_qpc.saturating_sub(start_qpc));
                return Some(ActiveSpanSample {
                    tid,
                    depth,
                    kind,
                    tag,
                    detail,
                    elapsed_ms,
                    start_qpc,
                });
            }
        }
        None
    }
}

struct AtomicCompletedSlot {
    seq: AtomicU64,
    populated: AtomicBool,
    kind: AtomicU8,
    depth: AtomicU8,
    tag_ptr: AtomicUsize,
    tag_len: AtomicUsize,
    detail: AtomicU64,
    start_qpc: AtomicU64,
    end_qpc: AtomicU64,
}

impl AtomicCompletedSlot {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            populated: AtomicBool::new(false),
            kind: AtomicU8::new(SpanKind::Custom as u8),
            depth: AtomicU8::new(0),
            tag_ptr: AtomicUsize::new(0),
            tag_len: AtomicUsize::new(0),
            detail: AtomicU64::new(0),
            start_qpc: AtomicU64::new(0),
            end_qpc: AtomicU64::new(0),
        }
    }

    #[inline]
    fn write(
        &self,
        depth: u8,
        kind: SpanKind,
        tag: &'static str,
        detail: u64,
        start_qpc: u64,
        end_qpc: u64,
    ) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        self.kind.store(kind as u8, Ordering::Relaxed);
        self.depth.store(depth, Ordering::Relaxed);
        self.tag_ptr.store(tag.as_ptr() as usize, Ordering::Relaxed);
        self.tag_len.store(tag.len(), Ordering::Relaxed);
        self.detail.store(detail, Ordering::Relaxed);
        self.start_qpc.store(start_qpc, Ordering::Relaxed);
        self.end_qpc.store(end_qpc, Ordering::Relaxed);
        self.populated.store(true, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    fn read_consistent(
        &self,
        tid: u32,
        since_qpc: u64,
        min_ms: f32,
    ) -> Option<CompletedSpanSample> {
        for _ in 0..4 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            if !self.populated.load(Ordering::Relaxed) {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return None;
                }
                continue;
            }
            let end_qpc = self.end_qpc.load(Ordering::Relaxed);
            if end_qpc < since_qpc {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return None;
                }
                continue;
            }
            let start_qpc = self.start_qpc.load(Ordering::Relaxed);
            let duration_ms = qpc_to_ms(end_qpc.saturating_sub(start_qpc));
            if duration_ms < min_ms {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return None;
                }
                continue;
            }
            let kind = SpanKind::from_u8(self.kind.load(Ordering::Relaxed));
            let depth = self.depth.load(Ordering::Relaxed);
            let ptr = self.tag_ptr.load(Ordering::Relaxed);
            let len = self.tag_len.load(Ordering::Relaxed);
            let detail = self.detail.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return Some(CompletedSpanSample {
                    tid,
                    depth,
                    kind,
                    tag: reconstruct_static_str(ptr, len),
                    detail,
                    duration_ms,
                    start_qpc,
                    end_qpc,
                });
            }
        }
        None
    }
}

#[inline]
fn reconstruct_static_str(ptr: usize, len: usize) -> &'static str {
    if ptr == 0 || len == 0 {
        return "";
    }
    // SAFETY: `ptr` and `len` are always written together from a `&'static str`
    // inside a seqlock-verified read (`s1 == s2`).
    let bytes = unsafe { core::slice::from_raw_parts(ptr as *const u8, len) };
    core::str::from_utf8(bytes).unwrap_or("")
}

pub(crate) struct ThreadSpanBuffer {
    tid: u32,
    alive: AtomicBool,
    role_code: AtomicU8,
    name_len: AtomicU8,
    name_bytes: [AtomicU8; THREAD_NAME_CAP],
    active: [AtomicActiveSlot; ACTIVE_SPAN_DEPTH],
    completed_write: AtomicU64,
    completed: [AtomicCompletedSlot; COMPLETED_RING_CAPACITY],
}

impl ThreadSpanBuffer {
    fn new(tid: u32, thread_name: Option<&str>) -> Self {
        let buf = Self {
            tid,
            alive: AtomicBool::new(true),
            role_code: AtomicU8::new(u8::MAX),
            name_len: AtomicU8::new(0),
            name_bytes: [const { AtomicU8::new(0) }; THREAD_NAME_CAP],
            active: [const { AtomicActiveSlot::empty() }; ACTIVE_SPAN_DEPTH],
            completed_write: AtomicU64::new(0),
            completed: [const { AtomicCompletedSlot::empty() }; COMPLETED_RING_CAPACITY],
        };
        if let Some(name) = thread_name {
            buf.set_name(name);
        }
        buf
    }

    fn set_name(&self, name: &str) {
        let bytes = name.as_bytes();
        let mut end = bytes.len().min(THREAD_NAME_CAP);
        while end > 0 && !name.is_char_boundary(end) {
            end -= 1;
        }
        for (i, &b) in bytes[..end].iter().enumerate() {
            self.name_bytes[i].store(b, Ordering::Relaxed);
        }
        self.name_len.store(end as u8, Ordering::Release);
    }

    fn read_name(&self) -> String {
        let len = (self.name_len.load(Ordering::Acquire) as usize).min(THREAD_NAME_CAP);
        let mut raw = [0u8; THREAD_NAME_CAP];
        for (i, dst) in raw[..len].iter_mut().enumerate() {
            *dst = self.name_bytes[i].load(Ordering::Relaxed);
        }
        String::from_utf8_lossy(&raw[..len]).into_owned()
    }

    #[inline]
    fn record_completed(
        &self,
        depth: u8,
        kind: SpanKind,
        tag: &'static str,
        detail: u64,
        start_qpc: u64,
        end_qpc: u64,
    ) {
        let idx = self.completed_write.fetch_add(1, Ordering::Relaxed) as usize;
        self.completed[idx & RING_MASK].write(depth, kind, tag, detail, start_qpc, end_qpc);
    }

    fn snapshot(&self, now_qpc: u64, since_qpc: u64, min_completed_ms: f32) -> ThreadSpanSnapshot {
        let mut active_spans = Vec::new();
        for (depth, slot) in self.active.iter().enumerate() {
            if let Some(sample) = slot.read_consistent(self.tid, depth as u8, now_qpc) {
                active_spans.push(sample);
            }
        }
        let mut completed_spans = Vec::new();
        let written = self.completed_write.load(Ordering::Acquire);
        let count = (written as usize).min(COMPLETED_RING_CAPACITY);
        let start_idx = written.saturating_sub(count as u64);
        for offset in 0..count {
            let slot_idx = ((start_idx + offset as u64) as usize) & RING_MASK;
            if let Some(sample) =
                self.completed[slot_idx].read_consistent(self.tid, since_qpc, min_completed_ms)
            {
                completed_spans.push(sample);
            }
        }
        completed_spans.sort_by(|a, b| b.duration_ms.total_cmp(&a.duration_ms));

        let role_tag = match self.role_code.load(Ordering::Relaxed) {
            u8::MAX => None,
            code => super::watchdog::ThreadRole::from_u8(code).map(|r| r.as_str()),
        };

        ThreadSpanSnapshot {
            tid: self.tid,
            thread_name: self.read_name(),
            role_tag,
            alive: self.alive.load(Ordering::Acquire),
            active_spans,
            completed_spans,
        }
    }
}

struct TlsSpanState {
    buf: Arc<ThreadSpanBuffer>,
    depth: u8,
}

impl Drop for TlsSpanState {
    fn drop(&mut self) {
        self.buf.alive.store(false, Ordering::Release);
    }
}

static SPAN_REGISTRY: OnceLock<Mutex<Vec<Arc<ThreadSpanBuffer>>>> = OnceLock::new();

fn registry() -> &'static Mutex<Vec<Arc<ThreadSpanBuffer>>> {
    SPAN_REGISTRY.get_or_init(|| Mutex::new(Vec::with_capacity(32)))
}

thread_local! {
    static TLS_SPAN: RefCell<Option<TlsSpanState>> = const { RefCell::new(None) };
}

fn ensure_tls_registered(slot: &mut Option<TlsSpanState>) -> &mut TlsSpanState {
    if slot.is_none() {
        let tid = current_tid();
        let current = std::thread::current();
        let name = current.name();
        let buf = Arc::new(ThreadSpanBuffer::new(tid, name));
        if let Ok(mut reg) = registry().lock() {
            // Prune exited threads with no remaining active spans if registry grows large.
            if reg.len() >= 64 {
                reg.retain(|b| {
                    b.alive.load(Ordering::Acquire)
                        || b.active.iter().any(|s| s.active.load(Ordering::Relaxed))
                });
            }
            reg.push(Arc::clone(&buf));
        }
        *slot = Some(TlsSpanState { buf, depth: 0 });
    }
    slot.as_mut().expect("TLS span state initialized")
}

/// Associates a monitored [`super::watchdog::ThreadRole`] and current thread name
/// with this thread's span buffer so snapshots label it cleanly.
pub(crate) fn tag_current_thread_role(role: super::watchdog::ThreadRole) {
    let _ = TLS_SPAN.try_with(|cell| {
        if let Ok(mut opt) = cell.try_borrow_mut() {
            let state = ensure_tls_registered(&mut opt);
            state.buf.role_code.store(role as u8, Ordering::Release);
            if let Some(name) = std::thread::current().name() {
                state.buf.set_name(name);
            }
        }
    });
}

/// RAII span guard returned by [`span`].
///
/// When Inquisitor is disabled, `slot_idx == u8::MAX` and `Drop` is a single
/// predicted-taken branch (`~0.5 ns`).
pub struct SpanGuard {
    slot_idx: u8,
    depth: u8,
    kind: SpanKind,
    tag: &'static str,
    detail: u64,
    start_qpc: u64,
    _not_send: PhantomData<*mut ()>,
}

impl SpanGuard {
    #[inline(always)]
    const fn inactive() -> Self {
        Self {
            slot_idx: SLOT_INACTIVE,
            depth: 0,
            kind: SpanKind::Custom,
            tag: "",
            detail: 0,
            start_qpc: 0,
            _not_send: PhantomData,
        }
    }

    /// Returns `true` if this guard actively recorded a span.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.slot_idx != SLOT_INACTIVE
    }
}

/// Enters a lock-free traced subsystem span.
///
/// Zero-overhead fast path when `!inquisitor::is_enabled()`: single relaxed atomic
/// load, zero TLS lookup, zero heap allocations.
#[inline]
pub fn span(kind: SpanKind, tag: &'static str, detail: u64) -> SpanGuard {
    if !is_enabled() {
        return SpanGuard::inactive();
    }
    span_slow(kind, tag, detail)
}

#[cold]
#[inline(never)]
fn span_slow(kind: SpanKind, tag: &'static str, detail: u64) -> SpanGuard {
    let start_qpc = qpc_now();
    let mut slot_idx = SLOT_INACTIVE;
    let mut depth_out = 0u8;

    let _ = TLS_SPAN.try_with(|cell| {
        if let Ok(mut opt) = cell.try_borrow_mut() {
            let state = ensure_tls_registered(&mut opt);
            let d = state.depth;
            depth_out = d;
            state.depth = d.saturating_add(1);
            if (d as usize) < ACTIVE_SPAN_DEPTH {
                state.buf.active[d as usize].write_open(kind, tag, detail, start_qpc);
                slot_idx = d;
            } else {
                slot_idx = SLOT_OVERFLOW;
            }
        }
    });

    SpanGuard {
        slot_idx,
        depth: depth_out,
        kind,
        tag,
        detail,
        start_qpc,
        _not_send: PhantomData,
    }
}

impl Drop for SpanGuard {
    #[inline]
    fn drop(&mut self) {
        if self.slot_idx == SLOT_INACTIVE {
            return;
        }
        self.drop_slow();
    }
}

impl SpanGuard {
    #[cold]
    #[inline(never)]
    fn drop_slow(&mut self) {
        let end_qpc = qpc_now();
        let slot = self.slot_idx;
        let depth = self.depth;
        let kind = self.kind;
        let tag = self.tag;
        let detail = self.detail;
        let start_qpc = self.start_qpc;

        let _ = TLS_SPAN.try_with(|cell| {
            if let Ok(mut opt) = cell.try_borrow_mut()
                && let Some(state) = opt.as_mut()
            {
                state.depth = state.depth.saturating_sub(1);
                if (slot as usize) < ACTIVE_SPAN_DEPTH {
                    state.buf.active[slot as usize].write_close();
                }
                state
                    .buf
                    .record_completed(depth, kind, tag, detail, start_qpc, end_qpc);
            }
        });
    }
}

/// Captures a lock-free snapshot of all registered threads' currently in-flight spans
/// and recent completed spans with `end_qpc >= since_qpc` and `duration_ms >= min_completed_ms`.
pub fn snapshot_all_threads(
    now_qpc: u64,
    since_qpc: u64,
    min_completed_ms: f32,
) -> Vec<ThreadSpanSnapshot> {
    let buffers: Vec<Arc<ThreadSpanBuffer>> = match registry().lock() {
        Ok(reg) => reg.clone(),
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::with_capacity(buffers.len());
    for buf in buffers {
        let snap = buf.snapshot(now_qpc, since_qpc, min_completed_ms);
        if snap.alive || !snap.active_spans.is_empty() || !snap.completed_spans.is_empty() {
            out.push(snap);
        }
    }
    out
}

/// Captures a lock-free snapshot of a single thread's active and recent completed spans.
pub fn snapshot_thread(
    tid: u32,
    now_qpc: u64,
    since_qpc: u64,
    min_completed_ms: f32,
) -> Option<ThreadSpanSnapshot> {
    let target: Option<Arc<ThreadSpanBuffer>> = registry()
        .lock()
        .ok()
        .and_then(|reg| reg.iter().rev().find(|b| b.tid == tid).cloned());
    target.map(|b| b.snapshot(now_qpc, since_qpc, min_completed_ms))
}

#[cfg(test)]
pub(crate) fn registered_thread_count() -> usize {
    registry().lock().map(|r| r.len()).unwrap_or(0)
}

#[cfg(test)]
pub(crate) fn reset_spans_for_tests() {
    if let Ok(mut reg) = registry().lock() {
        reg.clear();
    }
    let _ = TLS_SPAN.try_with(|cell| {
        if let Ok(mut opt) = cell.try_borrow_mut() {
            *opt = None;
        }
    });
}
