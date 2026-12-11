//! DualSense USB audio-actuator haptics bridge (Windows).
//! Ported from lobomfz/VIctory-xmem#273
//! (`crates/victory-loader/src/haptics.rs`, f9b5585), Windows only.
//!
//! The title routes controller-actuator sounds (effect route 7) into its
//! `PadHaptics` software submix (`256`-sample planar stereo float frames at
//! `48 kHz`), which on the Xbox build has no hardware send attached.
//!
//! This module places a position-independent inline detour at the start of the
//! mixer's per-group output step (`RVA 0x04E5_9960`), copies `PadHaptics`
//! stereo frames into a bounded power-of-two ring buffer, and streams them onto
//! channels 3 and 4 (left/right voice-coil actuators) of the DualSense 4-channel
//! USB WASAPI render endpoint while leaving channels 1 and 2 (controller speaker)
//! silent.
//!
//! Environment controls:
//! - `PEGASUS_DS_HAPTICS`: `0`/`off` disables; `1`/`on` forces start; unset
//!   activates automatically whenever a PlayStation controller connects.
//! - `PEGASUS_HAPTICS_GAIN_DB`: linear output gain in dB (default `+8.0` dB).
//! - `PEGASUS_HAPTICS_LOG=1`: periodic 5-second level and throughput telemetry.

#[cfg(windows)]
use std::sync::Condvar as WakeCondvar;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering as MemOrder};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Title audio mixer ABI offsets (build 1.0.2.1).
const MIXER_OUTPUT_RVA: usize = 0x04E5_9960;
/// First 17 position-independent bytes of the mixer's per-group output routine:
/// `push rsi; push rdi; push rbx; sub rsp, 0xa0; mov rsi, [rcx + 0x7b0]`.
const MIXER_OUTPUT_PROLOGUE: [u8; 17] = [
    0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA0, 0x00, 0x00, 0x00, 0x48, 0x8B, 0xB1, 0xB0, 0x07, 0x00,
    0x00,
];
const MIX_GROUP_MGR_RVA: usize = 0x0A92_4088;
const PAD_HAPTICS_IDX_RVA: usize = 0x0AA3_6944;
const MGR_COUNT_OFF: usize = 0x14;
const MGR_TABLE_OFF: usize = 0x18;
const MIX_GROUP_STRIDE: usize = 0x820;
const GROUP_CHANNEL_PTRS_OFF: usize = 0x670;
const GROUP_OUTPUT_OBJ_OFF: usize = 0x7B0;
const GROUP_SEND_COUNT_OFF: usize = 0x7CC;
const GROUP_CHANNEL_COUNT_OFF: usize = 0x7D0;

/// Mixer submix geometry and FIFO sizing.
const MIXER_FRAME_SAMPLES: usize = 256;
const AUDIO_SAMPLE_RATE_HZ: u32 = 48_000;
/// Power-of-two ring capacity in stereo frames (~85.3 ms at 48 kHz).
const FIFO_CAPACITY_FRAMES: usize = 4096;
/// Latency ceiling kept queued ahead of the WASAPI sink (~42.7 ms at 48 kHz).
const MAX_QUEUED_FRAMES: usize = 2048;
/// Default dB boost applied before clamping (headroom-safe for -5 dBFS peaks).
const DEFAULT_ACTUATOR_GAIN_DB: f32 = 8.0;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static DETOUR_TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
static WORKER_SPAWNED: AtomicBool = AtomicBool::new(false);
static CAPTURE_ENABLED: AtomicBool = AtomicBool::new(false);
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);
static DIAG_LOG: AtomicBool = AtomicBool::new(false);
static FIRST_FRAME_LOGGED: AtomicBool = AtomicBool::new(false);
static GAIN_BITS: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HapticsPolicy {
    Inactive,
    AutoStandby,
    Forced,
}

fn parse_policy(raw: Option<&str>) -> HapticsPolicy {
    let trimmed = match raw {
        Some(text) => text.trim(),
        None => return HapticsPolicy::AutoStandby,
    };
    if trimmed.is_empty() {
        return HapticsPolicy::AutoStandby;
    }
    if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
    {
        return HapticsPolicy::Inactive;
    }
    if trimmed == "1"
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
    {
        return HapticsPolicy::Forced;
    }
    HapticsPolicy::AutoStandby
}

fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

fn resolve_gain_linear() -> f32 {
    let db = pegasus_core::env::var("PEGASUS_HAPTICS_GAIN_DB")
        .ok()
        .and_then(|raw| raw.trim().parse::<f32>().ok())
        .filter(|val| val.is_finite())
        .unwrap_or(DEFAULT_ACTUATOR_GAIN_DB);
    db_to_linear(db)
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Snapshot of ring throughput and pre-gain peak amplitude for periodic logging.
#[derive(Clone, Copy, Debug, Default)]
struct FifoTelemetry {
    mixer_frames: u64,
    dropped_frames: u64,
    peak_abs: f32,
}

/// Power-of-two circular buffer carrying stereo float frames from the title
/// mixer thread to the WASAPI playback worker with bulk slice wrap copies.
struct ActuatorFifo {
    slots: Box<[[f32; 2]]>,
    ring_mask: usize,
    read_cursor: usize,
    queued: usize,
    telemetry: FifoTelemetry,
}

impl ActuatorFifo {
    fn with_power_of_two_capacity(capacity: usize) -> Self {
        assert!(
            capacity.is_power_of_two(),
            "ActuatorFifo capacity must be a power of two"
        );
        Self {
            slots: vec![[0.0; 2]; capacity].into_boxed_slice(),
            ring_mask: capacity - 1,
            read_cursor: 0,
            queued: 0,
            telemetry: FifoTelemetry::default(),
        }
    }

    fn enqueue_planar(&mut self, left: &[f32], right: &[f32]) {
        let cap = self.slots.len();
        let incoming = left.len().min(right.len());

        for (&l, &r) in left[..incoming].iter().zip(&right[..incoming]) {
            self.telemetry.peak_abs = self.telemetry.peak_abs.max(l.abs()).max(r.abs());
        }

        if incoming >= cap {
            let skip = incoming - cap;
            self.telemetry.dropped_frames += (self.queued + skip) as u64;
            for (slot, (&l, &r)) in self
                .slots
                .iter_mut()
                .zip(left[skip..incoming].iter().zip(&right[skip..incoming]))
            {
                *slot = [l, r];
            }
            self.read_cursor = 0;
            self.queued = cap;
            self.telemetry.mixer_frames += 1;
            return;
        }

        let overflow = (self.queued + incoming).saturating_sub(cap);
        if overflow > 0 {
            self.read_cursor = (self.read_cursor + overflow) & self.ring_mask;
            self.queued -= overflow;
            self.telemetry.dropped_frames += overflow as u64;
        }

        let mut write_idx = (self.read_cursor + self.queued) & self.ring_mask;
        for (&l, &r) in left[..incoming].iter().zip(&right[..incoming]) {
            self.slots[write_idx] = [l, r];
            write_idx = (write_idx + 1) & self.ring_mask;
        }
        self.queued += incoming;
        self.telemetry.mixer_frames += 1;
    }

    fn drain_into(&mut self, dst: &mut [[f32; 2]]) -> usize {
        let take = dst.len().min(self.queued);
        if take == 0 {
            return 0;
        }
        let cap = self.slots.len();
        let first_leg = take.min(cap - self.read_cursor);
        dst[..first_leg]
            .copy_from_slice(&self.slots[self.read_cursor..self.read_cursor + first_leg]);
        let second_leg = take - first_leg;
        if second_leg > 0 {
            dst[first_leg..take].copy_from_slice(&self.slots[..second_leg]);
        }
        self.read_cursor = (self.read_cursor + take) & self.ring_mask;
        self.queued -= take;
        take
    }

    fn enforce_latency_cap(&mut self, max_frames: usize) {
        if self.queued > max_frames {
            let discard = self.queued - max_frames;
            self.read_cursor = (self.read_cursor + discard) & self.ring_mask;
            self.queued = max_frames;
            self.telemetry.dropped_frames += discard as u64;
        }
    }

    fn flush(&mut self) {
        self.read_cursor = 0;
        self.queued = 0;
    }

    fn snapshot_telemetry(&self) -> FifoTelemetry {
        self.telemetry
    }

    fn reset_telemetry(&mut self) {
        self.telemetry = FifoTelemetry::default();
    }
}

static ACTUATOR_FIFO: Mutex<Option<ActuatorFifo>> = Mutex::new(None);

/// Maps stereo haptic frames onto actuator channels 3 and 4 (`indices 2, 3`)
/// of an interleaved multi-channel buffer in a single pass, zeroing speaker
/// channels (`0, 1`), any extra channels (`>= 4`), and trailing tail frames.
fn route_to_actuators(stereo: &[[f32; 2]], linear_gain: f32, ch_count: usize, out: &mut [f32]) {
    if ch_count < 4 {
        for sample in out.iter_mut() {
            *sample = 0.0;
        }
        return;
    }
    let mut written = 0usize;
    for (frame, dst_frame) in stereo.iter().zip(out.chunks_exact_mut(ch_count)) {
        dst_frame[0] = 0.0;
        dst_frame[1] = 0.0;
        dst_frame[2] = (frame[0] * linear_gain).clamp(-1.0, 1.0);
        dst_frame[3] = (frame[1] * linear_gain).clamp(-1.0, 1.0);
        for extra in &mut dst_frame[4..] {
            *extra = 0.0;
        }
        written += ch_count;
    }
    for tail in &mut out[written..] {
        *tail = 0.0;
    }
}

/// Encodes an x86-64 absolute indirect jump (`jmp qword ptr [rip + 0]; dq target`).
#[cfg_attr(not(windows), allow(dead_code))]
fn encode_indirect_jmp(target: usize) -> [u8; 14] {
    let mut code = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    code[6..14].copy_from_slice(&(target as u64).to_le_bytes());
    code
}

/// Builds the 17-byte entry patch (14-byte indirect jump + 3 NOP bytes).
#[cfg_attr(not(windows), allow(dead_code))]
fn build_detour_patch(target: usize) -> [u8; MIXER_OUTPUT_PROLOGUE.len()] {
    let mut patch = [0x90u8; MIXER_OUTPUT_PROLOGUE.len()];
    patch[..14].copy_from_slice(&encode_indirect_jmp(target));
    patch
}

/// Resolves the live address of the title's `PadHaptics` submix group.
///
/// # Safety
/// `image_base` must point to the mapped title image while the mixer is alive.
unsafe fn locate_pad_haptics_group(image_base: usize) -> Option<usize> {
    // SAFETY: reads title global pointers and group array metadata in mapped memory.
    unsafe {
        let mgr_ptr = std::ptr::read_volatile((image_base + MIX_GROUP_MGR_RVA) as *const usize);
        if mgr_ptr == 0 {
            return None;
        }
        let group_idx = std::ptr::read_volatile((image_base + PAD_HAPTICS_IDX_RVA) as *const u16);
        let group_count = std::ptr::read_volatile((mgr_ptr + MGR_COUNT_OFF) as *const u32);
        let group_table = std::ptr::read_volatile((mgr_ptr + MGR_TABLE_OFF) as *const usize);
        if group_idx == 0xFFFF || u32::from(group_idx) >= group_count || group_table == 0 {
            return None;
        }
        Some(group_table + usize::from(group_idx) * MIX_GROUP_STRIDE)
    }
}

/// Captures one 256-sample frame from the title's `PadHaptics` mix group.
///
/// # Safety
/// Must be called on the title mixer thread with `group_ptr` pointing to the
/// active `PadHaptics` group at the entry of its output step.
unsafe fn capture_haptics_group(group_ptr: usize) {
    // SAFETY: reads validated mix group channel count and planar float buffer pointers.
    unsafe {
        let ch_count =
            std::ptr::read_volatile((group_ptr + GROUP_CHANNEL_COUNT_OFF) as *const u32) as usize;
        let ptr_table = (group_ptr + GROUP_CHANNEL_PTRS_OFF) as *const *const f32;

        if DIAG_LOG.load(MemOrder::Relaxed) && !FIRST_FRAME_LOGGED.swap(true, MemOrder::Relaxed) {
            let output_obj =
                std::ptr::read_volatile((group_ptr + GROUP_OUTPUT_OBJ_OFF) as *const usize);
            let send_count =
                std::ptr::read_volatile((group_ptr + GROUP_SEND_COUNT_OFF) as *const u32);
            tracing::info!(
                group = format_args!("{group_ptr:#x}"),
                channels = ch_count,
                output = format_args!("{output_obj:#x}"),
                sends = send_count,
                "haptics: captured initial PadHaptics submix frame"
            );
        }

        if ch_count == 0 {
            return;
        }
        let ch_left = *ptr_table;
        let ch_right = if ch_count >= 2 {
            *ptr_table.add(1)
        } else {
            ch_left
        };
        if ch_left.is_null() || ch_right.is_null() {
            return;
        }

        let left_slice = std::slice::from_raw_parts(ch_left, MIXER_FRAME_SAMPLES);
        let right_slice = std::slice::from_raw_parts(ch_right, MIXER_FRAME_SAMPLES);
        if let Some(fifo) = lock_unpoisoned(&ACTUATOR_FIFO).as_mut() {
            fifo.enqueue_planar(left_slice, right_slice);
        }
    }
}

/// Inline detour target executed ahead of the mixer's per-group output step.
unsafe extern "system" fn mixer_group_detour(group_ptr: usize) -> usize {
    if CAPTURE_ENABLED.load(MemOrder::Relaxed) {
        let base = IMAGE_BASE.load(MemOrder::Relaxed);
        // SAFETY: invoked on the title mixer thread with a live mix group pointer.
        unsafe {
            if locate_pad_haptics_group(base) == Some(group_ptr) {
                capture_haptics_group(group_ptr);
            }
        }
    }
    let tramp = DETOUR_TRAMPOLINE.load(MemOrder::Relaxed);
    // SAFETY: trampoline holds the displaced 17-byte prologue followed by a jump back.
    let resume: unsafe extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(tramp) };
    // SAFETY: forwards original ABI argument unchanged.
    unsafe { resume(group_ptr) }
}

/// Condition-variable gate so reconnect sleeps wake immediately on hotplug or exit.
#[cfg(windows)]
struct RetryGate {
    epoch: Mutex<u64>,
    cv: WakeCondvar,
}

#[cfg(windows)]
impl RetryGate {
    const fn new() -> Self {
        Self {
            epoch: Mutex::new(0),
            cv: WakeCondvar::new(),
        }
    }

    fn current_epoch(&self) -> u64 {
        *lock_unpoisoned(&self.epoch)
    }

    fn signal(&self) {
        let mut guard = lock_unpoisoned(&self.epoch);
        *guard = guard.wrapping_add(1);
        self.cv.notify_all();
    }

    fn wait_until_changed(&self, observed: u64, timeout: std::time::Duration) {
        let guard = lock_unpoisoned(&self.epoch);
        let _ = self.cv.wait_timeout_while(guard, timeout, |cur| {
            *cur == observed && !SHUTDOWN_REQUESTED.load(MemOrder::Acquire)
        });
    }
}

#[cfg(windows)]
static RETRY_GATE: RetryGate = RetryGate::new();

#[cfg(windows)]
fn spawn_worker_once() {
    if SHUTDOWN_REQUESTED.load(MemOrder::Acquire) || WORKER_SPAWNED.swap(true, MemOrder::AcqRel) {
        return;
    }
    *lock_unpoisoned(&ACTUATOR_FIFO) = Some(ActuatorFifo::with_power_of_two_capacity(
        FIFO_CAPACITY_FRAMES,
    ));
    CAPTURE_ENABLED.store(true, MemOrder::Release);

    if let Err(err) = std::thread::Builder::new()
        .name(String::from("pegasus-haptics-wasapi"))
        .spawn(wasapi_sink::worker_main)
    {
        CAPTURE_ENABLED.store(false, MemOrder::Release);
        WORKER_SPAWNED.store(false, MemOrder::Release);
        tracing::warn!(error = %err, "haptics: failed to launch WASAPI actuator worker thread");
        return;
    }

    let gain_db = 20.0 * f32::from_bits(GAIN_BITS.load(MemOrder::Relaxed)).log10();
    tracing::info!(
        gain_db = format_args!("{gain_db:.1}"),
        telemetry = DIAG_LOG.load(MemOrder::Relaxed),
        "haptics: streaming PadHaptics submix to DualSense USB actuators"
    );
}

/// Wakes or starts the WASAPI actuator worker when a PlayStation controller
/// connects after startup (or is hotplugged over USB).
#[cfg(windows)]
pub(super) fn notify_controller_attached() {
    if HOOK_INSTALLED.load(MemOrder::Acquire) && !SHUTDOWN_REQUESTED.load(MemOrder::Acquire) {
        spawn_worker_once();
        RETRY_GATE.signal();
    }
}

/// Disables mixer capture, flushes queued haptic audio, and stops the WASAPI worker.
/// Idempotent and safe to invoke before initialization or multiple times on exit.
#[cfg(windows)]
pub(crate) fn stop() {
    SHUTDOWN_REQUESTED.store(true, MemOrder::Release);
    CAPTURE_ENABLED.store(false, MemOrder::Release);
    if let Some(fifo) = lock_unpoisoned(&ACTUATOR_FIFO).as_mut() {
        fifo.flush();
    }
    RETRY_GATE.signal();
}

#[cfg(all(test, windows))]
pub(super) fn worker_is_active_for_test() -> bool {
    WORKER_SPAWNED.load(MemOrder::Acquire)
}

#[cfg(all(test, windows))]
pub(super) fn reset_test_state() {
    SHUTDOWN_REQUESTED.store(false, MemOrder::Release);
    CAPTURE_ENABLED.store(false, MemOrder::Release);
}

/// Overwrites `target_addr` with `bytes` by temporarily elevating page protection
/// to RWX, restoring the original protection, and flushing the instruction cache.
#[cfg(windows)]
unsafe fn write_code_patch(target_addr: usize, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE as RWX, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut prev_prot = 0u32;
    // SAFETY: caller guarantees `target_addr..target_addr + bytes.len()` lies inside mapped code.
    unsafe {
        if VirtualProtect(target_addr as *const _, bytes.len(), RWX, &mut prev_prot) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), target_addr as *mut u8, bytes.len());
        let _ = VirtualProtect(
            target_addr as *const _,
            bytes.len(),
            prev_prot,
            &mut prev_prot,
        );
        let _ = FlushInstructionCache(GetCurrentProcess(), target_addr as *const _, bytes.len());
    }
    true
}

/// Installs the mixer detour on the mapped title image before execution begins.
///
/// # Safety
/// `base..base + image_len` must remain mapped for the process lifetime and no
/// title threads may be executing mixer code yet.
#[cfg(windows)]
unsafe fn install_detour(base: usize, image_len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE as RWX, VirtualAlloc,
        VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let policy = parse_policy(pegasus_core::env::var("PEGASUS_DS_HAPTICS").ok().as_deref());
    match policy {
        HapticsPolicy::Inactive => {
            tracing::debug!("haptics: disabled via PEGASUS_DS_HAPTICS");
            return;
        }
        HapticsPolicy::AutoStandby
            if super::playstation::mode() == super::playstation::Mode::Off =>
        {
            tracing::debug!("haptics: standby skipped with PEGASUS_DUALSENSE disabled");
            return;
        }
        HapticsPolicy::AutoStandby | HapticsPolicy::Forced => {}
    }

    DIAG_LOG.store(
        super::playstation::env_flag("PEGASUS_HAPTICS_LOG"),
        MemOrder::Relaxed,
    );

    if MIXER_OUTPUT_RVA + MIXER_OUTPUT_PROLOGUE.len() > image_len {
        return;
    }

    let entry_addr = base + MIXER_OUTPUT_RVA;
    // SAFETY: bounds checked above against the mapped image size.
    let live_bytes =
        unsafe { std::slice::from_raw_parts(entry_addr as *const u8, MIXER_OUTPUT_PROLOGUE.len()) };
    if live_bytes != MIXER_OUTPUT_PROLOGUE {
        tracing::warn!(
            "haptics: skipped mixer hook due to unexpected prologue bytes at RVA {MIXER_OUTPUT_RVA:#x}"
        );
        return;
    }

    // SAFETY: allocates a dedicated RWX page for the displaced prologue + return jump.
    let tramp_ptr =
        unsafe { VirtualAlloc(std::ptr::null(), 64, MEM_COMMIT | MEM_RESERVE, RWX) }.cast::<u8>();
    if tramp_ptr.is_null() {
        return;
    }

    let return_jmp = encode_indirect_jmp(entry_addr + MIXER_OUTPUT_PROLOGUE.len());
    // SAFETY: writes 31 bytes into our freshly allocated 64-byte trampoline page.
    unsafe {
        std::ptr::copy_nonoverlapping(
            MIXER_OUTPUT_PROLOGUE.as_ptr(),
            tramp_ptr,
            MIXER_OUTPUT_PROLOGUE.len(),
        );
        std::ptr::copy_nonoverlapping(
            return_jmp.as_ptr(),
            tramp_ptr.add(MIXER_OUTPUT_PROLOGUE.len()),
            return_jmp.len(),
        );
        let _ = FlushInstructionCache(
            GetCurrentProcess(),
            tramp_ptr.cast(),
            MIXER_OUTPUT_PROLOGUE.len() + return_jmp.len(),
        );
    }

    GAIN_BITS.store(resolve_gain_linear().to_bits(), MemOrder::Relaxed);
    DETOUR_TRAMPOLINE.store(tramp_ptr as usize, MemOrder::Relaxed);
    IMAGE_BASE.store(base, MemOrder::Relaxed);

    let patch = build_detour_patch(
        mixer_group_detour as unsafe extern "system" fn(usize) -> usize as usize,
    );
    // SAFETY: validated entry address inside mapped title image before execution begins.
    if !unsafe { write_code_patch(entry_addr, &patch) } {
        // SAFETY: frees our trampoline allocation since the detour could not be applied.
        unsafe {
            let _ = VirtualFree(tramp_ptr.cast(), 0, MEM_RELEASE);
        }
        tracing::warn!("haptics: VirtualProtect failed while patching mixer output step");
        return;
    }

    HOOK_INSTALLED.store(true, MemOrder::Release);
    if policy == HapticsPolicy::Forced || super::playstation::present() {
        spawn_worker_once();
    } else {
        tracing::info!(
            "haptics: mixer detour armed in standby until a PlayStation controller connects"
        );
    }
}

/// One-time entrypoint called during HLE startup to arm the PadHaptics bridge.
#[cfg(windows)]
#[inline]
pub(crate) fn arm_bridge() {
    static INIT_ONCE: AtomicBool = AtomicBool::new(false);
    if INIT_ONCE.swap(true, MemOrder::AcqRel) {
        return;
    }
    let Some(img_base) = crate::runtime::main_image() else {
        return;
    };
    // SAFETY: runs during module initialization before the title executes.
    unsafe { install_detour(img_base, crate::runtime::image_size(img_base)) };
}

/// Shared-mode WASAPI render sink targeting the DualSense 4-channel USB endpoint.
#[cfg(windows)]
mod wasapi_sink {
    use std::sync::atomic::Ordering as MemOrder;
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::PROPERTYKEY as WinPropKey;
    use windows::Win32::Media::Audio as wasapi;
    use windows::Win32::System::Com as com;
    use windows::Win32::System::Com::StructuredStorage::PropVariantClear as clear_prop_variant;
    use windows::Win32::System::Variant::VT_LPWSTR as VARIANT_WIDE_STR;
    use windows::core::GUID as ComGuid;

    use super::{
        ACTUATOR_FIFO, AUDIO_SAMPLE_RATE_HZ, DIAG_LOG, GAIN_BITS, MAX_QUEUED_FRAMES, RETRY_GATE,
        SHUTDOWN_REQUESTED, lock_unpoisoned, route_to_actuators,
    };

    /// `PKEY_Device_FriendlyName` property identifier.
    const PKEY_FRIENDLY_NAME: WinPropKey = WinPropKey {
        fmtid: ComGuid::from_u128(0xa45c_254e_df1c_4efd_8020_67d1_46a8_50e0),
        pid: 0x0E,
    };
    /// Shared-mode ring request (40 ms in 100 ns units) and fill target (25 ms).
    const WASAPI_BUFFER_HNS: i64 = 400_000;
    const FILL_TARGET_FRAMES: u32 = (AUDIO_SAMPLE_RATE_HZ / 1000) * 25;
    const WAVE_TAG_IEEE_FLOAT: u16 = 0x0003;
    const WAVE_TAG_EXTENSIBLE: u16 = 0xFFFE;
    /// IEEE float subformat GUID inside `WAVEFORMATEXTENSIBLE`.
    const SUBTYPE_IEEE_FLOAT: ComGuid =
        ComGuid::from_u128(0x0000_0003_0000_0010_8000_00aa_0038_9b71);
    const POLL_SLEEP_INTERVAL: Duration = Duration::from_millis(3);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum SampleFormat {
        Float32,
        Pcm16,
    }

    pub(super) fn classify_sample_format(
        format_tag: u16,
        bits_per_sample: u16,
        extra_bytes: u16,
        extensible_subformat: Option<ComGuid>,
    ) -> Option<SampleFormat> {
        let is_float = format_tag == WAVE_TAG_IEEE_FLOAT
            || (format_tag == WAVE_TAG_EXTENSIBLE
                && extra_bytes >= 22
                && extensible_subformat == Some(SUBTYPE_IEEE_FLOAT));
        match (is_float, bits_per_sample) {
            (true, 32) => Some(SampleFormat::Float32),
            (false, 16) => Some(SampleFormat::Pcm16),
            _ => None,
        }
    }

    pub(super) fn is_dualsense_endpoint_name(friendly_name: &str) -> bool {
        friendly_name.contains("DualSense") || friendly_name.contains("Wireless Controller")
    }

    /// Selects the first controller render endpoint whose probed channel count is 4,
    /// ignoring non-controller devices, stereo headset/BT endpoints, and probe failures.
    pub(super) fn pick_quad_endpoint<Dev, Err: std::fmt::Display>(
        endpoints: impl IntoIterator<Item = (Dev, String)>,
        mut probe_channels: impl FnMut(&Dev, &str) -> Result<u16, Err>,
    ) -> Option<(Dev, String)> {
        for (dev, label) in endpoints {
            if !is_dualsense_endpoint_name(&label) {
                continue;
            }
            match probe_channels(&dev, &label) {
                Ok(4) => return Some((dev, label)),
                Ok(ch) => {
                    tracing::debug!(
                        endpoint = label,
                        channels = ch,
                        "haptics: skipping non-4-channel controller render endpoint"
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        endpoint = label,
                        error = %err,
                        "haptics: skipping unavailable controller render endpoint"
                    );
                }
            }
        }
        None
    }

    pub(super) fn worker_main() {
        // SAFETY: initializes multithreaded COM apartment on our dedicated worker thread.
        if let Err(err) = unsafe { com::CoInitializeEx(None, com::COINIT_MULTITHREADED) }.ok() {
            tracing::warn!(error = %err, "haptics: COM initialization failed; actuators idle");
            return;
        }

        let mut logged_missing = false;
        while !SHUTDOWN_REQUESTED.load(MemOrder::Acquire) {
            let epoch_before = RETRY_GATE.current_epoch();
            // SAFETY: COM calls use valid local arguments and free allocated memory.
            match unsafe { discover_controller_endpoint() } {
                Ok(Some((device, label))) => {
                    logged_missing = false;
                    // SAFETY: streams to the verified active IMMDevice endpoint.
                    if let Err(err) = unsafe { stream_to_endpoint(&device, &label) }
                        && !SHUTDOWN_REQUESTED.load(MemOrder::Acquire)
                    {
                        tracing::warn!(
                            error = %err,
                            "haptics: WASAPI playback interrupted; retrying endpoint discovery"
                        );
                    }
                }
                Ok(None) if !logged_missing => {
                    tracing::warn!(
                        "haptics: no active 4-channel DualSense USB audio endpoint detected; polling for reconnect"
                    );
                    logged_missing = true;
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(error = %err, "haptics: failed to enumerate render endpoints");
                }
            }

            if let Some(fifo) = lock_unpoisoned(&ACTUATOR_FIFO).as_mut() {
                fifo.flush();
            }
            if SHUTDOWN_REQUESTED.load(MemOrder::Acquire) {
                break;
            }
            RETRY_GATE.wait_until_changed(epoch_before, Duration::from_secs(3));
        }
    }

    unsafe fn discover_controller_endpoint()
    -> windows::core::Result<Option<(wasapi::IMMDevice, String)>> {
        // SAFETY: all COM pointers and PROPVARIANT/WAVEFORMATEX allocations are freed before exit.
        unsafe {
            let enumerator: wasapi::IMMDeviceEnumerator =
                com::CoCreateInstance(&wasapi::MMDeviceEnumerator, None, com::CLSCTX_ALL)?;
            let collection =
                enumerator.EnumAudioEndpoints(wasapi::eRender, wasapi::DEVICE_STATE_ACTIVE)?;
            let total = collection.GetCount()?;
            let mut candidates = Vec::with_capacity(total as usize);

            for idx in 0..total {
                let Ok(dev) = collection.Item(idx) else {
                    continue;
                };
                let Ok(props) = dev.OpenPropertyStore(com::STGM_READ) else {
                    continue;
                };
                let Ok(mut prop_val) = props.GetValue(&PKEY_FRIENDLY_NAME) else {
                    continue;
                };
                let variant = &prop_val.Anonymous.Anonymous;
                let friendly =
                    if variant.vt == VARIANT_WIDE_STR && !variant.Anonymous.pwszVal.is_null() {
                        variant.Anonymous.pwszVal.to_string().unwrap_or_default()
                    } else {
                        String::new()
                    };
                let _ = clear_prop_variant(&mut prop_val);
                candidates.push((dev, friendly));
            }

            Ok(pick_quad_endpoint(candidates, |dev, _| {
                let audio_client: wasapi::IAudioClient = dev.Activate(com::CLSCTX_ALL, None)?;
                let fmt_ptr = audio_client.GetMixFormat()?;
                if fmt_ptr.is_null() {
                    return Ok(0);
                }
                let ch = (*fmt_ptr).nChannels;
                com::CoTaskMemFree(Some(fmt_ptr as *const _));
                Ok::<u16, windows::core::Error>(ch)
            }))
        }
    }

    unsafe fn stream_to_endpoint(
        device: &wasapi::IMMDevice,
        label: &str,
    ) -> windows::core::Result<()> {
        // SAFETY: mix format memory is always freed; render slices stay strictly inside
        // GetBuffer..ReleaseBuffer intervals.
        unsafe {
            let audio_client: wasapi::IAudioClient = device.Activate(com::CLSCTX_ALL, None)?;
            let fmt_ptr = audio_client.GetMixFormat()?;
            if fmt_ptr.is_null() {
                tracing::warn!(
                    endpoint = label,
                    "haptics: null WASAPI mix format; retrying"
                );
                return Ok(());
            }

            let header = *fmt_ptr;
            let extensible_sub = if header.wFormatTag == WAVE_TAG_EXTENSIBLE && header.cbSize >= 22
            {
                // WAVEFORMATEXTENSIBLE places SubFormat GUID at byte offset 24.
                let guid_ptr = (fmt_ptr as *const u8).wrapping_add(24).cast::<ComGuid>();
                Some(guid_ptr.read_unaligned())
            } else {
                None
            };
            let channels = usize::from(header.nChannels);
            let sample_rate = header.nSamplesPerSec;
            let bits = header.wBitsPerSample;
            let encoding =
                classify_sample_format(header.wFormatTag, bits, header.cbSize, extensible_sub);

            let init_res = audio_client.Initialize(
                wasapi::AUDCLNT_SHAREMODE_SHARED,
                0,
                WASAPI_BUFFER_HNS,
                0,
                fmt_ptr,
                None,
            );
            com::CoTaskMemFree(Some(fmt_ptr as *const _));
            init_res?;

            let Some(sample_fmt) = encoding else {
                let format_tag = { header.wFormatTag };
                tracing::warn!(
                    endpoint = label,
                    tag = format_tag,
                    bits,
                    "haptics: unsupported WASAPI sample encoding (requires float32 or pcm16)"
                );
                return Ok(());
            };
            if sample_rate != AUDIO_SAMPLE_RATE_HZ {
                tracing::warn!(
                    endpoint = label,
                    sample_rate,
                    "haptics: endpoint sample rate differs from 48 kHz; actuator pitch may shift"
                );
            }

            let buffer_frames = audio_client.GetBufferSize()?;
            let render_client: wasapi::IAudioRenderClient = audio_client.GetService()?;
            audio_client.Start()?;
            tracing::info!(
                endpoint = label,
                channels,
                sample_rate,
                bits,
                buffer_frames,
                "haptics: active on DualSense actuator channels 3 and 4"
            );

            let fill_target = FILL_TARGET_FRAMES.min(buffer_frames);
            let mut stereo_scratch = vec![[0.0_f32; 2]; buffer_frames as usize];
            let mut quad_scratch = vec![0.0_f32; buffer_frames as usize * channels];
            let mut last_report = Instant::now();
            let mut rendered_frames = 0u64;
            let mut dry_polls = 0u64;

            while !SHUTDOWN_REQUESTED.load(MemOrder::Acquire) {
                std::thread::sleep(POLL_SLEEP_INTERVAL);
                if SHUTDOWN_REQUESTED.load(MemOrder::Acquire) {
                    break;
                }

                let queued_padding = audio_client.GetCurrentPadding()?;
                if queued_padding >= fill_target {
                    continue;
                }
                let budget = (fill_target - queued_padding) as usize;
                let should_log = DIAG_LOG.load(MemOrder::Relaxed)
                    && last_report.elapsed() >= Duration::from_secs(5);

                let (drained, metrics) = {
                    let mut guard = lock_unpoisoned(&ACTUATOR_FIFO);
                    let Some(fifo) = guard.as_mut() else {
                        let _ = audio_client.Stop();
                        return Ok(());
                    };
                    fifo.enforce_latency_cap(MAX_QUEUED_FRAMES);
                    let got = fifo.drain_into(&mut stereo_scratch[..budget]);
                    let snap = fifo.snapshot_telemetry();
                    if should_log {
                        fifo.reset_telemetry();
                    }
                    (got, snap)
                };

                if drained > 0 {
                    let raw_buf = render_client.GetBuffer(drained as u32)?;
                    let linear_gain = f32::from_bits(GAIN_BITS.load(MemOrder::Relaxed));
                    let interleaved = &mut quad_scratch[..drained * channels];
                    route_to_actuators(
                        &stereo_scratch[..drained],
                        linear_gain,
                        channels,
                        interleaved,
                    );

                    match sample_fmt {
                        SampleFormat::Float32 => {
                            std::ptr::copy_nonoverlapping(
                                interleaved.as_ptr(),
                                raw_buf.cast::<f32>(),
                                interleaved.len(),
                            );
                        }
                        SampleFormat::Pcm16 => {
                            let pcm_out = std::slice::from_raw_parts_mut(
                                raw_buf.cast::<i16>(),
                                interleaved.len(),
                            );
                            for (dst, &sample) in pcm_out.iter_mut().zip(interleaved.iter()) {
                                *dst = (sample * 32767.0) as i16;
                            }
                        }
                    }
                    render_client.ReleaseBuffer(drained as u32, 0)?;
                    rendered_frames += drained as u64;
                } else if queued_padding == 0 {
                    // Let WASAPI run silent when no PadHaptics frame arrived to avoid adding lag.
                    dry_polls += 1;
                }

                if should_log {
                    let elapsed = last_report.elapsed().as_secs_f32().max(1e-3);
                    tracing::info!(
                        mixer_fps = metrics.mixer_frames as f32 / elapsed,
                        dropped = metrics.dropped_frames,
                        peak_dbfs = 20.0 * metrics.peak_abs.max(1e-9).log10(),
                        rendered_fps = rendered_frames as f32 / elapsed,
                        dry_polls,
                        "haptics: actuator telemetry"
                    );
                    last_report = Instant::now();
                    rendered_frames = 0;
                    dry_polls = 0;
                }
            }

            let _ = audio_client.Stop();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_preserves_order_handles_wrap_and_caps_backlog() {
        let mut fifo = ActuatorFifo::with_power_of_two_capacity(4);
        fifo.enqueue_planar(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
        fifo.enqueue_planar(&[4.0, 5.0], &[-4.0, -5.0]);
        let snap = fifo.snapshot_telemetry();
        assert_eq!(snap.dropped_frames, 1);
        assert_eq!(snap.mixer_frames, 2);
        assert_eq!(snap.peak_abs, 5.0);

        let mut drained = [[0.0_f32; 2]; 8];
        assert_eq!(fifo.drain_into(&mut drained), 4);
        assert_eq!(drained[0], [2.0, -2.0]);
        assert_eq!(drained[1], [3.0, -3.0]);
        assert_eq!(drained[2], [4.0, -4.0]);
        assert_eq!(drained[3], [5.0, -5.0]);
        assert_eq!(fifo.drain_into(&mut drained), 0);

        // Enqueue a batch larger than capacity: keeps newest 4 frames and counts drops.
        fifo.enqueue_planar(
            &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            &[-10.0, -20.0, -30.0, -40.0, -50.0, -60.0],
        );
        assert_eq!(fifo.drain_into(&mut drained), 4);
        assert_eq!(
            &drained[..4],
            &[[30.0, -30.0], [40.0, -40.0], [50.0, -50.0], [60.0, -60.0]]
        );

        fifo.enqueue_planar(&[1.0, 2.0, 3.0], &[0.0; 3]);
        fifo.enforce_latency_cap(1);
        assert_eq!(fifo.drain_into(&mut drained), 1);
        assert_eq!(drained[0], [3.0, 0.0]);
    }

    #[test]
    fn router_populates_actuator_channels_and_mutes_speakers() {
        let mut quad = [9.0_f32; 8];
        route_to_actuators(&[[0.1, -0.2], [0.5, 0.9]], 2.0, 4, &mut quad);
        assert_eq!(quad, [0.0, 0.0, 0.2, -0.4, 0.0, 0.0, 1.0, 1.0]);

        // Stereo endpoints (< 4 channels) stay completely silent.
        let mut stereo = [5.0_f32; 4];
        route_to_actuators(&[[0.25, -0.25], [0.5, -0.5]], 1.0, 2, &mut stereo);
        assert_eq!(stereo, [0.0; 4]);
    }

    #[test]
    fn detour_patch_encodes_indirect_jump_and_nop_padding() {
        let target: usize = 0x1122_3344_5566_7788;
        let patch = build_detour_patch(target);
        assert_eq!(&patch[0..6], &[0xFF, 0x25, 0, 0, 0, 0]);
        assert_eq!(&patch[6..14], &(target as u64).to_le_bytes());
        assert_eq!(&patch[14..17], &[0x90, 0x90, 0x90]);
    }

    #[test]
    fn policy_parser_handles_whitespace_and_aliases() {
        assert_eq!(parse_policy(None), HapticsPolicy::AutoStandby);
        assert_eq!(parse_policy(Some("")), HapticsPolicy::AutoStandby);
        assert_eq!(parse_policy(Some("   ")), HapticsPolicy::AutoStandby);
        assert_eq!(parse_policy(Some("0")), HapticsPolicy::Inactive);
        assert_eq!(parse_policy(Some("0 ")), HapticsPolicy::Inactive);
        assert_eq!(parse_policy(Some(" off ")), HapticsPolicy::Inactive);
        assert_eq!(parse_policy(Some("FALSE")), HapticsPolicy::Inactive);
        assert_eq!(parse_policy(Some("no")), HapticsPolicy::Inactive);
        assert_eq!(parse_policy(Some("1")), HapticsPolicy::Forced);
        assert_eq!(parse_policy(Some("1 ")), HapticsPolicy::Forced);
        assert_eq!(parse_policy(Some(" true ")), HapticsPolicy::Forced);
        assert_eq!(parse_policy(Some("YES")), HapticsPolicy::Forced);
    }

    #[cfg(windows)]
    #[test]
    fn wasapi_format_classification_and_endpoint_selection() {
        use windows::core::GUID as ComGuid;

        let float_guid = ComGuid::from_u128(0x0000_0003_0000_0010_8000_00aa_0038_9b71);
        let pcm_guid = ComGuid::from_u128(0x0000_0001_0000_0010_8000_00aa_0038_9b71);

        assert_eq!(
            wasapi_sink::classify_sample_format(0x0003, 32, 0, None),
            Some(wasapi_sink::SampleFormat::Float32)
        );
        assert_eq!(
            wasapi_sink::classify_sample_format(0xFFFE, 32, 22, Some(float_guid)),
            Some(wasapi_sink::SampleFormat::Float32)
        );
        assert_eq!(
            wasapi_sink::classify_sample_format(0x0001, 16, 0, None),
            Some(wasapi_sink::SampleFormat::Pcm16)
        );
        assert_eq!(
            wasapi_sink::classify_sample_format(0xFFFE, 16, 22, Some(pcm_guid)),
            Some(wasapi_sink::SampleFormat::Pcm16)
        );
        assert_eq!(
            wasapi_sink::classify_sample_format(0x0001, 24, 0, None),
            None
        );

        let ds_usb = String::from("Speakers (DualSense Wireless Controller)");
        assert!(wasapi_sink::is_dualsense_endpoint_name(&ds_usb));
        assert!(wasapi_sink::is_dualsense_endpoint_name(
            "Speakers (Wireless Controller)"
        ));
        assert!(!wasapi_sink::is_dualsense_endpoint_name(
            "Speakers (Realtek(R) Audio)"
        ));

        let endpoints = vec![
            (100u32, String::from("Speakers (Realtek(R) Audio)")),
            (101u32, String::from("Speakers (Wireless Controller)")),
            (102u32, String::from("Headset (Wireless Controller)")),
            (103u32, ds_usb.clone()),
        ];
        let selected = wasapi_sink::pick_quad_endpoint(endpoints, |&id, _| match id {
            101 => Err("device invalidated"),
            102 => Ok(2),
            103 => Ok(4),
            other => panic!("unexpected probe on non-controller endpoint {other}"),
        });
        assert_eq!(selected, Some((103u32, ds_usb)));

        let absent = wasapi_sink::pick_quad_endpoint(
            vec![
                (201u32, String::from("Speakers (Wireless Controller)")),
                (
                    202u32,
                    String::from("Headset (DualSense Wireless Controller)"),
                ),
            ],
            |&id, _| if id == 201 { Err("offline") } else { Ok(2) },
        );
        assert_eq!(absent, None);
    }

    #[cfg(windows)]
    #[test]
    fn retry_gate_wakes_promptly_on_signal() {
        use std::time::{Duration, Instant};

        // A wake 20 ms in (the pre-rewrite timing) and 25 ms in.
        for wake_after_ms in [20, 25] {
            let before = RETRY_GATE.current_epoch();
            let handle = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(wake_after_ms));
                RETRY_GATE.signal();
            });
            let t0 = Instant::now();
            RETRY_GATE.wait_until_changed(before, Duration::from_secs(3));
            assert!(
                t0.elapsed() < Duration::from_millis(500),
                "woken at {wake_after_ms} ms"
            );
            handle.join().unwrap();
        }
    }
}
