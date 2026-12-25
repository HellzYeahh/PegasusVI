//! Lock-free 8 kHz mouse input delta tap, timestamped lookback ring, and
//! simulation-tick snapshot store for PegasusVI WarpForge (Reflex 2 Frame Warp).
//!
//! Designed for zero-lock, zero-allocation ingestion on the dedicated
//! `HWND_MESSAGE` raw-mouse thread (up to 8,000 Hz) and wait-free sampling
//! right before GPU present / Multi-FG scanout.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicU64, Ordering};
#[cfg(not(windows))]
use std::time::Instant;

/// Ring buffer capacity (power of two). Holds 32 ms of events at 8,000 Hz
/// (well above the 10.0 ms maximum `Warp Input Delay` lookback).
pub const RING_CAPACITY: usize = 256;
const RING_MASK: usize = RING_CAPACITY - 1;

/// Per-frame pose history ring capacity (power of two). Stores the exact mouse
/// accumulator and camera orientation stamped at each rendered frame so in-flight
/// frames and Multi-FG slots never suffer sawtooth snap-back when Frame `N+1`
/// updates simulation input while Frame `N` is still scanning out.
pub const FRAME_POSE_RING: usize = 32;
const FRAME_POSE_MASK: usize = FRAME_POSE_RING - 1;

/// Default camera radians per raw mouse count (calibrated to `mousehook::BASE_RAD_PER_COUNT`).
pub const DEFAULT_RAD_PER_COUNT: f32 = 0.0015;

/// Minimum/maximum absolute radians-per-count allowed by online `WorldToViewMatrix` auto-calibration.
const AUTO_CAL_MIN_RAD_PER_COUNT: f64 = 0.00005;
const AUTO_CAL_MAX_RAD_PER_COUNT: f64 = 0.025;
/// Steady-motion camera delta window (`0.05° .. 12°`) accepted for online calibration updates.
const AUTO_CAL_MIN_CAM_RAD: f64 = 0.05 * std::f64::consts::PI / 180.0;
const AUTO_CAL_MAX_CAM_RAD: f64 = 12.0 * std::f64::consts::PI / 180.0;
/// Minimum mouse counts per frame on an axis before updating that axis's auto-calibration EMA.
const AUTO_CAL_MIN_MOUSE_COUNTS: f64 = 4.0;
/// Gentle exponential micro-jitter deadzone corner (`0.03°`), suppressing 1-count buzz while
/// leaving normal pans (`>= 0.1°`) completely untouched (`>99.99%` pass-through).
pub const MICRO_JITTER_DEADZONE_RAD: f64 = 0.03 * std::f64::consts::PI / 180.0;

/// Safety clamp on total yaw rotation reprojection (`±18°`).
pub const MAX_WARP_YAW_DEG: f32 = 18.0;
pub const MAX_WARP_YAW_RAD: f32 = MAX_WARP_YAW_DEG * std::f32::consts::PI / 180.0;

/// Safety clamp on total pitch rotation reprojection (`±12°`).
pub const MAX_WARP_PITCH_DEG: f32 = 12.0;
pub const MAX_WARP_PITCH_RAD: f32 = MAX_WARP_PITCH_DEG * std::f32::consts::PI / 180.0;

/// Maximum predictive lead horizon at `draw_ahead = 1.0` (8 ms scanout lead).
pub const MAX_DRAW_AHEAD_SEC: f64 = 0.008;

/// Maximum angular contribution from predictive `Draw Ahead` velocity alone (`±6°`).
pub const MAX_PREDICT_LEAD_RAD: f64 = 6.0 * std::f64::consts::PI / 180.0;

/// Trailing window used to estimate angular velocity for `Draw Ahead` (8 ms).
const VELOCITY_WINDOW_NS: u64 = 8_000_000;
/// Minimum time span required for a stable velocity division (0.25 ms).
const MIN_VELOCITY_DT_NS: u64 = 250_000;
/// Mouse idle threshold after which predictive velocity decays toward zero (4 ms).
const VELOCITY_IDLE_DECAY_START_NS: u64 = 4_000_000;
/// Maximum idle age before predictive velocity is zeroed completely (16 ms).
const VELOCITY_IDLE_CUTOFF_NS: u64 = 16_000_000;

/// Reason Frame Warp is temporarily bypassed (`delta = 0`, zero GPU work).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum BypassReason {
    #[default]
    None = 0,
    Menu = 1,
    Map = 2,
    Wheel = 3,
    Cursor = 4,
    Unfocused = 5,
    Inactive = 6,
}

impl BypassReason {
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Menu,
            2 => Self::Map,
            3 => Self::Wheel,
            4 => Self::Cursor,
            5 => Self::Unfocused,
            6 => Self::Inactive,
            _ => Self::None,
        }
    }

    pub const fn hud_tag(self) -> &'static str {
        match self {
            Self::None => "ACTIVE",
            Self::Menu => "MENU",
            Self::Map => "MAP",
            Self::Wheel => "WHEEL",
            Self::Cursor => "CURSOR",
            Self::Unfocused => "UNFOCUSED",
            Self::Inactive => "IDLE",
        }
    }
}

/// Result of sampling the 8 kHz mouse ring at warp-dispatch time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarpInputSample {
    /// Target yaw rotation in radians (`> 0` = turned right, clamped to `±18°`).
    pub yaw_rad: f32,
    /// Target pitch rotation in radians (`> 0` = looked up, clamped to `±12°`).
    pub pitch_rad: f32,
    /// Measured unpredicted delta counts since the latest simulation snapshot.
    pub raw_delta_counts: (f64, f64),
    /// Predicted delta counts including `Draw Ahead` lead.
    pub predicted_delta_counts: (f64, f64),
    /// Monotonic timestamp (ns) of the newest mouse event incorporated into this warp.
    pub warped_event_ns: u64,
    /// Milliseconds elapsed between `warped_event_ns` and `now_ns` when fresh input moved.
    pub input_age_ms: Option<f32>,
    /// Milliseconds elapsed since the last game simulation input sample.
    pub sim_age_ms: f32,
    /// Active auto-bypass reason (`BypassReason::None` when gameplay camera is live).
    pub bypass: BypassReason,
}

impl Default for WarpInputSample {
    fn default() -> Self {
        Self {
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            raw_delta_counts: (0.0, 0.0),
            predicted_delta_counts: (0.0, 0.0),
            warped_event_ns: 0,
            input_age_ms: None,
            sim_age_ms: 0.0,
            bypass: BypassReason::Inactive,
        }
    }
}

#[repr(align(64))]
struct RingSlot {
    /// Seqlock stamp: `0` = empty, odd = write in progress, even (`>= 2`) = committed.
    seq: AtomicU64,
    qpc_ns: AtomicU64,
    accum_x: AtomicI64,
    accum_y: AtomicI64,
}

impl RingSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            qpc_ns: AtomicU64::new(0),
            accum_x: AtomicI64::new(0),
            accum_y: AtomicI64::new(0),
        }
    }
}

/// Seqlock-protected 3-word snapshot written when the title consumes simulation input.
#[repr(align(64))]
struct SimSnapshotCell {
    seq: AtomicU64,
    qpc_ns: AtomicU64,
    accum_x: AtomicI64,
    accum_y: AtomicI64,
}

impl SimSnapshotCell {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            qpc_ns: AtomicU64::new(0),
            accum_x: AtomicI64::new(0),
            accum_y: AtomicI64::new(0),
        }
    }

    fn store(&self, qpc_ns: u64, accum_x: i64, accum_y: i64) {
        let s = self.seq.load(Ordering::Relaxed).wrapping_add(1) | 1;
        self.seq.store(s, Ordering::Release);
        self.qpc_ns.store(qpc_ns, Ordering::Relaxed);
        self.accum_x.store(accum_x, Ordering::Relaxed);
        self.accum_y.store(accum_y, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
    }

    fn load(&self) -> (u64, i64, i64) {
        for _ in 0..8 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return (0, 0, 0);
            }
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let ts = self.qpc_ns.load(Ordering::Relaxed);
            let ax = self.accum_x.load(Ordering::Relaxed);
            let ay = self.accum_y.load(Ordering::Relaxed);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return (ts, ax, ay);
            }
        }
        (
            self.qpc_ns.load(Ordering::Relaxed),
            self.accum_x.load(Ordering::Relaxed),
            self.accum_y.load(Ordering::Relaxed),
        )
    }
}

/// One rendered frame's anchored mouse accumulator and camera orientation snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FramePose {
    pub frame_seq: u64,
    pub sim_accum_x: i64,
    pub sim_accum_y: i64,
    pub sim_qpc_ns: u64,
    pub cam_yaw: f32,
    pub cam_pitch: f32,
}

/// Anchored per-frame mouse pose pair carried alongside a rendered frame (and its
/// Multi-FG generated slots) so each slot `k / N` computes its exact interpolated pose
/// `M_slot = prev + alpha * (curr - prev)` without global `sim_snap` sawtooth jitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FramePoseAnchor {
    pub frame_seq: u64,
    pub prev_accum: (i64, i64),
    pub curr_accum: (i64, i64),
    pub sim_qpc_ns: u64,
}

impl FramePoseAnchor {
    /// Computes the exact Multi-FG slot interpolation weight `alpha = (slot_index + 1) / total_slots`.
    /// For `6x` FG (`total_slots = 6`), slots `0..=5` yield `1/6, 2/6, 3/6, 4/6, 5/6, 6/6`.
    /// For direct single-frame present (`total_slots = 1`, `slot_index = 0`), yields `1.0`.
    #[inline]
    pub fn slot_alpha(slot_index: u32, total_slots: u32) -> f64 {
        let denom = total_slots.max(1) as f64;
        let numer = (slot_index.saturating_add(1)).min(total_slots.max(1)) as f64;
        (numer / denom).clamp(0.0, 1.0)
    }

    /// Computes the rendered camera pose `M_slot = prev + alpha * (curr - prev)` in mouse-count space.
    #[inline]
    pub fn interpolated_accum(&self, alpha: f64) -> (f64, f64) {
        let a = alpha.clamp(0.0, 1.0);
        let dx = self.curr_accum.0.wrapping_sub(self.prev_accum.0) as f64;
        let dy = self.curr_accum.1.wrapping_sub(self.prev_accum.1) as f64;
        (
            self.prev_accum.0 as f64 + a * dx,
            self.prev_accum.1 as f64 + a * dy,
        )
    }
}

#[repr(align(64))]
struct FramePoseSlot {
    /// Seqlock stamp: `0` = empty, odd = write in progress, even (`>= 2`) = committed.
    seq: AtomicU64,
    frame_seq: AtomicU64,
    sim_accum_x: AtomicI64,
    sim_accum_y: AtomicI64,
    sim_qpc_ns: AtomicU64,
    cam_yaw_bits: AtomicU32,
    cam_pitch_bits: AtomicU32,
}

impl FramePoseSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            frame_seq: AtomicU64::new(0),
            sim_accum_x: AtomicI64::new(0),
            sim_accum_y: AtomicI64::new(0),
            sim_qpc_ns: AtomicU64::new(0),
            cam_yaw_bits: AtomicU32::new(0),
            cam_pitch_bits: AtomicU32::new(0),
        }
    }
}

/// Extracts incremental camera `(delta_yaw_rad, delta_pitch_rad)` directly from two consecutive
/// row-major `world_to_view` matrices (`D = W_curr^T * W_prev`, where `W` columns are
/// `right`, `up`, `-forward`). Returns `None` if either matrix is non-orthonormal or represents
/// a hard camera cut.
///
/// Sign convention matches `latewarp/math.rs`:
/// - `delta_yaw > 0`: camera turned right.
/// - `delta_pitch > 0`: camera pitched up.
pub fn extract_camera_delta_yaw_pitch(
    prev_w2v: &[f32; 16],
    curr_w2v: &[f32; 16],
) -> Option<(f64, f64)> {
    let col = |m: &[f32; 16], c: usize| -> Option<[f64; 3]> {
        let v = [f64::from(m[c]), f64::from(m[4 + c]), f64::from(m[8 + c])];
        let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if !len_sq.is_finite() || !(0.90..=1.10).contains(&len_sq) {
            return None;
        }
        let inv = len_sq.sqrt().recip();
        Some([v[0] * inv, v[1] * inv, v[2] * inv])
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

    let p_neg_fwd = col(prev_w2v, 2)?;
    let _p_right = col(prev_w2v, 0)?;
    let _p_up = col(prev_w2v, 1)?;
    let c_right = col(curr_w2v, 0)?;
    let c_up = col(curr_w2v, 1)?;
    let c_neg_fwd = col(curr_w2v, 2)?;

    let d02 = dot(c_right, p_neg_fwd);
    let d12 = dot(c_up, p_neg_fwd);
    let d22 = dot(c_neg_fwd, p_neg_fwd);
    if !d02.is_finite() || !d12.is_finite() || !d22.is_finite() || d22 <= 0.5 {
        return None;
    }
    let delta_yaw = d02.atan2(d22);
    let delta_pitch = d12.atan2(d22);
    if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
        return None;
    }
    Some((delta_yaw, delta_pitch))
}

/// Applies a smooth C-infinity exponential micro-jitter deadzone around `MICRO_JITTER_DEADZONE_RAD`
/// (`0.03°`): suppresses 1-count mouse buzz without any step discontinuity while preserving
/// normal pans (`>= 0.1°`) at `>99.99%` exact amplitude.
#[inline]
pub fn apply_micro_jitter_deadzone(angle_rad: f64) -> f64 {
    if !angle_rad.is_finite() || angle_rad == 0.0 {
        return 0.0;
    }
    let ratio = angle_rad / MICRO_JITTER_DEADZONE_RAD;
    let r2 = ratio * ratio;
    if r2 >= 25.0 {
        return angle_rad;
    }
    angle_rad * (1.0 - (-r2).exp())
}

/// Seqlock-protected storage for the previous frame's `world_to_view` matrix and mouse totals
/// used by online `WorldToViewMatrix` auto-calibration.
struct AutoCalState {
    prev_w2v: [f32; 16],
    prev_accum_x: i64,
    prev_accum_y: i64,
    prev_frame_seq: u64,
    has_prev: bool,
    locked_x: bool,
    locked_y: bool,
    samples_x: u32,
    samples_y: u32,
    cum_yaw: f64,
    cum_pitch: f64,
}

impl AutoCalState {
    const fn new() -> Self {
        Self {
            prev_w2v: [0.0; 16],
            prev_accum_x: 0,
            prev_accum_y: 0,
            prev_frame_seq: 0,
            has_prev: false,
            locked_x: false,
            locked_y: false,
            samples_x: 0,
            samples_y: 0,
            cum_yaw: 0.0,
            cum_pitch: 0.0,
        }
    }
}

/// Self-contained lock-free 8 kHz mouse tap, per-frame pose history ring, and
/// online `WorldToViewMatrix` auto-calibrator.
pub struct WarpInputCore {
    raw_x_accum: AtomicI64,
    raw_y_accum: AtomicI64,
    last_event_qpc_ns: AtomicU64,
    ring_head: AtomicU64,
    ring: [RingSlot; RING_CAPACITY],
    sim_snap: SimSnapshotCell,
    frame_pose_head: AtomicU64,
    frame_poses: [FramePoseSlot; FRAME_POSE_RING],
    gameplay_camera_active: AtomicBool,
    bypass_reason: AtomicU8,
    rad_per_count_x_bits: AtomicU32,
    rad_per_count_y_bits: AtomicU32,
    invert_y: AtomicBool,
    /// Online-calibrated signed radians-per-count (`f32` bits); active when `auto_cal_*_active` is true.
    auto_cal_x_bits: AtomicU32,
    auto_cal_y_bits: AtomicU32,
    auto_cal_x_active: AtomicBool,
    auto_cal_y_active: AtomicBool,
    auto_cal: std::sync::Mutex<AutoCalState>,
    /// EMA-smoothed angular velocity in counts/sec packed as `f32` bits.
    ema_vel_x_bits: AtomicU32,
    ema_vel_y_bits: AtomicU32,
}

impl Default for WarpInputCore {
    fn default() -> Self {
        Self::new()
    }
}

impl WarpInputCore {
    pub const fn new() -> Self {
        Self {
            raw_x_accum: AtomicI64::new(0),
            raw_y_accum: AtomicI64::new(0),
            last_event_qpc_ns: AtomicU64::new(0),
            ring_head: AtomicU64::new(0),
            ring: [const { RingSlot::new() }; RING_CAPACITY],
            sim_snap: SimSnapshotCell::new(),
            frame_pose_head: AtomicU64::new(0),
            frame_poses: [const { FramePoseSlot::new() }; FRAME_POSE_RING],
            gameplay_camera_active: AtomicBool::new(false),
            bypass_reason: AtomicU8::new(BypassReason::Inactive as u8),
            rad_per_count_x_bits: AtomicU32::new(DEFAULT_RAD_PER_COUNT.to_bits()),
            rad_per_count_y_bits: AtomicU32::new(DEFAULT_RAD_PER_COUNT.to_bits()),
            invert_y: AtomicBool::new(false),
            auto_cal_x_bits: AtomicU32::new(DEFAULT_RAD_PER_COUNT.to_bits()),
            auto_cal_y_bits: AtomicU32::new((-DEFAULT_RAD_PER_COUNT).to_bits()),
            auto_cal_x_active: AtomicBool::new(false),
            auto_cal_y_active: AtomicBool::new(false),
            auto_cal: std::sync::Mutex::new(AutoCalState::new()),
            ema_vel_x_bits: AtomicU32::new(0),
            ema_vel_y_bits: AtomicU32::new(0),
        }
    }

    /// Wait-free ingestion of one raw mouse delta packet `(dx, dy)` timestamped at `qpc_ns`.
    pub fn push_raw_delta_at(&self, dx: i64, dy: i64, qpc_ns: u64) {
        if dx == 0 && dy == 0 {
            return;
        }
        let nx = self
            .raw_x_accum
            .fetch_add(dx, Ordering::Relaxed)
            .wrapping_add(dx);
        let ny = self
            .raw_y_accum
            .fetch_add(dy, Ordering::Relaxed)
            .wrapping_add(dy);
        self.last_event_qpc_ns.store(qpc_ns, Ordering::Release);

        let ticket = self.ring_head.fetch_add(1, Ordering::AcqRel);
        let slot = &self.ring[(ticket as usize) & RING_MASK];
        let write_seq = (ticket << 1) | 1;
        slot.seq.store(write_seq, Ordering::Release);
        slot.qpc_ns.store(qpc_ns, Ordering::Relaxed);
        slot.accum_x.store(nx, Ordering::Relaxed);
        slot.accum_y.store(ny, Ordering::Relaxed);
        slot.seq.store((ticket + 1) << 1, Ordering::Release);
    }

    /// Updates live gameplay camera eligibility and bypass reason.
    pub fn set_camera_gate(&self, active: bool, bypass: BypassReason) {
        let was = self.gameplay_camera_active.swap(active, Ordering::Release);
        self.bypass_reason.store(
            if active {
                BypassReason::None as u8
            } else {
                bypass as u8
            },
            Ordering::Release,
        );
        if !active && was {
            // Re-anchor simulation snapshot on bypass exit/entry so returning from a menu
            // never leaks stale accumulated counts into the first frame.
            self.reset_velocity();
            let now = self.last_event_qpc_ns.load(Ordering::Acquire);
            self.on_sim_sampled_at(now);
        }
    }

    /// Returns whether gameplay camera input is currently active (not in menus/cursor/map/wheel).
    #[inline]
    pub fn gameplay_camera_active(&self) -> bool {
        self.gameplay_camera_active.load(Ordering::Acquire)
    }

    /// Returns the active bypass reason.
    #[inline]
    pub fn bypass_reason(&self) -> BypassReason {
        if self.gameplay_camera_active.load(Ordering::Acquire) {
            BypassReason::None
        } else {
            BypassReason::from_u8(self.bypass_reason.load(Ordering::Acquire))
        }
    }

    /// Updates calibrated title mouse look radians-per-count and vertical inversion.
    pub fn set_look_calibration(&self, rad_per_count_x: f32, rad_per_count_y: f32, invert_y: bool) {
        if rad_per_count_x.is_finite() && (1e-6..=0.25).contains(&rad_per_count_x) {
            self.rad_per_count_x_bits
                .store(rad_per_count_x.to_bits(), Ordering::Relaxed);
        }
        if rad_per_count_y.is_finite() && (1e-6..=0.25).contains(&rad_per_count_y) {
            self.rad_per_count_y_bits
                .store(rad_per_count_y.to_bits(), Ordering::Relaxed);
        }
        self.invert_y.store(invert_y, Ordering::Relaxed);
    }

    /// Captures the monotonic mouse accumulator snapshot for the latest game simulation tick.
    pub fn on_sim_sampled_at(&self, sim_qpc_ns: u64) {
        let ax = self.raw_x_accum.load(Ordering::Acquire);
        let ay = self.raw_y_accum.load(Ordering::Acquire);
        self.sim_snap.store(sim_qpc_ns, ax, ay);
    }

    /// Stamps one rendered frame into the 32-entry per-frame pose history ring using the
    /// current simulation-tick mouse accumulator and camera `(yaw, pitch)`.
    pub fn stamp_frame_pose(&self, frame_seq: u64, cam_yaw: f32, cam_pitch: f32) -> FramePose {
        let (mut sim_qpc_ns, mut sim_accum_x, mut sim_accum_y) = self.sim_snap.load();
        if sim_qpc_ns == 0 {
            sim_accum_x = self.raw_x_accum.load(Ordering::Acquire);
            sim_accum_y = self.raw_y_accum.load(Ordering::Acquire);
            sim_qpc_ns = self.last_event_qpc_ns.load(Ordering::Acquire);
        }
        let pose = FramePose {
            frame_seq,
            sim_accum_x,
            sim_accum_y,
            sim_qpc_ns,
            cam_yaw: if cam_yaw.is_finite() { cam_yaw } else { 0.0 },
            cam_pitch: if cam_pitch.is_finite() {
                cam_pitch
            } else {
                0.0
            },
        };
        let ticket = self.frame_pose_head.fetch_add(1, Ordering::AcqRel);
        let slot = &self.frame_poses[(ticket as usize) & FRAME_POSE_MASK];
        slot.seq.store((ticket << 1) | 1, Ordering::Release);
        slot.frame_seq.store(pose.frame_seq, Ordering::Relaxed);
        slot.sim_accum_x.store(pose.sim_accum_x, Ordering::Relaxed);
        slot.sim_accum_y.store(pose.sim_accum_y, Ordering::Relaxed);
        slot.sim_qpc_ns.store(pose.sim_qpc_ns, Ordering::Relaxed);
        slot.cam_yaw_bits
            .store(pose.cam_yaw.to_bits(), Ordering::Relaxed);
        slot.cam_pitch_bits
            .store(pose.cam_pitch.to_bits(), Ordering::Relaxed);
        slot.seq.store((ticket + 1) << 1, Ordering::Release);
        pose
    }

    fn read_frame_pose_slot(&self, ticket: u64) -> Option<FramePose> {
        let slot = &self.frame_poses[(ticket as usize) & FRAME_POSE_MASK];
        let expected_seq = (ticket + 1) << 1;
        let s1 = slot.seq.load(Ordering::Acquire);
        if s1 != expected_seq {
            return None;
        }
        let pose = FramePose {
            frame_seq: slot.frame_seq.load(Ordering::Relaxed),
            sim_accum_x: slot.sim_accum_x.load(Ordering::Relaxed),
            sim_accum_y: slot.sim_accum_y.load(Ordering::Relaxed),
            sim_qpc_ns: slot.sim_qpc_ns.load(Ordering::Relaxed),
            cam_yaw: f32::from_bits(slot.cam_yaw_bits.load(Ordering::Relaxed)),
            cam_pitch: f32::from_bits(slot.cam_pitch_bits.load(Ordering::Relaxed)),
        };
        let s2 = slot.seq.load(Ordering::Acquire);
        (s1 == s2).then_some(pose)
    }

    /// Looks up a previously stamped frame pose by exact `frame_seq` inside the 32-frame ring.
    pub fn lookup_frame_pose(&self, frame_seq: u64) -> Option<FramePose> {
        let head = self.frame_pose_head.load(Ordering::Acquire);
        if head == 0 {
            return None;
        }
        let oldest = head.saturating_sub(FRAME_POSE_RING as u64 - 1);
        let mut ticket = head;
        while ticket > oldest {
            ticket -= 1;
            if let Some(pose) = self.read_frame_pose_slot(ticket)
                && pose.frame_seq == frame_seq
            {
                return Some(pose);
            }
        }
        None
    }

    /// Returns the most recent anchored `(prev_pose, curr_pose)` pair for Multi-FG slot
    /// interpolation or direct present. Falls back cleanly to `sim_snap` before 2 frames stamp.
    pub fn latest_frame_anchor(&self) -> FramePoseAnchor {
        let head = self.frame_pose_head.load(Ordering::Acquire);
        if head >= 2
            && let (Some(curr), Some(prev)) = (
                self.read_frame_pose_slot(head - 1),
                self.read_frame_pose_slot(head - 2),
            )
        {
            return FramePoseAnchor {
                frame_seq: curr.frame_seq,
                prev_accum: (prev.sim_accum_x, prev.sim_accum_y),
                curr_accum: (curr.sim_accum_x, curr.sim_accum_y),
                sim_qpc_ns: curr.sim_qpc_ns,
            };
        }
        if head == 1
            && let Some(curr) = self.read_frame_pose_slot(0)
        {
            return FramePoseAnchor {
                frame_seq: curr.frame_seq,
                prev_accum: (curr.sim_accum_x, curr.sim_accum_y),
                curr_accum: (curr.sim_accum_x, curr.sim_accum_y),
                sim_qpc_ns: curr.sim_qpc_ns,
            };
        }
        let (sim_ns, ax, ay) = self.sim_snap.load();
        FramePoseAnchor {
            frame_seq: 0,
            prev_accum: (ax, ay),
            curr_accum: (ax, ay),
            sim_qpc_ns: sim_ns,
        }
    }

    /// Feeds one rendered frame's `WorldToViewMatrix` into the per-frame pose history ring AND
    /// updates the online signed `(rad_per_count_x, rad_per_count_y)` auto-calibrator whenever
    /// steady non-cut gameplay camera motion is observed (`0.05° < |Δcam| < 12°`, `|Δmouse| > 4`).
    pub fn on_camera_world_to_view(&self, frame_seq: u64, world_to_view: &[f32; 16]) -> FramePose {
        let (sim_ns, sim_x, sim_y) = self.sim_snap.load();
        let (cur_x, cur_y) = if sim_ns != 0 {
            (sim_x, sim_y)
        } else {
            (
                self.raw_x_accum.load(Ordering::Acquire),
                self.raw_y_accum.load(Ordering::Acquire),
            )
        };

        let mut cal = self.auto_cal.lock().unwrap_or_else(|p| p.into_inner());
        let gameplay_live = self.gameplay_camera_active.load(Ordering::Acquire);
        if cal.has_prev
            && frame_seq != cal.prev_frame_seq
            && let Some((dyaw, dpitch)) =
                extract_camera_delta_yaw_pitch(&cal.prev_w2v, world_to_view)
        {
            let total_cam = dyaw.hypot(dpitch);
            if total_cam < AUTO_CAL_MAX_CAM_RAD {
                cal.cum_yaw += dyaw;
                cal.cum_pitch += dpitch;
            }
            if gameplay_live && total_cam < AUTO_CAL_MAX_CAM_RAD {
                let dmx = cur_x.wrapping_sub(cal.prev_accum_x) as f64;
                let dmy = cur_y.wrapping_sub(cal.prev_accum_y) as f64;
                if dmx.abs() > AUTO_CAL_MIN_MOUSE_COUNTS
                    && dyaw.abs() > AUTO_CAL_MIN_CAM_RAD
                    && dyaw.abs() < AUTO_CAL_MAX_CAM_RAD
                {
                    let raw_gain = dyaw / dmx;
                    let clamped = raw_gain.signum()
                        * raw_gain
                            .abs()
                            .clamp(AUTO_CAL_MIN_RAD_PER_COUNT, AUTO_CAL_MAX_RAD_PER_COUNT);
                    let prev_g =
                        f64::from(f32::from_bits(self.auto_cal_x_bits.load(Ordering::Relaxed)));
                    let next_g = if !cal.locked_x || prev_g.signum() != clamped.signum() {
                        clamped
                    } else {
                        prev_g * 0.80 + clamped * 0.20
                    };
                    self.auto_cal_x_bits
                        .store((next_g as f32).to_bits(), Ordering::Relaxed);
                    self.auto_cal_x_active.store(true, Ordering::Release);
                    cal.locked_x = true;
                    cal.samples_x = cal.samples_x.saturating_add(1);
                }
                if dmy.abs() > AUTO_CAL_MIN_MOUSE_COUNTS
                    && dpitch.abs() > AUTO_CAL_MIN_CAM_RAD
                    && dpitch.abs() < AUTO_CAL_MAX_CAM_RAD
                {
                    let raw_gain = dpitch / dmy;
                    let clamped = raw_gain.signum()
                        * raw_gain
                            .abs()
                            .clamp(AUTO_CAL_MIN_RAD_PER_COUNT, AUTO_CAL_MAX_RAD_PER_COUNT);
                    let prev_g =
                        f64::from(f32::from_bits(self.auto_cal_y_bits.load(Ordering::Relaxed)));
                    let next_g = if !cal.locked_y || prev_g.signum() != clamped.signum() {
                        clamped
                    } else {
                        prev_g * 0.80 + clamped * 0.20
                    };
                    self.auto_cal_y_bits
                        .store((next_g as f32).to_bits(), Ordering::Relaxed);
                    self.auto_cal_y_active.store(true, Ordering::Release);
                    cal.locked_y = true;
                    cal.samples_y = cal.samples_y.saturating_add(1);
                }
            }
        }
        cal.prev_w2v = *world_to_view;
        cal.prev_accum_x = cur_x;
        cal.prev_accum_y = cur_y;
        cal.prev_frame_seq = frame_seq;
        cal.has_prev = true;
        let (yaw_out, pitch_out) = (cal.cum_yaw as f32, cal.cum_pitch as f32);
        drop(cal);

        self.stamp_frame_pose(frame_seq, yaw_out, pitch_out)
    }

    /// Returns the currently active signed `(rad_per_count_x, rad_per_count_y)` gains
    /// (online auto-calibrated when locked, else manual calibration with `invert_y` sign).
    pub fn effective_signed_gains(&self) -> (f64, f64) {
        let gain_x = if self.auto_cal_x_active.load(Ordering::Acquire) {
            f64::from(f32::from_bits(self.auto_cal_x_bits.load(Ordering::Relaxed)))
        } else {
            f64::from(f32::from_bits(
                self.rad_per_count_x_bits.load(Ordering::Relaxed),
            ))
        };
        let gain_y = if self.auto_cal_y_active.load(Ordering::Acquire) {
            f64::from(f32::from_bits(self.auto_cal_y_bits.load(Ordering::Relaxed)))
        } else {
            let pitch_sign = if self.invert_y.load(Ordering::Relaxed) {
                1.0
            } else {
                -1.0
            };
            pitch_sign
                * f64::from(f32::from_bits(
                    self.rad_per_count_y_bits.load(Ordering::Relaxed),
                ))
        };
        (gain_x, gain_y)
    }

    /// Returns whether online `WorldToViewMatrix` auto-calibration has locked on `(x, y)`.
    pub fn auto_calibration_locked(&self) -> (bool, bool) {
        (
            self.auto_cal_x_active.load(Ordering::Acquire),
            self.auto_cal_y_active.load(Ordering::Acquire),
        )
    }

    /// Clears smoothed velocity state (e.g., on menu entry or camera cut).
    pub fn reset_velocity(&self) {
        self.ema_vel_x_bits.store(0, Ordering::Relaxed);
        self.ema_vel_y_bits.store(0, Ordering::Relaxed);
    }

    /// Reads one ring slot consistently via seqlock, returning `Some((ts, ax, ay))`.
    fn read_slot(&self, ticket: u64) -> Option<(u64, i64, i64)> {
        let slot = &self.ring[(ticket as usize) & RING_MASK];
        let expected_seq = (ticket + 1) << 1;
        let s1 = slot.seq.load(Ordering::Acquire);
        if s1 != expected_seq {
            return None;
        }
        let ts = slot.qpc_ns.load(Ordering::Relaxed);
        let ax = slot.accum_x.load(Ordering::Relaxed);
        let ay = slot.accum_y.load(Ordering::Relaxed);
        let s2 = slot.seq.load(Ordering::Acquire);
        (s1 == s2).then_some((ts, ax, ay))
    }

    /// Finds the newest committed ring sample with `qpc_ns <= target_ns`, plus an
    /// earlier sample inside `[target_ns - VELOCITY_WINDOW_NS, newest_ts]` for velocity estimation.
    fn lookup_at(
        &self,
        target_ns: u64,
        sim_ns: u64,
        sim_x: i64,
        sim_y: i64,
    ) -> (u64, i64, i64, Option<(u64, i64, i64)>) {
        let head = self.ring_head.load(Ordering::Acquire);
        if head == 0 {
            return (sim_ns, sim_x, sim_y, None);
        }
        let oldest_ticket = head.saturating_sub(RING_CAPACITY as u64 - 1);
        let mut newest: Option<(u64, i64, i64)> = None;
        let mut vel_base: Option<(u64, i64, i64)> = None;
        let vel_floor_ns = target_ns.saturating_sub(VELOCITY_WINDOW_NS).max(sim_ns);

        let mut ticket = head;
        while ticket > oldest_ticket {
            ticket -= 1;
            let Some(sample) = self.read_slot(ticket) else {
                continue;
            };
            let (ts, _, _) = sample;
            if ts > target_ns {
                continue;
            }
            if ts < sim_ns {
                // Strictly causal clamp: never rewind behind the rendered simulation frame.
                break;
            }
            if newest.is_none() {
                newest = Some(sample);
            }
            if ts >= vel_floor_ns {
                vel_base = Some(sample);
            } else {
                vel_base = Some(sample);
                break;
            }
        }

        match newest {
            Some((ts, ax, ay)) => (ts, ax, ay, vel_base),
            None => (sim_ns, sim_x, sim_y, None),
        }
    }

    /// Evaluates the exact warp angles `(yaw_rad, pitch_rad)` and turn latency at `now_ns`
    /// anchored against the latest simulation snapshot (`alpha = 1.0`).
    pub fn sample_at(
        &self,
        now_ns: u64,
        input_delay_ms: f32,
        draw_ahead: f32,
        sensitivity_scale: f32,
    ) -> WarpInputSample {
        let (sim_ns, sim_x, sim_y) = self.sim_snap.load();
        let anchor = FramePoseAnchor {
            frame_seq: 0,
            prev_accum: (sim_x, sim_y),
            curr_accum: (sim_x, sim_y),
            sim_qpc_ns: sim_ns,
        };
        self.sample_anchored_at(
            now_ns,
            anchor,
            1.0,
            input_delay_ms,
            draw_ahead,
            sensitivity_scale,
        )
    }

    /// Evaluates the exact warp angles `(yaw_rad, pitch_rad)` for a specific rendered frame
    /// (and Multi-FG slot weight `slot_alpha = (slot_index + 1) / total_slots`).
    ///
    /// Computes the slot's true rendered pose `M_slot = prev + alpha * (curr - prev)` and
    /// warps smoothly to `live_accum(now - input_delay) - M_slot`, eliminating the 30-50 Hz
    /// sawtooth snap-back caused by global `sim_snap` jumps across Multi-FG slots.
    pub fn sample_anchored_at(
        &self,
        now_ns: u64,
        anchor: FramePoseAnchor,
        slot_alpha: f64,
        input_delay_ms: f32,
        draw_ahead: f32,
        sensitivity_scale: f32,
    ) -> WarpInputSample {
        let sim_ns = anchor.sim_qpc_ns;
        let (slot_x, slot_y) = anchor.interpolated_accum(slot_alpha);
        let sim_age_ms = if sim_ns != 0 && now_ns >= sim_ns {
            (now_ns - sim_ns) as f32 / 1_000_000.0
        } else {
            0.0
        };

        if !self.gameplay_camera_active.load(Ordering::Acquire) {
            let bypass = BypassReason::from_u8(self.bypass_reason.load(Ordering::Acquire));
            return WarpInputSample {
                sim_age_ms,
                bypass: if bypass == BypassReason::None {
                    BypassReason::Inactive
                } else {
                    bypass
                },
                ..WarpInputSample::default()
            };
        }

        let delay_clamped = if input_delay_ms.is_finite() {
            input_delay_ms.clamp(0.0, 10.0)
        } else {
            0.0
        };
        let delay_ns = (f64::from(delay_clamped) * 1_000_000.0).round() as u64;
        let target_ns = now_ns.saturating_sub(delay_ns);

        let (sample_ns, sample_x, sample_y, vel_base) =
            self.lookup_at(target_ns, sim_ns, anchor.curr_accum.0, anchor.curr_accum.1);
        let raw_dx = sample_x as f64 - slot_x;
        let raw_dy = sample_y as f64 - slot_y;

        // Estimate smoothed angular velocity (counts/sec) strictly from causal events <= target_ns.
        let idle_ns = target_ns.saturating_sub(sample_ns);
        let (vel_x_cps, vel_y_cps) = if idle_ns >= VELOCITY_IDLE_CUTOFF_NS || sample_ns <= sim_ns {
            self.reset_velocity();
            (0.0, 0.0)
        } else {
            let prev_vx = f64::from(f32::from_bits(self.ema_vel_x_bits.load(Ordering::Relaxed)));
            let prev_vy = f64::from(f32::from_bits(self.ema_vel_y_bits.load(Ordering::Relaxed)));
            let (inst_vx, inst_vy) = match vel_base {
                Some((base_ns, base_x, base_y))
                    if sample_ns.saturating_sub(base_ns) >= MIN_VELOCITY_DT_NS =>
                {
                    let dt_s = (sample_ns - base_ns) as f64 / 1_000_000_000.0;
                    (
                        sample_x.wrapping_sub(base_x) as f64 / dt_s,
                        sample_y.wrapping_sub(base_y) as f64 / dt_s,
                    )
                }
                _ if sample_ns.saturating_sub(sim_ns) >= MIN_VELOCITY_DT_NS => {
                    let dt_s = (sample_ns - sim_ns) as f64 / 1_000_000_000.0;
                    (
                        sample_x.wrapping_sub(anchor.curr_accum.0) as f64 / dt_s,
                        sample_y.wrapping_sub(anchor.curr_accum.1) as f64 / dt_s,
                    )
                }
                _ => (prev_vx, prev_vy),
            };
            let ema_alpha = 0.35;
            let mut vx = if prev_vx.is_finite() {
                prev_vx * (1.0 - ema_alpha) + inst_vx * ema_alpha
            } else {
                inst_vx
            };
            let mut vy = if prev_vy.is_finite() {
                prev_vy * (1.0 - ema_alpha) + inst_vy * ema_alpha
            } else {
                inst_vy
            };
            if idle_ns > VELOCITY_IDLE_DECAY_START_NS {
                let over_ms = (idle_ns - VELOCITY_IDLE_DECAY_START_NS) as f64 / 1_000_000.0;
                let decay = (-over_ms / 4.0).exp();
                vx *= decay;
                vy *= decay;
            }
            if !vx.is_finite() {
                vx = 0.0;
            }
            if !vy.is_finite() {
                vy = 0.0;
            }
            self.ema_vel_x_bits
                .store((vx as f32).to_bits(), Ordering::Relaxed);
            self.ema_vel_y_bits
                .store((vy as f32).to_bits(), Ordering::Relaxed);
            (vx, vy)
        };

        let sens_mult = if sensitivity_scale.is_finite() {
            f64::from(sensitivity_scale.clamp(0.25, 2.0))
        } else {
            1.0
        };
        let (signed_gain_x, signed_gain_y) = self.effective_signed_gains();
        let gain_x = signed_gain_x * sens_mult;
        let gain_y = signed_gain_y * sens_mult;
        let mag_x = gain_x.abs();
        let mag_y = gain_y.abs();

        let lead_frac = if draw_ahead.is_finite() {
            f64::from(draw_ahead.clamp(0.0, 1.0))
        } else {
            0.0
        };
        let lead_sec = lead_frac * MAX_DRAW_AHEAD_SEC;
        let max_lead_counts_x = if mag_x > 1e-7 {
            MAX_PREDICT_LEAD_RAD / mag_x
        } else {
            0.0
        };
        let max_lead_counts_y = if mag_y > 1e-7 {
            MAX_PREDICT_LEAD_RAD / mag_y
        } else {
            0.0
        };
        let lead_dx = (vel_x_cps * lead_sec).clamp(-max_lead_counts_x, max_lead_counts_x);
        let lead_dy = (vel_y_cps * lead_sec).clamp(-max_lead_counts_y, max_lead_counts_y);

        let pred_dx = raw_dx + lead_dx;
        let pred_dy = raw_dy + lead_dy;

        let yaw_raw = apply_micro_jitter_deadzone(pred_dx * gain_x);
        let pitch_raw = apply_micro_jitter_deadzone(pred_dy * gain_y);

        let yaw_rad = if yaw_raw.is_finite() {
            (yaw_raw as f32).clamp(-MAX_WARP_YAW_RAD, MAX_WARP_YAW_RAD)
        } else {
            0.0
        };
        let pitch_rad = if pitch_raw.is_finite() {
            (pitch_raw as f32).clamp(-MAX_WARP_PITCH_RAD, MAX_WARP_PITCH_RAD)
        } else {
            0.0
        };

        let input_age_ms = if sample_ns > sim_ns && now_ns >= sample_ns {
            Some((now_ns - sample_ns) as f32 / 1_000_000.0)
        } else {
            None
        };

        WarpInputSample {
            yaw_rad,
            pitch_rad,
            raw_delta_counts: (raw_dx, raw_dy),
            predicted_delta_counts: (pred_dx, pred_dy),
            warped_event_ns: sample_ns,
            input_age_ms,
            sim_age_ms,
            bypass: BypassReason::None,
        }
    }

    /// Returns the total monotonic raw mouse counts `(accum_x, accum_y, last_event_qpc_ns)`.
    pub fn monotonic_totals(&self) -> (i64, i64, u64) {
        (
            self.raw_x_accum.load(Ordering::Acquire),
            self.raw_y_accum.load(Ordering::Acquire),
            self.last_event_qpc_ns.load(Ordering::Acquire),
        )
    }
}

/// Process-wide lock-free 8 kHz mouse tap shared between `pegasus-hle` and `pegasus-gpu`.
static GLOBAL: WarpInputCore = WarpInputCore::new();

/// High-resolution monotonic timestamp in nanoseconds (Win32 QPC on Windows).
#[cfg(windows)]
pub fn qpc_ns() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
        fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
    }
    static QPC_BASE_AND_FREQ: OnceLock<(i64, u64)> = OnceLock::new();
    let &(base, freq) = QPC_BASE_AND_FREQ.get_or_init(|| {
        let mut f = 0i64;
        let mut c = 0i64;
        // SAFETY: valid writable `i64` pointers for Win32 QPC queries.
        unsafe {
            let _ = QueryPerformanceFrequency(&mut f);
            let _ = QueryPerformanceCounter(&mut c);
        }
        (c, (f.max(1)) as u64)
    });
    let mut now = 0i64;
    // SAFETY: valid writable `i64` pointer.
    unsafe {
        let _ = QueryPerformanceCounter(&mut now);
    }
    let ticks = now.saturating_sub(base).max(0) as u64;
    // Add 1 ns so valid timestamps are always non-zero.
    ((u128::from(ticks) * 1_000_000_000u128) / u128::from(freq)) as u64 + 1
}

#[cfg(not(windows))]
pub fn qpc_ns() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = ORIGIN.get_or_init(Instant::now);
    origin.elapsed().as_nanos() as u64 + 1
}

/// Pushes an accepted raw mouse packet `(dx, dy)` onto the global 8 kHz lock-free ring.
#[inline]
pub fn push_raw_mouse_delta(dx: i64, dy: i64) {
    if dx == 0 && dy == 0 {
        return;
    }
    GLOBAL.push_raw_delta_at(dx, dy, qpc_ns());
}

/// Records that the title consumed mouse input for its current simulation tick.
#[inline]
pub fn on_sim_input_sampled() {
    GLOBAL.on_sim_sampled_at(qpc_ns());
}

/// Records a simulation-tick mouse sample alongside live per-axis look calibration.
#[inline]
pub fn on_sim_input_sampled_with_scale(rad_per_count_x: f32, rad_per_count_y: f32, invert_y: bool) {
    GLOBAL.set_look_calibration(rad_per_count_x, rad_per_count_y, invert_y);
    GLOBAL.on_sim_sampled_at(qpc_ns());
}

/// Updates live gameplay camera eligibility and bypass reason from the input layer.
#[inline]
pub fn set_gameplay_camera_active(active: bool, bypass: BypassReason) {
    GLOBAL.set_camera_gate(active, bypass);
}

/// Returns whether gameplay camera input is currently active.
#[inline]
pub fn is_gameplay_camera_active() -> bool {
    GLOBAL.gameplay_camera_active()
}

/// Returns the active bypass reason.
#[inline]
pub fn bypass_reason() -> BypassReason {
    GLOBAL.bypass_reason()
}

/// Evaluates the live warp input sample right before GPU warp dispatch.
#[inline]
pub fn sample_live(
    input_delay_ms: f32,
    draw_ahead: f32,
    sensitivity_scale: f32,
) -> WarpInputSample {
    GLOBAL.sample_at(qpc_ns(), input_delay_ms, draw_ahead, sensitivity_scale)
}

/// Evaluates the live warp input sample anchored to a specific rendered frame pair and
/// Multi-FG slot weight (`slot_alpha = (slot_index + 1) / total_slots`).
#[inline]
pub fn sample_live_anchored(
    anchor: FramePoseAnchor,
    slot_alpha: f64,
    input_delay_ms: f32,
    draw_ahead: f32,
    sensitivity_scale: f32,
) -> WarpInputSample {
    GLOBAL.sample_anchored_at(
        qpc_ns(),
        anchor,
        slot_alpha,
        input_delay_ms,
        draw_ahead,
        sensitivity_scale,
    )
}

/// Feeds a rendered frame's `world_to_view` matrix into the global 32-frame pose history ring
/// and online `WorldToViewMatrix` auto-calibrator.
#[inline]
pub fn on_camera_world_to_view(frame_seq: u64, world_to_view: &[f32; 16]) -> FramePose {
    GLOBAL.on_camera_world_to_view(frame_seq, world_to_view)
}

/// Returns the most recent `(prev, curr)` anchored mouse pose pair for `dlssfg::FramePacket`
/// and `presenting.rs` direct present.
#[inline]
pub fn latest_frame_anchor() -> FramePoseAnchor {
    GLOBAL.latest_frame_anchor()
}

/// Looks up a previously stamped frame pose by `frame_seq`.
#[inline]
pub fn lookup_frame_pose(frame_seq: u64) -> Option<FramePose> {
    GLOBAL.lookup_frame_pose(frame_seq)
}

/// Returns whether online `WorldToViewMatrix` auto-calibration is locked on `(x, y)`
/// alongside the active signed `(rad_per_count_x, rad_per_count_y)`.
#[inline]
pub fn calibration_telemetry() -> ((bool, bool), (f64, f64)) {
    (
        GLOBAL.auto_calibration_locked(),
        GLOBAL.effective_signed_gains(),
    )
}

/// Returns the global monotonic totals `(accum_x, accum_y, last_event_qpc_ns)`.
#[inline]
pub fn monotonic_totals() -> (i64, i64, u64) {
    GLOBAL.monotonic_totals()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn ring_8khz_input_delay_lookback_0ms_3ms_8ms_is_exact_and_causal() {
        let core = WarpInputCore::new();
        core.set_camera_gate(true, BypassReason::None);
        core.set_look_calibration(0.001, 0.001, false);
        let t0 = 100 * MS;
        core.on_sim_sampled_at(t0);

        // Push 80 packets over 10 ms (8,000 Hz = 125 us per packet), +2 counts X each.
        for i in 1..=80u64 {
            core.push_raw_delta_at(2, -1, t0 + i * 125_000);
        }
        let now = t0 + 10 * MS;

        // 0 ms delay: all 80 packets = +160 counts X, -80 counts Y.
        let s0 = core.sample_at(now, 0.0, 0.0, 1.0);
        assert_eq!(s0.bypass, BypassReason::None);
        assert!((s0.raw_delta_counts.0 - 160.0).abs() < 1e-6);
        assert!((s0.raw_delta_counts.1 - (-80.0)).abs() < 1e-6);
        assert!((s0.yaw_rad - 0.160).abs() < 1e-5);
        assert!((s0.pitch_rad - 0.080).abs() < 1e-5);
        assert_eq!(s0.input_age_ms, Some(0.0));

        // 3 ms delay: target = t0 + 7 ms -> packet 56 -> +112 counts X, -56 counts Y.
        let s3 = core.sample_at(now, 3.0, 0.0, 1.0);
        assert!((s3.raw_delta_counts.0 - 112.0).abs() < 1e-6);
        assert!((s3.raw_delta_counts.1 - (-56.0)).abs() < 1e-6);
        assert!((s3.input_age_ms.unwrap() - 3.0).abs() < 1e-4);

        // 8 ms delay: target = t0 + 2 ms -> packet 16 -> +32 counts X, -16 counts Y.
        let s8 = core.sample_at(now, 8.0, 0.0, 1.0);
        assert!((s8.raw_delta_counts.0 - 32.0).abs() < 1e-6);
        assert!((s8.raw_delta_counts.1 - (-16.0)).abs() < 1e-6);
        assert!((s8.input_age_ms.unwrap() - 8.0).abs() < 1e-4);
    }

    #[test]
    fn draw_ahead_leads_smoothly_and_clamps_extreme_flicks_to_18_and_12_deg() {
        let core = WarpInputCore::new();
        core.set_camera_gate(true, BypassReason::None);
        core.set_look_calibration(0.002, 0.002, false);
        let t0 = 50 * MS;
        core.on_sim_sampled_at(t0);

        // Smooth rightward pan: 10 counts/ms -> +40 counts over 4 ms.
        for ms in 1..=4u64 {
            core.push_raw_delta_at(10, 0, t0 + ms * MS);
        }
        let s_no_lead = core.sample_at(t0 + 4 * MS, 0.0, 0.0, 1.0);
        let s_half_lead = core.sample_at(t0 + 4 * MS, 0.0, 0.5, 1.0);
        assert!(
            s_half_lead.yaw_rad > s_no_lead.yaw_rad,
            "draw ahead must lead in motion direction ({} vs {})",
            s_half_lead.yaw_rad,
            s_no_lead.yaw_rad
        );

        // Extreme flick: +5000 counts X, -5000 counts Y -> clamped strictly to ±18° / ±12°.
        core.push_raw_delta_at(5000, -5000, t0 + 5 * MS);
        let extreme = core.sample_at(t0 + 5 * MS, 0.0, 1.0, 2.0);
        assert!((extreme.yaw_rad - MAX_WARP_YAW_RAD).abs() < 1e-5);
        assert!((extreme.pitch_rad - MAX_WARP_PITCH_RAD).abs() < 1e-5);
        assert!(extreme.yaw_rad.is_finite() && extreme.pitch_rad.is_finite());
    }

    #[test]
    fn menu_cursor_bypass_zeroes_delta_and_prevents_post_menu_jump() {
        let core = WarpInputCore::new();
        core.set_camera_gate(true, BypassReason::None);
        let t0 = 10 * MS;
        core.on_sim_sampled_at(t0);
        core.push_raw_delta_at(120, -40, t0 + MS);

        core.set_camera_gate(false, BypassReason::Menu);
        let bypassed = core.sample_at(t0 + 2 * MS, 0.0, 0.5, 1.0);
        assert_eq!(bypassed.bypass, BypassReason::Menu);
        assert_eq!(bypassed.yaw_rad, 0.0);
        assert_eq!(bypassed.pitch_rad, 0.0);

        // Returning to gameplay must NOT leak pre-menu delta into the first frame.
        core.set_camera_gate(true, BypassReason::None);
        let resumed = core.sample_at(t0 + 3 * MS, 0.0, 0.5, 1.0);
        assert_eq!(resumed.bypass, BypassReason::None);
        assert_eq!(resumed.yaw_rad, 0.0);
        assert_eq!(resumed.pitch_rad, 0.0);
    }

    /// Builds a row-major `world_to_view` matrix whose columns are `right`, `up`, `-forward`
    /// for a camera rotated by `(yaw, pitch)` in right-handed `+X right, +Y up, -Z forward` space.
    fn make_w2v(yaw: f64, pitch: f64) -> [f32; 16] {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        // Basis vectors in world space (`R_yaw(yaw) * R_pitch(pitch)` applied to right/up/-fwd):
        // right = (+cy, 0, +sy), up = (-sy*sp, cp, +cy*sp), -forward = (-sy*cp, -sp, +cy*cp).
        let right = [cy, 0.0, sy];
        let up = [-sy * sp, cp, cy * sp];
        let neg_fwd = [-sy * cp, -sp, cy * cp];
        // Columns of `world_to_view` are `right`, `up`, `neg_fwd`:
        [
            right[0] as f32,
            up[0] as f32,
            neg_fwd[0] as f32,
            0.0,
            right[1] as f32,
            up[1] as f32,
            neg_fwd[1] as f32,
            0.0,
            right[2] as f32,
            up[2] as f32,
            neg_fwd[2] as f32,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    }

    #[test]
    fn frame_pose_ring_stores_and_retrieves_32_frames_and_overwrites_cleanly() {
        let core = WarpInputCore::new();
        core.set_camera_gate(true, BypassReason::None);
        for f in 1..=40u64 {
            core.push_raw_delta_at(10, -5, f * 16 * MS);
            core.on_sim_sampled_at(f * 16 * MS);
            core.stamp_frame_pose(f, f as f32 * 0.01, f as f32 * -0.005);
        }
        // Oldest 8 frames were overwritten; newest 31+ frames are exact.
        assert!(core.lookup_frame_pose(1).is_none());
        let p39 = core.lookup_frame_pose(39).expect("frame 39 in ring");
        let p40 = core.lookup_frame_pose(40).expect("frame 40 in ring");
        assert_eq!(p39.sim_accum_x, 390);
        assert_eq!(p40.sim_accum_x, 400);
        assert_eq!(p40.sim_accum_y, -200);
        let anchor = core.latest_frame_anchor();
        assert_eq!(anchor.frame_seq, 40);
        assert_eq!(anchor.prev_accum, (390, -195));
        assert_eq!(anchor.curr_accum, (400, -200));
    }

    #[test]
    fn multi_fg_6x_interpolated_slot_pose_eliminates_sawtooth_across_slots_and_frame_rollover() {
        let core = WarpInputCore::new();
        core.set_camera_gate(true, BypassReason::None);
        core.set_look_calibration(0.002, 0.002, false);

        // Steady rightward mouse pan: +10 counts every 2.5 ms (60 counts per 15 ms native frame).
        let t0 = 100 * MS;
        core.on_sim_sampled_at(t0);
        core.stamp_frame_pose(1, 0.0, 0.0);

        // Frame 2 rendered with accum = 60 at t0 + 15 ms.
        for s in 1..=6u64 {
            core.push_raw_delta_at(10, 0, t0 + s * 2_500_000);
        }
        core.on_sim_sampled_at(t0 + 15 * MS);
        core.stamp_frame_pose(2, 0.12, 0.0);
        let anchor_f2 = core.latest_frame_anchor();
        assert_eq!(anchor_f2.prev_accum, (0, 0));
        assert_eq!(anchor_f2.curr_accum, (60, 0));

        // Meanwhile, Frame 3's simulation tick arrives mid-scanout (sim_snap jumps to 120!)
        // while Frame 2's 6x Multi-FG slots (0..5) are still scanning out on `present_queue`.
        let mut displayed_angles = Vec::new();
        let gain = 0.002f64;
        for slot in 0..6u32 {
            let slot_t = t0 + 15 * MS + u64::from(slot + 1) * 2_500_000;
            core.push_raw_delta_at(10, 0, slot_t);
            if slot == 2 {
                // Frame 3 simulation overwrites global sim_snap while Frame 2 is still in flight!
                core.on_sim_sampled_at(slot_t);
            }
            let alpha = FramePoseAnchor::slot_alpha(slot, 6);
            let sample = core.sample_anchored_at(slot_t, anchor_f2, alpha, 0.0, 0.0, 1.0);
            let (m_slot_x, _) = anchor_f2.interpolated_accum(alpha);
            // Total displayed camera orientation = rendered slot pose + warp angle.
            let displayed_yaw = m_slot_x * gain + f64::from(sample.yaw_rad);
            displayed_angles.push(displayed_yaw);
        }

        // Frame 3 now begins scanning out (prev=60, curr=120) at slot 0..5 -> rollover MUST be monotonic!
        core.on_sim_sampled_at(t0 + 30 * MS);
        core.stamp_frame_pose(3, 0.24, 0.0);
        let anchor_f3 = core.latest_frame_anchor();
        assert_eq!(anchor_f3.prev_accum, (60, 0));
        assert_eq!(anchor_f3.curr_accum, (120, 0));
        for slot in 0..6u32 {
            let slot_t = t0 + 30 * MS + u64::from(slot + 1) * 2_500_000;
            core.push_raw_delta_at(10, 0, slot_t);
            let alpha = FramePoseAnchor::slot_alpha(slot, 6);
            let sample = core.sample_anchored_at(slot_t, anchor_f3, alpha, 0.0, 0.0, 1.0);
            let (m_slot_x, _) = anchor_f3.interpolated_accum(alpha);
            let displayed_yaw = m_slot_x * gain + f64::from(sample.yaw_rad);
            displayed_angles.push(displayed_yaw);
        }

        // Verify strict monotonicity and constant step across all 12 consecutive slots (ZERO sawtooth!).
        assert_eq!(displayed_angles.len(), 12);
        for w in displayed_angles.windows(2) {
            let step = w[1] - w[0];
            assert!(
                step > 0.015 && step < 0.025,
                "expected smooth +0.020 rad/slot without sawtooth snap-back, got step={step:.5} ({:.4} -> {:.4})",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn world_to_view_online_auto_calibration_converges_on_sign_and_gain() {
        let core = WarpInputCore::new();
        core.set_camera_gate(true, BypassReason::None);
        // Intentionally seed wrong manual gain & inverted sign to prove online calibration overrides it.
        core.set_look_calibration(0.0004, 0.0004, true);

        // True game sensitivity: +0.0032 rad/count yaw (right), -0.0024 rad/count pitch (mouse up -> pitch up).
        let true_gain_x = 0.0032f64;
        let true_gain_y = -0.0024f64;
        let mut yaw = 0.0f64;
        let mut pitch = 0.0f64;

        let t0 = 10 * MS;
        core.on_sim_sampled_at(t0);
        core.on_camera_world_to_view(1, &make_w2v(yaw, pitch));

        // Simulate 12 steady frames of mouse motion (+20 counts X, -15 counts Y per frame).
        for f in 2..=13u64 {
            let dx = 20i64;
            let dy = -15i64;
            core.push_raw_delta_at(dx, dy, t0 + f * 16 * MS);
            core.on_sim_sampled_at(t0 + f * 16 * MS);
            yaw += dx as f64 * true_gain_x;
            pitch += dy as f64 * true_gain_y;
            core.on_camera_world_to_view(f, &make_w2v(yaw, pitch));
        }

        assert_eq!(core.auto_calibration_locked(), (true, true));
        let (gx, gy) = core.effective_signed_gains();
        assert!(
            (gx - true_gain_x).abs() < 0.0003,
            "yaw auto-cal did not converge: got {gx:.6}, expected {true_gain_x:.6}"
        );
        assert!(
            (gy - true_gain_y).abs() < 0.0003,
            "pitch auto-cal did not converge with exact sign: got {gy:.6}, expected {true_gain_y:.6}"
        );

        // Hard camera cut (+60° yaw in 1 frame) must be ignored without poisoning converged gain!
        core.push_raw_delta_at(20, -15, t0 + 14 * 16 * MS);
        core.on_sim_sampled_at(t0 + 14 * 16 * MS);
        core.on_camera_world_to_view(14, &make_w2v(yaw + 60.0_f64.to_radians(), pitch));
        let (gx_after_cut, gy_after_cut) = core.effective_signed_gains();
        assert!((gx_after_cut - gx).abs() < 1e-6);
        assert!((gy_after_cut - gy).abs() < 1e-6);

        // Micro-jitter deadzone (< 0.03°) gently attenuates sub-pixel buzz while preserving normal turns.
        let tiny = 0.01_f64.to_radians();
        assert!(apply_micro_jitter_deadzone(tiny).abs() < tiny * 0.20);
        let normal = 0.5_f64.to_radians();
        assert!((apply_micro_jitter_deadzone(normal) - normal).abs() < 1e-9);
    }
}
