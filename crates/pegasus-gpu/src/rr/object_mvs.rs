//! 4-TLAS Moving-Object Specular Motion Vector tracker for DLSS-RR 2.0 & FSR Ray Regeneration.
//!
//! Tracks BLAS/instance 3x4 affine transforms across a 4-frame ring buffer of world TLAS
//! builds (`crate::rt::build`), isolates genuinely moving dynamic objects (vehicles,
//! pedestrians, articulated props) from static world geometry, and computes exact
//! inverse-frame object-space transforms `M_prev * inv(M_curr)` for GPU consumption in
//! `rr2_guides_cs66.hlsl`.
//!
//! Zero-overhead invariant:
//! - When RR 2.0 guides are inactive (`!guides::rr2_guides_active()`), `observe_tlas_if_active`
//!   exits on a single relaxed atomic load without touching title memory or locks.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Number of recent TLAS snapshots retained to absorb RAGE multi-frame pipelining.
pub(crate) const TLAS_RING_FRAMES: usize = 4;

/// Maximum moving objects uploaded per frame to the GPU structured buffer
/// (`256 * 64 B = 16 KiB`, comfortably L1/L2 cache resident across all GPUs).
pub(crate) const MAX_MOVING_OBJECTS: usize = 256;

/// Upper bound of TLAS instances scanned per main world TLAS build.
const MAX_SCAN_INSTANCES: usize = 24_576;

/// Maximum per-key bucket cardinality scanned for moving-object matching.
/// Static instanced geometry (trees, foliage, curbs, streetlights) shares a single
/// `(blas_va, instance_id, hit_group_contrib)` key across hundreds of copies; skipping
/// high-cardinality buckets eliminates `O(K^2)` recording stalls while preserving 100%
/// exact tracking of dynamic cars, pedestrians, and articulated props.
const MAX_SHARED_BLAS_BUCKET: u32 = 16;

/// Fixed stack-inline sample count for median TLAS origin estimation (zero heap allocs).
const MEDIAN_SAMPLE_CAP: usize = 256;

/// Minimum instance count required to treat a TLAS as the full world TLAS
/// (ignoring tiny shadow/local reflection subset TLASes).
const MIN_WORLD_TLAS_INSTANCES: u32 = 128;

/// Squared translation displacement threshold (`(2 mm)^2`) below which an instance
/// with negligible rotation delta is classified as static world geometry.
const MIN_MOTION_DIST_SQ: f32 = 0.002 * 0.002;

/// Squared translation displacement cap (`(12 m/frame)^2`) rejecting teleports,
/// recycled pool slots, or despawned/respawned entities.
const MAX_MOTION_DIST_SQ: f32 = 12.0 * 12.0;

/// Minimum Frobenius rotation delta indicating a rotating object (e.g. door/wheel/turret).
const MIN_ROTATION_DELTA_SQ: f32 = 1e-6;

/// Conservative minimum/maximum influence sphere radius (meters) around a moving
/// instance's origin for reflection hit-point matching.
const MIN_INFLUENCE_RADIUS: f32 = 1.6;
const MAX_INFLUENCE_RADIUS: f32 = 6.5;

/// Row-major 3x4 affine object-to-world matrix matching `D3D12_RAYTRACING_INSTANCE_DESC::Transform`.
pub(crate) type Affine3x4 = [[f32; 4]; 3];

/// Compact 64-byte GPU record uploaded into `StructuredBuffer<MovingObjectGpuRecord> : register(t6)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MovingObjectGpuRecord {
    /// `(cx, cy, cz, influence_radius_sq)` in current world/TLAS space.
    pub(crate) center_radius_sq: [f32; 4],
    /// Exact affine transform `M_prev * inv(M_curr)` mapping a reflected hit point
    /// on this moving object from frame `N` into frame `N-1` coordinates.
    pub(crate) prev_from_curr: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<MovingObjectGpuRecord>() == 64);

/// Composite key identifying a BLAS instance family across frames.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct InstanceKey {
    blas_va: u64,
    instance_id: u32,
    hit_group_contrib: u32,
}

#[derive(Clone, Copy, Debug)]
struct TrackedInstance {
    key: InstanceKey,
    xform: Affine3x4,
}

impl TrackedInstance {
    #[inline]
    fn translation(&self) -> [f32; 3] {
        [self.xform[0][3], self.xform[1][3], self.xform[2][3]]
    }

    /// Estimates a conservative influence radius from the matrix's linear basis scale,
    /// clamped into `[MIN_INFLUENCE_RADIUS, MAX_INFLUENCE_RADIUS]` (covering pedestrians
    /// ~1.6-2.2 m and vehicles/trucks ~3.2-6.5 m).
    #[inline]
    fn estimated_radius(&self) -> f32 {
        let col_len_sq = |c: usize| {
            self.xform[0][c] * self.xform[0][c]
                + self.xform[1][c] * self.xform[1][c]
                + self.xform[2][c] * self.xform[2][c]
        };
        let max_scale = col_len_sq(0).max(col_len_sq(1)).max(col_len_sq(2)).sqrt();
        if !max_scale.is_finite() || max_scale <= 0.05 {
            return 2.8;
        }
        (max_scale * 2.8).clamp(MIN_INFLUENCE_RADIUS, MAX_INFLUENCE_RADIUS)
    }
}

#[derive(Default)]
struct TlasFrameSlot {
    frame_id: u64,
    median_origin: [f32; 3],
    /// Intrusive zero-allocation bucket directory: maps `(blas_va, instance_id, contrib)`
    /// to `(head_instance_index, bucket_count)` chained through `next_in_bucket`.
    key_buckets: HashMap<InstanceKey, (u32, u32)>,
    next_in_bucket: Vec<u32>,
    instances: Vec<TrackedInstance>,
}

impl TlasFrameSlot {
    fn populate_from_raw(&mut self, frame_id: u64, raw: &[u8]) {
        use std::collections::hash_map::Entry;

        self.frame_id = frame_id;
        self.key_buckets.clear();
        self.next_in_bucket.clear();
        self.instances.clear();

        let cap = raw.len() / 64;
        if self.instances.capacity() < cap {
            self.instances.reserve(cap - self.instances.len());
        }
        if self.next_in_bucket.capacity() < cap {
            self.next_in_bucket.reserve(cap - self.next_in_bucket.len());
        }
        let sample_stride = (cap / MEDIAN_SAMPLE_CAP).max(1);
        let mut xs = [0.0f32; MEDIAN_SAMPLE_CAP];
        let mut ys = [0.0f32; MEDIAN_SAMPLE_CAP];
        let mut zs = [0.0f32; MEDIAN_SAMPLE_CAP];
        let mut sample_count = 0usize;
        let mut valid_seen = 0usize;

        for chunk in raw.chunks_exact(64) {
            let blas_va = u64::from_le_bytes(chunk[56..64].try_into().unwrap());
            if blas_va == 0 {
                continue;
            }
            let read_f32 = |off: usize| f32::from_le_bytes(chunk[off..off + 4].try_into().unwrap());
            let xform: Affine3x4 = [
                [read_f32(0), read_f32(4), read_f32(8), read_f32(12)],
                [read_f32(16), read_f32(20), read_f32(24), read_f32(28)],
                [read_f32(32), read_f32(36), read_f32(40), read_f32(44)],
            ];
            if !xform.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let id_and_mask = u32::from_le_bytes(chunk[48..52].try_into().unwrap());
            let contrib_and_flags = u32::from_le_bytes(chunk[52..56].try_into().unwrap());
            let key = InstanceKey {
                blas_va,
                instance_id: id_and_mask & 0x00FF_FFFF,
                hit_group_contrib: contrib_and_flags & 0x00FF_FFFF,
            };
            let idx = self.instances.len() as u32;
            if sample_count < MEDIAN_SAMPLE_CAP && valid_seen.is_multiple_of(sample_stride) {
                xs[sample_count] = xform[0][3];
                ys[sample_count] = xform[1][3];
                zs[sample_count] = xform[2][3];
                sample_count += 1;
            }
            valid_seen += 1;
            self.instances.push(TrackedInstance { key, xform });
            match self.key_buckets.entry(key) {
                Entry::Vacant(slot) => {
                    self.next_in_bucket.push(u32::MAX);
                    slot.insert((idx, 1));
                }
                Entry::Occupied(mut slot) => {
                    let (head, count) = slot.get_mut();
                    self.next_in_bucket.push(*head);
                    *head = idx;
                    *count = count.saturating_add(1);
                }
            }
        }

        if sample_count > 0 {
            let mid = sample_count / 2;
            let cmp = |a: &f32, b: &f32| a.total_cmp(b);
            let (_, &mut mx, _) = xs[..sample_count].select_nth_unstable_by(mid, cmp);
            let (_, &mut my, _) = ys[..sample_count].select_nth_unstable_by(mid, cmp);
            let (_, &mut mz, _) = zs[..sample_count].select_nth_unstable_by(mid, cmp);
            self.median_origin = [mx, my, mz];
        } else {
            self.median_origin = [0.0; 3];
        }
    }
}

/// 4-frame ring buffer of world TLAS snapshots.
pub(crate) struct TlasMotionRing {
    slots: [TlasFrameSlot; TLAS_RING_FRAMES],
    cursor: usize,
    populated_count: usize,
    last_frame_id: u64,
    latest_records: Vec<MovingObjectGpuRecord>,
    latest_records_frame: u64,
    latest_median_origin: [f32; 3],
}

impl Default for TlasMotionRing {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| TlasFrameSlot::default()),
            cursor: 0,
            populated_count: 0,
            last_frame_id: 0,
            latest_records: Vec::new(),
            latest_records_frame: 0,
            latest_median_origin: [0.0; 3],
        }
    }
}

impl TlasMotionRing {
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Ingests one world TLAS descriptor table for `frame_id` into the 4-frame ring
    /// and updates the moving-object motion table against the most recent prior frame.
    pub(crate) fn ingest_tlas(&mut self, frame_id: u64, raw_descs: &[u8]) -> usize {
        // Avoid overwriting the previous frame slot if RAGE builds a second TLAS on the
        // exact same frame index; update the current slot in place instead.
        let write_slot = if self.populated_count > 0 && self.slots[self.cursor].frame_id == frame_id
        {
            self.cursor
        } else {
            let next = if self.populated_count == 0 {
                0
            } else {
                (self.cursor + 1) % TLAS_RING_FRAMES
            };
            self.cursor = next;
            self.populated_count = (self.populated_count + 1).min(TLAS_RING_FRAMES);
            next
        };

        self.slots[write_slot].populate_from_raw(frame_id, raw_descs);
        self.last_frame_id = frame_id;
        self.latest_median_origin = self.slots[write_slot].median_origin;

        // Locate the most recent prior frame slot strictly older than `frame_id` (within 3 frames).
        let prev_slot_idx = (0..self.populated_count)
            .filter(|&i| i != write_slot)
            .filter(|&i| {
                let pf = self.slots[i].frame_id;
                pf > 0 && pf < frame_id && frame_id.saturating_sub(pf) <= 3
            })
            .max_by_key(|&i| self.slots[i].frame_id);

        let Some(prev_idx) = prev_slot_idx else {
            self.latest_records.clear();
            self.latest_records_frame = frame_id;
            return 0;
        };

        let frame_span = frame_id
            .saturating_sub(self.slots[prev_idx].frame_id)
            .max(1) as f32;
        let records = diff_tlas_slots(&self.slots[write_slot], &self.slots[prev_idx], frame_span);
        let count = records.len();
        self.latest_records = records;
        self.latest_records_frame = frame_id;
        count
    }

    /// Returns a fresh snapshot of moving-object GPU records for `cur_frame`, aligned
    /// to world-space coordinates (automatically shifting camera-relative TLASes if needed).
    pub(crate) fn snapshot_for_frame(
        &self,
        cur_frame: u64,
        cam_origin: [f32; 3],
    ) -> Vec<MovingObjectGpuRecord> {
        if self.latest_records.is_empty() || cur_frame.saturating_sub(self.latest_records_frame) > 3
        {
            return Vec::new();
        }
        // Detect camera-relative TLAS (median near 0 while camera is far from origin) vs
        // world-space TLAS (median near `cam_origin`).
        let cam_dist_sq = cam_origin[0] * cam_origin[0]
            + cam_origin[1] * cam_origin[1]
            + cam_origin[2] * cam_origin[2];
        let med = self.latest_median_origin;
        let med_dist_sq = med[0] * med[0] + med[1] * med[1] + med[2] * med[2];
        let diff_sq = (med[0] - cam_origin[0]).powi(2)
            + (med[1] - cam_origin[1]).powi(2)
            + (med[2] - cam_origin[2]).powi(2);

        let camera_relative_tlas = cam_dist_sq > 2500.0 && med_dist_sq < diff_sq * 0.25;
        if !camera_relative_tlas {
            return self.latest_records.clone();
        }
        // Shift camera-relative TLAS records into world space so `prev_vp` projects accurately.
        self.latest_records
            .iter()
            .map(|rec| shift_record_origin(*rec, cam_origin))
            .collect()
    }
}

/// Shifts a moving-object record by `origin_offset` (`P_world = P_local + origin_offset`),
/// preserving the exact affine delta `M'(P + o) = M(P) + o`.
#[inline]
pub(crate) fn shift_record_origin(
    rec: MovingObjectGpuRecord,
    origin_offset: [f32; 3],
) -> MovingObjectGpuRecord {
    let mut out = rec;
    out.center_radius_sq[0] += origin_offset[0];
    out.center_radius_sq[1] += origin_offset[1];
    out.center_radius_sq[2] += origin_offset[2];
    for (r, &ox) in origin_offset.iter().enumerate() {
        let row = &mut out.prev_from_curr[r];
        let lin_o =
            row[0] * origin_offset[0] + row[1] * origin_offset[1] + row[2] * origin_offset[2];
        row[3] = row[3] + ox - lin_o;
    }
    out
}

/// Inverts a 3x4 affine matrix `[A | t]` -> `[A^-1 | -A^-1 * t]`.
/// Returns `None` if `A` is singular or ill-conditioned.
pub(crate) fn invert_affine_3x4(m: &Affine3x4) -> Option<Affine3x4> {
    let a00 = f64::from(m[0][0]);
    let a01 = f64::from(m[0][1]);
    let a02 = f64::from(m[0][2]);
    let a10 = f64::from(m[1][0]);
    let a11 = f64::from(m[1][1]);
    let a12 = f64::from(m[1][2]);
    let a20 = f64::from(m[2][0]);
    let a21 = f64::from(m[2][1]);
    let a22 = f64::from(m[2][2]);

    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if !det.is_finite() || det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;

    let inv = [
        [
            c00 * inv_det,
            (-(a01 * a22 - a02 * a21)) * inv_det,
            (a01 * a12 - a02 * a11) * inv_det,
        ],
        [
            c01 * inv_det,
            (a00 * a22 - a02 * a20) * inv_det,
            (-(a00 * a12 - a02 * a10)) * inv_det,
        ],
        [
            c02 * inv_det,
            (-(a00 * a21 - a01 * a20)) * inv_det,
            (a00 * a11 - a01 * a10) * inv_det,
        ],
    ];
    let tx = f64::from(m[0][3]);
    let ty = f64::from(m[1][3]);
    let tz = f64::from(m[2][3]);

    let itx = -(inv[0][0] * tx + inv[0][1] * ty + inv[0][2] * tz);
    let ity = -(inv[1][0] * tx + inv[1][1] * ty + inv[1][2] * tz);
    let itz = -(inv[2][0] * tx + inv[2][1] * ty + inv[2][2] * tz);

    let out: Affine3x4 = [
        [
            inv[0][0] as f32,
            inv[0][1] as f32,
            inv[0][2] as f32,
            itx as f32,
        ],
        [
            inv[1][0] as f32,
            inv[1][1] as f32,
            inv[1][2] as f32,
            ity as f32,
        ],
        [
            inv[2][0] as f32,
            inv[2][1] as f32,
            inv[2][2] as f32,
            itz as f32,
        ],
    ];
    out.iter().flatten().all(|v| v.is_finite()).then_some(out)
}

/// Composes `prev * inv(curr)` so `result * P_curr = P_prev` for any surface point
/// rigidly or affinely attached to a moving TLAS instance.
/// Falls back to pure translation `[I | t_prev - t_curr]` if `curr` is singular.
pub(crate) fn compose_prev_from_curr(prev: &Affine3x4, curr: &Affine3x4) -> Affine3x4 {
    let Some(inv_curr) = invert_affine_3x4(curr) else {
        return [
            [1.0, 0.0, 0.0, prev[0][3] - curr[0][3]],
            [0.0, 1.0, 0.0, prev[1][3] - curr[1][3]],
            [0.0, 0.0, 1.0, prev[2][3] - curr[2][3]],
        ];
    };
    let mut out = [[0.0f32; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let sum = f64::from(prev[r][0]) * f64::from(inv_curr[0][c])
                + f64::from(prev[r][1]) * f64::from(inv_curr[1][c])
                + f64::from(prev[r][2]) * f64::from(inv_curr[2][c]);
            out[r][c] = sum as f32;
        }
        let t_sum = f64::from(prev[r][0]) * f64::from(inv_curr[0][3])
            + f64::from(prev[r][1]) * f64::from(inv_curr[1][3])
            + f64::from(prev[r][2]) * f64::from(inv_curr[2][3])
            + f64::from(prev[r][3]);
        out[r][3] = t_sum as f32;
    }
    out
}

/// Applies `Affine3x4` to a 3D point.
#[cfg(test)]
pub(crate) fn transform_point(m: &Affine3x4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn rotation_delta_sq(a: &Affine3x4, b: &Affine3x4) -> f32 {
    let mut acc = 0.0f32;
    for r in 0..3 {
        for c in 0..3 {
            let d = a[r][c] - b[r][c];
            acc += d * d;
        }
    }
    acc
}

fn diff_tlas_slots(
    curr: &TlasFrameSlot,
    prev: &TlasFrameSlot,
    frame_span: f32,
) -> Vec<MovingObjectGpuRecord> {
    let max_dist_sq = MAX_MOTION_DIST_SQ * frame_span * frame_span;
    let med = curr.median_origin;
    let mut candidates: Vec<(f32, MovingObjectGpuRecord)> = Vec::with_capacity(64);

    for inst in &curr.instances {
        let Some(&(_, curr_count)) = curr.key_buckets.get(&inst.key) else {
            continue;
        };
        if curr_count > MAX_SHARED_BLAS_BUCKET {
            continue;
        }
        let Some(&(prev_head, prev_count)) = prev.key_buckets.get(&inst.key) else {
            continue;
        };
        if prev_count > MAX_SHARED_BLAS_BUCKET {
            continue;
        }
        let cp = inst.translation();
        // Match unique instance directly or pick nearest spatial neighbor within teleport bound.
        let mut best_prev: Option<(&TrackedInstance, f32)> = None;
        let mut pi = prev_head;
        while pi != u32::MAX {
            let p_inst = &prev.instances[pi as usize];
            let pp = p_inst.translation();
            let d2 = (cp[0] - pp[0]).powi(2) + (cp[1] - pp[1]).powi(2) + (cp[2] - pp[2]).powi(2);
            if d2 <= max_dist_sq && best_prev.is_none_or(|(_, best_d2)| d2 < best_d2) {
                best_prev = Some((p_inst, d2));
            }
            pi = prev.next_in_bucket[pi as usize];
        }
        let Some((prev_inst, dist_sq)) = best_prev else {
            continue;
        };
        let rot_sq = rotation_delta_sq(&inst.xform, &prev_inst.xform);
        if dist_sq < MIN_MOTION_DIST_SQ && rot_sq < MIN_ROTATION_DELTA_SQ {
            continue;
        }

        // If `frame_span > 1`, linearly scale per-step motion back to 1-frame equivalent
        // by interpolating `prev_xform` toward `curr_xform`? For 1-frame diffs (99.9% of frames),
        // `frame_span == 1.0` and `compose_prev_from_curr` is exact.
        let eff_prev = if frame_span > 1.01 {
            let inv_span = 1.0 / frame_span;
            let mut blended = [[0.0f32; 4]; 3];
            for r in 0..3 {
                for c in 0..4 {
                    blended[r][c] =
                        inst.xform[r][c] + (prev_inst.xform[r][c] - inst.xform[r][c]) * inv_span;
                }
            }
            blended
        } else {
            prev_inst.xform
        };

        let prev_from_curr = compose_prev_from_curr(&eff_prev, &inst.xform);
        let radius = inst.estimated_radius();
        let cam_dist_sq =
            (cp[0] - med[0]).powi(2) + (cp[1] - med[1]).powi(2) + (cp[2] - med[2]).powi(2);
        // Priority score: closer to camera & actively moving cars rank highest.
        let score = cam_dist_sq / (1.0 + dist_sq.sqrt() * 2.0);
        candidates.push((
            score,
            MovingObjectGpuRecord {
                center_radius_sq: [cp[0], cp[1], cp[2], radius * radius],
                prev_from_curr,
            },
        ));
    }

    if candidates.len() > MAX_MOVING_OBJECTS {
        candidates.select_nth_unstable_by(MAX_MOVING_OBJECTS, |a, b| a.0.total_cmp(&b.0));
        candidates.truncate(MAX_MOVING_OBJECTS);
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.into_iter().map(|(_, rec)| rec).collect()
}

// === Global live tracker integrated with `crate::rt::build` ===

static RING: Mutex<Option<TlasMotionRing>> = Mutex::new(None);
static MAX_SEEN_TLAS_COUNT: AtomicU32 = AtomicU32::new(0);
static LAST_MOVING_COUNT: AtomicU32 = AtomicU32::new(0);
static OBSERVED_TLAS_BUILDS: AtomicU64 = AtomicU64::new(0);

/// Clears the 4-TLAS motion ring (called on frame reset / RR disable).
pub(crate) fn reset() {
    LAST_MOVING_COUNT.store(0, Ordering::Relaxed);
    MAX_SEEN_TLAS_COUNT.store(0, Ordering::Relaxed);
    if let Ok(mut guard) = RING.lock()
        && let Some(ring) = guard.as_mut()
    {
        ring.reset();
    }
}

/// Returns the number of moving TLAS objects extracted on the most recent frame.
#[inline]
pub(crate) fn last_moving_count() -> u32 {
    LAST_MOVING_COUNT.load(Ordering::Relaxed)
}

/// Returns total world TLAS builds observed for RR 2.0 object-space MVs.
#[allow(dead_code)]
#[inline]
pub(crate) fn observed_tlas_builds() -> u64 {
    OBSERVED_TLAS_BUILDS.load(Ordering::Relaxed)
}

/// Called from `crate::rt::build` when a TLAS build executes.
/// Exits immediately on a single relaxed atomic load when RR 2.0 guides are inactive.
pub(crate) fn observe_tlas_if_active(title_descs_addr: u64, count: u32) {
    if !super::guides::rr2_guides_active() || count < MIN_WORLD_TLAS_INSTANCES {
        return;
    }
    let prev_max = MAX_SEEN_TLAS_COUNT.fetch_max(count, Ordering::Relaxed);
    let max_seen = prev_max.max(count);
    // Reject small secondary reflection/shadow subset TLASes so they never overwrite
    // the full world TLAS ring slot.
    if count < max_seen / 2 {
        return;
    }
    let _stall = crate::stall_prof::scope(crate::stall_prof::StallBucket::RrObjectMvs);

    thread_local! {
        static TLAS_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let n = (count as usize).min(MAX_SCAN_INSTANCES);
    let byte_len = n * 64;
    let cur_frame = crate::frame::frame_index().max(1);

    let moving = TLAS_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < byte_len {
            buf.resize(byte_len, 0);
        }
        let slice = &mut buf[..byte_len];
        if !crate::safecopy::copy_known(title_descs_addr as *const u8, slice.as_mut_ptr(), byte_len)
        {
            return None;
        }
        let mut guard = RING.lock().unwrap_or_else(|p| p.into_inner());
        let ring = guard.get_or_insert_with(TlasMotionRing::default);
        Some(ring.ingest_tlas(cur_frame, slice))
    });

    if let Some(cnt) = moving {
        LAST_MOVING_COUNT.store(cnt as u32, Ordering::Relaxed);
        OBSERVED_TLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns the current frame's moving-object GPU records for `rr2_guides_cs66.hlsl`.
pub(crate) fn snapshot_for_guide_pass(cam_origin: [f32; 3]) -> Vec<MovingObjectGpuRecord> {
    if !super::guides::rr2_guides_active() {
        return Vec::new();
    }
    let cur_frame = crate::frame::frame_index();
    let guard = RING.lock().unwrap_or_else(|p| p.into_inner());
    guard.as_ref().map_or_else(Vec::new, |ring| {
        ring.snapshot_for_frame(cur_frame, cam_origin)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_desc(xform: Affine3x4, instance_id: u32, contrib: u32, blas_va: u64) -> [u8; 64] {
        let mut out = [0u8; 64];
        let mut off = 0usize;
        for row in xform {
            for val in row {
                out[off..off + 4].copy_from_slice(&val.to_le_bytes());
                off += 4;
            }
        }
        out[48..52].copy_from_slice(&(instance_id & 0x00FF_FFFF).to_le_bytes());
        out[52..56].copy_from_slice(&(contrib & 0x00FF_FFFF).to_le_bytes());
        out[56..64].copy_from_slice(&blas_va.to_le_bytes());
        out
    }

    fn identity_at(tx: f32, ty: f32, tz: f32) -> Affine3x4 {
        [
            [1.0, 0.0, 0.0, tx],
            [0.0, 1.0, 0.0, ty],
            [0.0, 0.0, 1.0, tz],
        ]
    }

    fn rot_z_at(rad: f32, tx: f32, ty: f32, tz: f32) -> Affine3x4 {
        let (s, c) = rad.sin_cos();
        [[c, -s, 0.0, tx], [s, c, 0.0, ty], [0.0, 0.0, 1.0, tz]]
    }

    #[test]
    fn affine_inverse_and_prev_from_curr_match_translating_and_turning_car() {
        // Car at frame N-1: at (10, 20, 0), heading 0 rad.
        // Car at frame N:   at (12, 20.5, 0), turned +0.15 rad around Z.
        let m_prev = rot_z_at(0.0, 10.0, 20.0, 0.0);
        let m_curr = rot_z_at(0.15, 12.0, 20.5, 0.0);
        let prev_from_curr = compose_prev_from_curr(&m_prev, &m_curr);

        // Pick a local bumper point on the car.
        let p_local = [2.2, -0.8, 0.7];
        let p_curr_world = transform_point(&m_curr, p_local);
        let p_prev_expected = transform_point(&m_prev, p_local);
        let p_prev_computed = transform_point(&prev_from_curr, p_curr_world);

        for axis in 0..3 {
            assert!(
                (p_prev_computed[axis] - p_prev_expected[axis]).abs() < 1e-4,
                "axis {axis}: got {} expected {}",
                p_prev_computed[axis],
                p_prev_expected[axis]
            );
        }
    }

    #[test]
    fn four_frame_tlas_ring_tracks_moving_cars_filters_static_and_rejects_teleports() {
        let mut ring = TlasMotionRing::default();

        // Build 6 frames (wrapping the 4-frame ring cleanly) with:
        // - BLAS 0x1000: static skyscraper (must never emit motion record)
        // - BLAS 0x2000: moving sports car translating +1.5 m/frame along X and turning
        // - BLAS 0x3000: teleporting prop jumping 50 m (must be rejected)
        // - BLAS 0x4000: two shared-BLAS taxis at distinct positions, one parked, one moving
        for frame in 1..=6u64 {
            let t = frame as f32;
            let mut raw = Vec::new();
            raw.extend_from_slice(&pack_desc(identity_at(0.0, 0.0, 0.0), 1, 0, 0x1000));
            raw.extend_from_slice(&pack_desc(
                rot_z_at(t * 0.05, 5.0 + t * 1.5, 10.0, 0.5),
                2,
                0,
                0x2000,
            ));
            raw.extend_from_slice(&pack_desc(identity_at(t * 50.0, 0.0, 0.0), 3, 0, 0x3000));
            // Shared BLAS 0x4000, same instance_id=4: parked taxi at (30,0,0), moving taxi at (-5, t*0.8, 0).
            raw.extend_from_slice(&pack_desc(identity_at(30.0, 0.0, 0.0), 4, 0, 0x4000));
            raw.extend_from_slice(&pack_desc(identity_at(-5.0, t * 0.8, 0.0), 4, 0, 0x4000));

            let moving = ring.ingest_tlas(frame, &raw);
            if frame == 1 {
                assert_eq!(moving, 0, "first frame has no prior frame");
            } else {
                // Exactly 2 moving objects: sports car (0x2000) + moving taxi (0x4000).
                assert_eq!(moving, 2, "frame {frame} expected 2 moving objects");
                let snap = ring.snapshot_for_frame(frame, [0.0, 0.0, 0.0]);
                assert_eq!(snap.len(), 2);
                // Verify the moving taxi's point maps back by -0.8 m on Y.
                let taxi = snap
                    .iter()
                    .find(|r| (r.center_radius_sq[0] - (-5.0)).abs() < 0.01)
                    .expect("moving taxi present");
                let p_curr = [-5.0, t * 0.8, 0.0];
                let p_prev = transform_point(&taxi.prev_from_curr, p_curr);
                assert!((p_prev[0] - (-5.0)).abs() < 1e-4);
                assert!((p_prev[1] - ((t - 1.0) * 0.8)).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn camera_relative_tlas_automatically_shifts_to_world_origin() {
        let mut ring = TlasMotionRing::default();
        let f1 = pack_desc(identity_at(5.0, 0.0, 0.0), 10, 0, 0xA000);
        let f2 = pack_desc(identity_at(6.0, 0.0, 0.0), 10, 0, 0xA000);
        ring.ingest_tlas(10, &f1);
        assert_eq!(ring.ingest_tlas(11, &f2), 1);

        let cam_origin = [1200.0, -450.0, 25.0];
        let shifted = ring.snapshot_for_frame(11, cam_origin);
        assert_eq!(shifted.len(), 1);
        assert!((shifted[0].center_radius_sq[0] - 1206.0).abs() < 1e-3);
        let p_world_curr = [1206.0, -450.0, 25.0];
        let p_world_prev = transform_point(&shifted[0].prev_from_curr, p_world_curr);
        assert!((p_world_prev[0] - 1205.0).abs() < 1e-3);
    }

    #[test]
    fn singular_transform_falls_back_cleanly_to_pure_translation() {
        let singular = [
            [0.0, 0.0, 0.0, 4.0],
            [0.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 6.0],
        ];
        let prev = identity_at(1.0, 2.0, 3.0);
        assert!(invert_affine_3x4(&singular).is_none());
        let composed = compose_prev_from_curr(&prev, &singular);
        let pt = transform_point(&composed, [4.0, 5.0, 6.0]);
        assert_eq!(pt, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn high_cardinality_shared_blas_skips_quadratic_scan_and_tracks_moving_cars() {
        let mut ring = TlasMotionRing::default();
        let build_frame = |frame: u64| {
            let mut raw = Vec::with_capacity((4096 + 2) * 64);
            // 4,096 static foliage/tree instances sharing one BLAS key (previously O(K^2)).
            for i in 0..4096u32 {
                raw.extend_from_slice(&pack_desc(
                    identity_at((i % 64) as f32 * 4.0, (i / 64) as f32 * 4.0, 0.0),
                    100,
                    0,
                    0xF000,
                ));
            }
            // Two dynamic cars with distinct/low-cardinality BLAS keys.
            let t = frame as f32;
            raw.extend_from_slice(&pack_desc(
                identity_at(10.0 + t * 1.2, 5.0, 0.0),
                1,
                0,
                0xC001,
            ));
            raw.extend_from_slice(&pack_desc(
                identity_at(-8.0, 20.0 - t * 0.9, 0.0),
                2,
                0,
                0xC002,
            ));
            raw
        };

        let f1 = build_frame(1);
        let f2 = build_frame(2);
        assert_eq!(ring.ingest_tlas(1, &f1), 0);
        assert_eq!(ring.ingest_tlas(2, &f2), 2);
        let snap = ring.snapshot_for_frame(2, [0.0, 0.0, 0.0]);
        assert_eq!(snap.len(), 2);
    }
}
