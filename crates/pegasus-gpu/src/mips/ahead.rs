//! Phase 4C `ahead`: bounded [`TexturePlan`]-keyed background pool pre-creating
//! unwritten state-1 streamed textures off the render thread.
//!
//! # Zero Stale-Pointer Guarantee
//! Every pooled resource is keyed strictly by immutable D3D12 resource shape +
//! format + mip count + initial state ([`TexturePlan`]), NEVER by title slot
//! address, handle ID, or resource pointer.
//!
//! # Multi-Hardware Memory Bounds
//! Respects active VRAM budget and `resident::vram_pressure()`:
//! - `AnvilSim 8 GB` (`< 10 GiB` / `low_vram`): `16 MiB` Normal, `4 MiB` SoftCapped, `0` on Downgrade/Emergency
//! - `10–19 GiB` GPUs: `32 MiB` Normal, `16 MiB` SoftCapped, `0` on Downgrade/Emergency
//! - `>= 20 GiB` GPUs: `64 MiB` Normal, `32 MiB` SoftCapped, `0` on Downgrade/Emergency
//! - Diagnostic opt-out: `PEGASUS_AHEAD_POOL=0` (or `off`/`false`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATES, ID3D12Resource,
};

use crate::resident::Pressure;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
/// Maximum cached copies of any single `TexturePlan` shape.
pub(crate) const MAX_PER_PLAN: usize = 4;
/// Maximum pending background pre-creation requests queued simultaneously.
const MAX_PENDING_PRECREATES: usize = 32;

/// Diagnostic opt-out parser for `PEGASUS_AHEAD_POOL` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether the background `ahead` state-1 texture pool is enabled.
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_AHEAD_POOL").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "mips/ahead: TexturePlan-keyed state-1 pre-creation pool policy"
        );
        on
    })
}

/// Computes the strict VRAM byte cap for pre-created unwritten state-1 textures
/// across all PC GPU tiers (`8 GB` AnvilSim -> `16 MiB`, `12–16 GB` -> `32 MiB`,
/// `>= 20 GB` -> `64 MiB`), draining immediately to `0` under VRAM downgrade/emergency.
#[inline]
pub(crate) const fn pool_cap_for(
    dedicated_vram: u64,
    low_vram: bool,
    vram_pressure: Pressure,
) -> u64 {
    match vram_pressure {
        Pressure::PriorityDowngrade | Pressure::EmergencyEvict => 0,
        Pressure::SoftCapped => {
            if low_vram || (dedicated_vram != 0 && dedicated_vram < 10 * GIB) {
                4 * MIB
            } else if dedicated_vram != 0 && dedicated_vram < 20 * GIB {
                16 * MIB
            } else {
                32 * MIB
            }
        }
        Pressure::Normal => {
            if low_vram || (dedicated_vram != 0 && dedicated_vram < 10 * GIB) {
                16 * MIB
            } else if dedicated_vram != 0 && dedicated_vram < 20 * GIB {
                32 * MIB
            } else {
                64 * MIB
            }
        }
    }
}

/// Pure shape/format/mip/state key with zero pointers or slot addresses.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct TexturePlan {
    pub(crate) dimension: i32,
    pub(crate) alignment: u64,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) depth_or_array: u16,
    pub(crate) mip_levels: u16,
    pub(crate) format: i32,
    pub(crate) sample_count: u32,
    pub(crate) sample_quality: u32,
    pub(crate) layout: i32,
    pub(crate) flags: i32,
    pub(crate) initial_state: i32,
}

impl TexturePlan {
    /// Extracts a [`TexturePlan`] if `desc` + `initial_state` describe an
    /// eligible unwritten state-1 streamed texture (plain 2D/3D, non-MSAA,
    /// `FLAGS == NONE`, `COPY_DEST` or `COMMON`).
    pub(crate) fn from_eligible_desc(
        desc: &D3D12_RESOURCE_DESC,
        initial_state: D3D12_RESOURCE_STATES,
    ) -> Option<Self> {
        let valid_dim = matches!(
            desc.Dimension,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D | D3D12_RESOURCE_DIMENSION_TEXTURE3D
        );
        let valid_state = matches!(
            initial_state,
            D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_COMMON
        );
        if !valid_dim
            || !valid_state
            || desc.Flags != D3D12_RESOURCE_FLAG_NONE
            || desc.SampleDesc.Count != 1
            || desc.Width < 16
            || desc.Height < 16
            || desc.MipLevels == 0
        {
            return None;
        }
        Some(Self {
            dimension: desc.Dimension.0,
            alignment: desc.Alignment,
            width: desc.Width,
            height: desc.Height,
            depth_or_array: desc.DepthOrArraySize,
            mip_levels: desc.MipLevels,
            format: desc.Format.0,
            sample_count: desc.SampleDesc.Count,
            sample_quality: desc.SampleDesc.Quality,
            layout: desc.Layout.0,
            flags: desc.Flags.0,
            initial_state: initial_state.0,
        })
    }

    /// Reconstructs the exact `D3D12_RESOURCE_DESC` + initial state for background creation.
    pub(crate) fn to_d3d_desc(self) -> (D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES) {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DIMENSION, D3D12_RESOURCE_FLAGS, D3D12_TEXTURE_LAYOUT,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION(self.dimension),
            Alignment: self.alignment,
            Width: self.width,
            Height: self.height,
            DepthOrArraySize: self.depth_or_array,
            MipLevels: self.mip_levels,
            Format: DXGI_FORMAT(self.format),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: self.sample_count,
                Quality: self.sample_quality,
            },
            Layout: D3D12_TEXTURE_LAYOUT(self.layout),
            Flags: D3D12_RESOURCE_FLAGS(self.flags),
        };
        (desc, D3D12_RESOURCE_STATES(self.initial_state))
    }
}

/// Cumulative telemetry snapshot for the `ahead` pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AheadPoolStats {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) pushed: u64,
    pub(crate) evicted: u64,
    pub(crate) rejected_oversize: u64,
    pub(crate) live_count: usize,
    pub(crate) live_bytes: u64,
}

struct PooledEntry<R> {
    resource: R,
    bytes: u64,
    seq: u64,
}

/// Pure, bounded [`TexturePlan`]-keyed LRU pool parameterized on resource type `R`.
pub(crate) struct AheadTexturePool<R> {
    buckets: HashMap<TexturePlan, VecDeque<PooledEntry<R>>>,
    /// Insertion-order index `(seq, plan)` for O(1)-amortized oldest-first eviction.
    lru: BTreeMap<u64, TexturePlan>,
    total_bytes: u64,
    total_count: usize,
    next_seq: u64,
    hits: u64,
    misses: u64,
    pushed: u64,
    evicted: u64,
    rejected_oversize: u64,
}

impl<R> Default for AheadTexturePool<R> {
    fn default() -> Self {
        Self {
            buckets: HashMap::new(),
            lru: BTreeMap::new(),
            total_bytes: 0,
            total_count: 0,
            next_seq: 0,
            hits: 0,
            misses: 0,
            pushed: 0,
            evicted: 0,
            rejected_oversize: 0,
        }
    }
}

impl<R> AheadTexturePool<R> {
    /// Pops a pre-created unwritten texture matching `plan`, or `None` on miss.
    /// Removes the popped sequence key from `lru` immediately so `lru.len() == total_count`
    /// holds under unbounded steady-state traffic with zero tombstones.
    pub(crate) fn pop(&mut self, plan: &TexturePlan) -> Option<(R, u64)> {
        let bucket = self.buckets.get_mut(plan)?;
        let entry = bucket.pop_front()?;
        if bucket.is_empty() {
            self.buckets.remove(plan);
        }
        self.lru.remove(&entry.seq);
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        self.total_count = self.total_count.saturating_sub(1);
        self.hits += 1;
        Some((entry.resource, entry.bytes))
    }

    #[cfg(test)]
    pub(crate) fn lru_len(&self) -> usize {
        self.lru.len()
    }

    pub(crate) fn note_miss(&mut self) {
        self.misses += 1;
    }

    /// Number of currently pooled copies for `plan`.
    pub(crate) fn count_for(&self, plan: &TexturePlan) -> usize {
        self.buckets.get(plan).map_or(0, VecDeque::len)
    }

    /// Pushes a pre-created resource into the pool, returning any rejected or
    /// LRU-evicted resources so the caller can retire them cleanly off-lock.
    pub(crate) fn push(
        &mut self,
        plan: TexturePlan,
        resource: R,
        bytes: u64,
        cap_bytes: u64,
    ) -> Vec<R> {
        let mut dropped = Vec::new();
        let max_single = cap_bytes / 4;
        if cap_bytes == 0 || bytes == 0 || bytes > max_single {
            self.rejected_oversize += 1;
            dropped.push(resource);
            return dropped;
        }
        if self.count_for(&plan) >= MAX_PER_PLAN {
            dropped.push(resource);
            return dropped;
        }
        // Evict oldest entries until inserting `bytes` stays within `cap_bytes`.
        let target_before = cap_bytes.saturating_sub(bytes);
        dropped.extend(self.trim_to_cap(target_before));

        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        self.buckets
            .entry(plan)
            .or_default()
            .push_back(PooledEntry {
                resource,
                bytes,
                seq,
            });
        self.lru.insert(seq, plan);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.total_count += 1;
        self.pushed += 1;
        dropped
    }

    /// Evicts oldest entries until `total_bytes <= cap_bytes`, returning dropped resources.
    pub(crate) fn trim_to_cap(&mut self, cap_bytes: u64) -> Vec<R> {
        let mut dropped = Vec::new();
        while self.total_bytes > cap_bytes {
            let Some((&seq, &plan)) = self.lru.first_key_value() else {
                break;
            };
            self.lru.remove(&seq);
            let Some(bucket) = self.buckets.get_mut(&plan) else {
                continue;
            };
            if let Some(pos) = bucket.iter().position(|e| e.seq == seq)
                && let Some(entry) = bucket.remove(pos)
            {
                self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
                self.total_count = self.total_count.saturating_sub(1);
                self.evicted += 1;
                dropped.push(entry.resource);
            }
            if bucket.is_empty() {
                self.buckets.remove(&plan);
            }
        }
        dropped
    }

    #[allow(dead_code)]
    pub(crate) fn stats(&self) -> AheadPoolStats {
        AheadPoolStats {
            hits: self.hits,
            misses: self.misses,
            pushed: self.pushed,
            evicted: self.evicted,
            rejected_oversize: self.rejected_oversize,
            live_count: self.total_count,
            live_bytes: self.total_bytes,
        }
    }
}

struct SendTex(ID3D12Resource);
// SAFETY: `ID3D12Resource` COM handles are free-threaded.
unsafe impl Send for SendTex {}

struct AheadRuntime {
    pool: Mutex<AheadTexturePool<SendTex>>,
    pending: Mutex<VecDeque<TexturePlan>>,
    wake: Condvar,
}

static GLOBAL_AHEAD: OnceLock<Arc<AheadRuntime>> = OnceLock::new();

fn active_cap_bytes() -> u64 {
    pool_cap_for(
        crate::resident::last_dedicated_vram(),
        crate::low_vram::is_active(),
        crate::resident::vram_pressure(),
    )
}

fn global_ahead() -> &'static Arc<AheadRuntime> {
    GLOBAL_AHEAD.get_or_init(|| {
        let rt = Arc::new(AheadRuntime {
            pool: Mutex::new(AheadTexturePool::default()),
            pending: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        });
        let worker_rt = Arc::clone(&rt);
        let _ = std::thread::Builder::new()
            .name("pegasus: ahead-tex".to_owned())
            .spawn(move || {
                loop {
                    let plan = {
                        let mut q = worker_rt.pending.lock().unwrap_or_else(|e| e.into_inner());
                        while q.is_empty() {
                            q = worker_rt.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front()
                    };
                    let Some(plan) = plan else { continue };
                    let cap = active_cap_bytes();
                    if cap == 0 || !is_enabled() {
                        continue;
                    }
                    let already_enough = {
                        let pool = worker_rt.pool.lock().unwrap_or_else(|e| e.into_inner());
                        pool.count_for(&plan) >= 2
                    };
                    if already_enough {
                        continue;
                    }
                    let Some(host) = crate::host::host_if_made() else {
                        continue;
                    };
                    let (desc, state) = plan.to_d3d_desc();
                    if let Some((res, alloc_bytes)) =
                        crate::texheap::place_texture_direct(host, &desc, state)
                    {
                        let dropped = {
                            let mut pool = worker_rt.pool.lock().unwrap_or_else(|e| e.into_inner());
                            pool.push(plan, SendTex(res), alloc_bytes, active_cap_bytes())
                        };
                        for d in dropped {
                            crate::host::retire(d.0);
                        }
                    }
                }
            });
        rt
    })
}

/// Schedules a background state-1 pre-creation for `plan` if cap and headroom allow.
pub(crate) fn request_precreate(plan: TexturePlan) {
    if !is_enabled() || active_cap_bytes() == 0 || crate::host::host_if_made().is_none() {
        return;
    }
    let rt = global_ahead();
    let mut q = rt.pending.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < MAX_PENDING_PRECREATES && !q.contains(&plan) {
        q.push_back(plan);
        rt.wake.notify_one();
    }
}

/// Attempts to pop a pre-created unwritten state-1 texture matching `(desc, init_state)`
/// off the `ahead` pool. Returns `Some((ID3D12Resource, alloc_bytes))` on hit and
/// asynchronously replenishes the pool; on miss returns `None` and requests a
/// background pre-create for future hits of the same shape.
pub(crate) fn take_or_prime(
    desc: &D3D12_RESOURCE_DESC,
    init_state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    if !is_enabled() || active_cap_bytes() == 0 {
        return None;
    }
    let plan = TexturePlan::from_eligible_desc(desc, init_state)?;
    let rt = global_ahead();
    let hit = {
        let mut pool = rt.pool.lock().unwrap_or_else(|e| e.into_inner());
        match pool.pop(&plan) {
            Some((tex, bytes)) => Some((tex.0, bytes)),
            None => {
                pool.note_miss();
                None
            }
        }
    };
    request_precreate(plan);
    hit
}

/// Trims or drains the `ahead` pre-creation pool to match current VRAM pressure.
pub(crate) fn trim_to_pressure() {
    let Some(rt) = GLOBAL_AHEAD.get() else {
        return;
    };
    let cap = active_cap_bytes();
    if cap == 0 {
        rt.pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    let dropped = {
        let mut pool = rt.pool.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim_to_cap(cap)
    };
    for d in dropped {
        crate::host::retire(d.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC7_UNORM, DXGI_SAMPLE_DESC};

    fn sample_desc(w: u64, h: u32, mips: u16) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        }
    }

    #[test]
    fn texture_plan_filters_strictly_eligible_state1_textures_and_round_trips() {
        let d = sample_desc(512, 512, 6);
        let plan = TexturePlan::from_eligible_desc(&d, D3D12_RESOURCE_STATE_COPY_DEST)
            .expect("eligible BC7 state-1 texture");
        let (rt_desc, rt_state) = plan.to_d3d_desc();
        assert_eq!(rt_desc.Width, 512);
        assert_eq!(rt_desc.Height, 512);
        assert_eq!(rt_desc.MipLevels, 6);
        assert_eq!(rt_desc.Format, DXGI_FORMAT_BC7_UNORM);
        assert_eq!(rt_state, D3D12_RESOURCE_STATE_COPY_DEST);

        // Render targets, buffers, MSAA, or non-state-1 initial states are rejected.
        let mut rt = d;
        rt.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert!(TexturePlan::from_eligible_desc(&rt, D3D12_RESOURCE_STATE_COPY_DEST).is_none());
        assert!(TexturePlan::from_eligible_desc(&d, D3D12_RESOURCE_STATE_RENDER_TARGET).is_none());
        let mut buf = d;
        buf.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        assert!(TexturePlan::from_eligible_desc(&buf, D3D12_RESOURCE_STATE_COPY_DEST).is_none());
    }

    #[test]
    fn ahead_pool_enforces_tier_caps_per_plan_limit_lru_eviction_and_pressure_drain() {
        // AnvilSim 8 GB cap is strictly bounded (16 MiB normal, 4 MiB soft, 0 downgrade/emergency).
        assert_eq!(pool_cap_for(8 * GIB, true, Pressure::Normal), 16 * MIB);
        assert_eq!(pool_cap_for(8 * GIB, true, Pressure::SoftCapped), 4 * MIB);
        assert_eq!(pool_cap_for(8 * GIB, true, Pressure::PriorityDowngrade), 0);
        assert_eq!(pool_cap_for(8 * GIB, true, Pressure::EmergencyEvict), 0);
        assert_eq!(pool_cap_for(16 * GIB, false, Pressure::Normal), 32 * MIB);
        assert_eq!(pool_cap_for(32 * GIB, false, Pressure::Normal), 64 * MIB);

        let cap = 16 * MIB;
        let p_a = TexturePlan::from_eligible_desc(
            &sample_desc(512, 512, 6),
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .unwrap();
        let p_b = TexturePlan::from_eligible_desc(
            &sample_desc(1024, 1024, 7),
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .unwrap();

        let mut pool: AheadTexturePool<u32> = AheadTexturePool::default();

        // Single texture > cap / 4 (4 MiB) is rejected cleanly.
        assert_eq!(pool.push(p_a, 999, 5 * MIB, cap), vec![999]);
        assert_eq!(pool.stats().rejected_oversize, 1);

        // Push MAX_PER_PLAN copies of p_a (each 3 MiB -> 12 MiB total); 5th copy rejected cleanly.
        for i in 0..MAX_PER_PLAN as u32 {
            assert!(pool.push(p_a, 10 + i, 3 * MIB, cap).is_empty());
        }
        assert_eq!(pool.push(p_a, 99, 3 * MIB, cap), vec![99]);
        assert_eq!(pool.stats().live_bytes, 12 * MIB);

        // Push two 3 MiB copies of p_b -> exceeds 16 MiB -> evicts oldest p_a entry (10)!
        assert!(pool.push(p_b, 20, 3 * MIB, cap).is_empty()); // 15 MiB <= 16 MiB
        let evicted = pool.push(p_b, 21, 3 * MIB, cap); // needs 18 -> evicts 10 (3 MiB -> 15 MiB)
        assert_eq!(evicted, vec![10]);
        assert_eq!(pool.stats().live_bytes, 15 * MIB);

        // Pop p_b hits FIFO (20).
        assert_eq!(pool.pop(&p_b), Some((20, 3 * MIB)));
        assert_eq!(pool.stats().hits, 1);

        // Pressure drain to 0 returns all remaining resources cleanly.
        let drained = pool.trim_to_cap(0);
        assert_eq!(drained.len(), 4);
        assert_eq!(pool.stats().live_count, 0);
        assert_eq!(pool.stats().live_bytes, 0);
    }

    #[test]
    fn ahead_pool_sustained_push_pop_keeps_lru_strictly_bounded() {
        let cap = 16 * MIB;
        let p_pinned = TexturePlan::from_eligible_desc(
            &sample_desc(256, 256, 5),
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .unwrap();
        let p_churn = TexturePlan::from_eligible_desc(
            &sample_desc(512, 512, 6),
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .unwrap();

        let mut pool: AheadTexturePool<u32> = AheadTexturePool::default();
        // Pin one entry so `total_count` never hits 0 during sustained churn.
        assert!(pool.push(p_pinned, 1, MIB, cap).is_empty());
        assert_eq!(pool.lru_len(), 1);

        for i in 0..1000u32 {
            assert!(pool.push(p_churn, 100 + i, 2 * MIB, cap).is_empty());
            assert_eq!(pool.pop(&p_churn), Some((100 + i, 2 * MIB)));
        }
        assert_eq!(pool.stats().live_count, 1);
        assert_eq!(
            pool.lru_len(),
            1,
            "lru index must never accumulate tombstones"
        );
    }

    #[test]
    fn ahead_pool_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("false")));
    }
}
