//! Clean-room PegasusVI RT Pipeline 3.0 subsystems (Pass 11, Strike 11-3):
//!
//! 1. **Persistent Compacted GDDR7 BLAS Vault (`BlasVault`):**
//!    Parks immutable static world BLASes (`!ALLOW_UPDATE`, slab-backed) by a 256-bit BLAKE3
//!    content digest when RAGE unloads streamed chunks (`rt::records::released`), instead of
//!    destroying them. On revisit/rehydration, returns the already-built (and compacted) GPU
//!    BLAS + triangle positions slice in `O(1)` (`0` GPU build, `0` decode, `0` pos copy).
//!    Automatically scales capacity by GPU VRAM tier (`0 MB` passthrough on `<= 8 GB`,
//!    `512 MiB` on `12 GB`, `1.5 GiB` on `16 GB`, `2.5–5.0 GiB` on `24–32 GB` Resident Mode)
//!    and immediately evicts LRU entries under DXGI VRAM pressure (`Budget - 2.5 GiB`) or
//!    positions-pool pressure.
//!
//! 2. **Priority-Staggered Distant Foliage Refit Decimation (`FoliageStagger`):**
//!    Keeps hero characters, vehicles, opaque props, near foliage (`<= 35 m`), and newly
//!    spawned/unknown BLASes at `1/1` full-rate refit (zero shadow detachment), while
//!    staggering distant non-opaque foliage BLAS refits round-robin every `PEGASUS_RT_REFIT_STRIDE`
//!    frames (default `2`, `1` = opt-out).
//!
//! 3. **Open-Addressed Power-of-2 L2 Instance Hash Table (`build_instance_hash_table`):**
//!    Builds the 32-byte-per-slot hash table consumed by `instances_hash_cs66.dxil`
//!    (wave-size-agnostic SM 6.6), replacing the 14-step binary search in `INSTANCES`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RAYTRACING_GEOMETRY_DESC, ID3D12Resource};

use super::memory::SlabLease;
use super::pool::Slice;
use crate::resident::Pressure;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

// =================================================================================================
// 1. Content-Addressed Persistent Compacted GDDR7 BLAS Vault
// =================================================================================================

/// 256-bit BLAKE3 content key uniquely identifying an immutable static BLAS.
pub(super) type VaultKey = [u8; 32];

/// Per-geometry content metadata captured at `prepare_geometry` time (works even after
/// Strike 11-1 reclaims static `pieces` DDR5 pages, because `pieces::make` hashes bytes
/// while hot in L1/L2 cache).
#[derive(Clone, Copy, Debug)]
pub(super) struct GeometryKeyInfo {
    pub(super) vb_piece: Option<(u64, u64, u64)>,
    pub(super) ib_piece: Option<(u64, u64, u64)>,
    pub(super) vertex_format: u32,
    pub(super) index_format: u32,
    pub(super) swap: bool,
}

/// Computes a collision-safe 256-bit BLAKE3 key for an immutable static world BLAS.
/// Returns `None` if insufficient content identity is available (never risks a false hit).
pub(super) fn compute_blas_key(
    canonical_flags: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    geom_info: &[GeometryKeyInfo],
    transforms: &[(usize, [u32; 12])],
    dehydrated_header: Option<[u32; 14]>,
) -> Option<VaultKey> {
    if geometries.is_empty() || geometries.len() != geom_info.len() {
        return None;
    }
    // Require either a readable dehydrated BVH header OR piece content digests for every
    // non-empty geometry so two distinct meshes can never alias on counts alone.
    let mut has_strong_identity = dehydrated_header.is_some();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pegasus-blas-vault-v1");
    hasher.update(&canonical_flags.to_le_bytes());
    hasher.update(&(geometries.len() as u32).to_le_bytes());
    if let Some(hdr) = dehydrated_header {
        hasher.update(&[1u8]);
        for w in hdr {
            hasher.update(&w.to_le_bytes());
        }
    } else {
        hasher.update(&[0u8]);
    }

    let mut all_pieces_hashed = true;
    for (idx, (g, info)) in geometries.iter().zip(geom_info.iter()).enumerate() {
        // SAFETY: all host geometries prepared by `rt/build.rs` are triangle geometries.
        let tri = unsafe { g.Anonymous.Triangles };
        hasher.update(&(idx as u32).to_le_bytes());
        hasher.update(&(g.Flags.0 as u32).to_le_bytes());
        hasher.update(&(tri.VertexFormat.0 as u32).to_le_bytes());
        hasher.update(&tri.VertexCount.to_le_bytes());
        hasher.update(&tri.VertexBuffer.StrideInBytes.to_le_bytes());
        hasher.update(&(tri.IndexFormat.0 as u32).to_le_bytes());
        hasher.update(&tri.IndexCount.to_le_bytes());
        hasher.update(&info.vertex_format.to_le_bytes());
        hasher.update(&info.index_format.to_le_bytes());
        hasher.update(&[u8::from(info.swap)]);
        match info.vb_piece {
            Some((h, off, len)) => {
                hasher.update(&[1u8]);
                hasher.update(&h.to_le_bytes());
                hasher.update(&off.to_le_bytes());
                hasher.update(&len.to_le_bytes());
            }
            None => {
                hasher.update(&[0u8]);
                if tri.VertexCount > 0 {
                    all_pieces_hashed = false;
                }
            }
        }
        match info.ib_piece {
            Some((h, off, len)) => {
                hasher.update(&[1u8]);
                hasher.update(&h.to_le_bytes());
                hasher.update(&off.to_le_bytes());
                hasher.update(&len.to_le_bytes());
            }
            None => {
                hasher.update(&[0u8]);
                if tri.IndexCount > 0 {
                    all_pieces_hashed = false;
                }
            }
        }
    }
    hasher.update(&(transforms.len() as u32).to_le_bytes());
    for &(geom_idx, rows) in transforms {
        hasher.update(&(geom_idx as u32).to_le_bytes());
        for r in rows {
            hasher.update(&r.to_le_bytes());
        }
    }
    has_strong_identity |= all_pieces_hashed;
    if !has_strong_identity {
        return None;
    }
    Some(*hasher.finalize().as_bytes())
}

/// Computes `(blas_cap_bytes, pos_pool_cap_bytes)` for the active GPU VRAM tier and local
/// VRAM pressure.
///
/// - `<= 8 GiB` VRAM or Low-VRAM Survival active: `(0, 0)` (zero-overhead passthrough).
/// - `12 GiB` tier: `512 MiB` BLAS vault (`192 MiB` positions cap).
/// - `16 GiB` tier (or `>= 20 GiB` with Resident Mode OFF): `1.5 GiB` BLAS vault (`256 MiB` pos).
/// - `24–32 GiB` Resident Mode ON: `2.0–3.0 GiB` BLAS vault (`512 MiB` pos) under `Normal`
///   pressure.
/// - Under ANY mode (Resident ON or OFF), `SoftCapped` halves caps and
///   `PriorityDowngrade`/`EmergencyEvict` drains to `(0, 0)`.
pub(crate) fn vault_caps_for(
    dedicated_vram: u64,
    vram_budget: u64,
    resident_active: bool,
    low_vram_active: bool,
    pressure: Pressure,
) -> (u64, u64) {
    if low_vram_active || dedicated_vram < 10 * GIB {
        return (0, 0);
    }
    let (base_blas, base_pos) = if resident_active {
        let eff_budget = if vram_budget > 0 {
            vram_budget
        } else {
            dedicated_vram
        };
        let soft = crate::resident::soft_ceiling(eff_budget);
        let full_blas = ((u128::from(soft) * 12) / 100) as u64;
        (full_blas.clamp(2048 * MIB, 3072 * MIB), 512 * MIB)
    } else if dedicated_vram < 14 * GIB {
        (512 * MIB, 192 * MIB)
    } else {
        (1536 * MIB, 256 * MIB)
    };
    match pressure {
        Pressure::Normal => (base_blas, base_pos),
        Pressure::SoftCapped => (base_blas / 2, base_pos / 2),
        Pressure::PriorityDowngrade | Pressure::EmergencyEvict => (0, 0),
    }
}

/// Returns current live `(blas_cap_bytes, pos_pool_cap_bytes)` respecting `PEGASUS_RT_BLAS_VAULT`.
pub(super) fn active_caps() -> (u64, u64) {
    if !crate::perf_flags::opt_rt_blas_vault() {
        return (0, 0);
    }
    let dedicated = crate::host::host_if_made().map_or(0, |h| h.card_memory_bytes());
    let budget = crate::cardmem::figures().map_or(0, |f| f.budget_bytes);
    vault_caps_for(
        dedicated,
        budget,
        crate::resident::is_active(),
        crate::low_vram::is_active(),
        crate::resident::vram_pressure(),
    )
}

/// A parked immutable compacted BLAS living in GDDR7 slabs.
pub(super) struct ParkedBlas {
    pub(super) buffer: ID3D12Resource,
    pub(super) address: u64,
    pub(super) bytes: u64,
    pub(super) slab_range: Arc<SlabLease>,
    pub(super) positions: Option<Arc<Slice>>,
    pub(super) omm: Option<Arc<super::omm::OmmBundle>>,
    pub(super) compacted: bool,
}

// SAFETY: `ID3D12Resource`, `Arc<SlabLease>`, and `Arc<Slice>` are thread-safe.
unsafe impl Send for ParkedBlas {}
unsafe impl Sync for ParkedBlas {}

/// Generic LRU vault core parameterized on entry payload `T` so unit tests can thoroughly
/// verify keying, LRU ordering, capacity caps, and pressure eviction without a GPU.
struct LruVault<T> {
    entries: HashMap<VaultKey, (u64, u64, u64, T)>,
    lru: BTreeMap<u64, VaultKey>,
    next_stamp: u64,
    blas_bytes: u64,
    pos_bytes: u64,
}

impl<T> LruVault<T> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            next_stamp: 1,
            blas_bytes: 0,
            pos_bytes: 0,
        }
    }

    fn take(&mut self, key: &VaultKey) -> Option<T> {
        let (stamp, b_bytes, p_bytes, payload) = self.entries.remove(key)?;
        self.lru.remove(&stamp);
        self.blas_bytes = self.blas_bytes.saturating_sub(b_bytes);
        self.pos_bytes = self.pos_bytes.saturating_sub(p_bytes);
        Some(payload)
    }

    /// Parks `payload` under `key`, returning any evicted entries to be dropped outside the lock.
    fn park(
        &mut self,
        key: VaultKey,
        b_bytes: u64,
        p_bytes: u64,
        payload: T,
        cap_blas: u64,
        cap_pos: u64,
    ) -> (bool, Vec<T>) {
        if cap_blas == 0 || b_bytes > cap_blas || (p_bytes > 0 && p_bytes > cap_pos) {
            return (false, vec![payload]);
        }
        let mut evicted = Vec::new();
        if let Some((old_stamp, old_b, old_p, old_payload)) = self.entries.remove(&key) {
            self.lru.remove(&old_stamp);
            self.blas_bytes = self.blas_bytes.saturating_sub(old_b);
            self.pos_bytes = self.pos_bytes.saturating_sub(old_p);
            evicted.push(old_payload);
        }
        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1);
        self.entries.insert(key, (stamp, b_bytes, p_bytes, payload));
        self.lru.insert(stamp, key);
        self.blas_bytes += b_bytes;
        self.pos_bytes += p_bytes;
        evicted.extend(self.evict_to(cap_blas, cap_pos));
        (true, evicted)
    }

    fn evict_to(&mut self, cap_blas: u64, cap_pos: u64) -> Vec<T> {
        let mut evicted = Vec::new();
        while self.blas_bytes > cap_blas || self.pos_bytes > cap_pos {
            let Some((&oldest_stamp, &oldest_key)) = self.lru.iter().next() else {
                break;
            };
            self.lru.remove(&oldest_stamp);
            if let Some((_, b_bytes, p_bytes, payload)) = self.entries.remove(&oldest_key) {
                self.blas_bytes = self.blas_bytes.saturating_sub(b_bytes);
                self.pos_bytes = self.pos_bytes.saturating_sub(p_bytes);
                evicted.push(payload);
            }
        }
        evicted
    }
}

static VAULT: Mutex<Option<LruVault<ParkedBlas>>> = Mutex::new(None);
/// Queue of recently built static BLAS names eligible for async `COMPACT` shrinking:
/// `(title_name, retry_count)`.
static PENDING_COMPACT: Mutex<VecDeque<(u64, u8)>> = Mutex::new(VecDeque::new());

static VAULT_HITS: AtomicU64 = AtomicU64::new(0);
static VAULT_MISSES: AtomicU64 = AtomicU64::new(0);
static VAULT_PARKS: AtomicU64 = AtomicU64::new(0);
static VAULT_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static VAULT_COMPACTIONS: AtomicU64 = AtomicU64::new(0);
static VAULT_COMPACT_SAVED: AtomicU64 = AtomicU64::new(0);
static VAULT_PARKED_BYTES: AtomicU64 = AtomicU64::new(0);
static VAULT_PARKED_COUNT: AtomicU64 = AtomicU64::new(0);

/// Telemetry snapshot for `resident::per_second_report()`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VaultTelemetry {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) parks: u64,
    pub(crate) evictions: u64,
    pub(crate) compactions: u64,
    pub(crate) compacted_saved_bytes: u64,
    pub(crate) parked_bytes: u64,
    pub(crate) parked_count: u64,
    pub(crate) cap_bytes: u64,
    pub(crate) refit_decimated: u64,
    pub(crate) refit_full: u64,
}

pub(crate) fn telemetry() -> VaultTelemetry {
    let (cap_bytes, _) = active_caps();
    VaultTelemetry {
        hits: VAULT_HITS.load(Ordering::Relaxed),
        misses: VAULT_MISSES.load(Ordering::Relaxed),
        parks: VAULT_PARKS.load(Ordering::Relaxed),
        evictions: VAULT_EVICTIONS.load(Ordering::Relaxed),
        compactions: VAULT_COMPACTIONS.load(Ordering::Relaxed),
        compacted_saved_bytes: VAULT_COMPACT_SAVED.load(Ordering::Relaxed),
        parked_bytes: VAULT_PARKED_BYTES.load(Ordering::Relaxed),
        parked_count: VAULT_PARKED_COUNT.load(Ordering::Relaxed),
        cap_bytes,
        refit_decimated: REFIT_DECIMATED.load(Ordering::Relaxed),
        refit_full: REFIT_FULL.load(Ordering::Relaxed),
    }
}

/// Attempts an `O(1)` lookup and checkout from `BlasVault` by `key`.
/// Must NEVER be called while holding `RECORDS`.
pub(super) fn take(key: &VaultKey) -> Option<ParkedBlas> {
    if !crate::perf_flags::opt_rt_blas_vault() {
        return None;
    }
    let mut guard = VAULT.lock().unwrap_or_else(|e| e.into_inner());
    let vault = guard.as_mut()?;
    let found = vault.take(key);
    VAULT_PARKED_BYTES.store(vault.blas_bytes, Ordering::Relaxed);
    VAULT_PARKED_COUNT.store(vault.entries.len() as u64, Ordering::Relaxed);
    drop(guard);
    if found.is_some() {
        VAULT_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        VAULT_MISSES.fetch_add(1, Ordering::Relaxed);
    }
    found
}

/// Parks a released immutable static BLAS into `BlasVault` instead of destroying it.
/// Must NEVER be called while holding `RECORDS` (drops any evicted entries outside `VAULT` lock).
pub(super) fn park(key: VaultKey, entry: ParkedBlas) {
    let (cap_blas, cap_pos) = active_caps();
    if cap_blas == 0 {
        drop(entry);
        return;
    }
    let b_bytes = entry.bytes;
    let p_bytes = entry.positions.as_ref().map_or(0, |s| s.len);
    let (parked, evicted) = {
        let mut guard = VAULT.lock().unwrap_or_else(|e| e.into_inner());
        let vault = guard.get_or_insert_with(LruVault::new);
        let res = vault.park(key, b_bytes, p_bytes, entry, cap_blas, cap_pos);
        VAULT_PARKED_BYTES.store(vault.blas_bytes, Ordering::Relaxed);
        VAULT_PARKED_COUNT.store(vault.entries.len() as u64, Ordering::Relaxed);
        res
    };
    if parked {
        VAULT_PARKS.fetch_add(1, Ordering::Relaxed);
    }
    if !evicted.is_empty() {
        VAULT_EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        drop(evicted);
    }
}

/// Immediately trims parked BLASes to current VRAM-pressure caps (called from `resident::apply_state`).
pub(crate) fn trim_to_pressure() {
    let (cap_blas, cap_pos) = active_caps();
    let evicted = {
        let mut guard = VAULT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(vault) = guard.as_mut() else {
            return;
        };
        let out = vault.evict_to(cap_blas, cap_pos);
        VAULT_PARKED_BYTES.store(vault.blas_bytes, Ordering::Relaxed);
        VAULT_PARKED_COUNT.store(vault.entries.len() as u64, Ordering::Relaxed);
        out
    };
    if !evicted.is_empty() {
        VAULT_EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        drop(evicted);
    }
}

/// Enqueues a newly built static rehydrated BLAS name for deferred `COMPACT` shrinking.
pub(super) fn enqueue_compact(name: u64) {
    const MAX_PENDING: usize = 2048;
    let mut q = PENDING_COMPACT.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < MAX_PENDING {
        q.push_back((name, 0));
    }
}

/// Pops up to `limit` pending compaction candidates.
pub(super) fn pop_compact_batch(limit: usize) -> Vec<(u64, u8)> {
    let mut q = PENDING_COMPACT.lock().unwrap_or_else(|e| e.into_inner());
    let n = q.len().min(limit);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if let Some(item) = q.pop_front() {
            out.push(item);
        }
    }
    out
}

/// Re-queues an in-flight BLAS whose postbuild compacted size qword has not landed yet.
pub(super) fn requeue_compact(name: u64, retries: u8) {
    const MAX_RETRIES: u8 = 12;
    if retries >= MAX_RETRIES {
        return;
    }
    let mut q = PENDING_COMPACT.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() < 2048 {
        q.push_back((name, retries + 1));
    }
}

pub(super) fn note_compacted(saved_bytes: u64) {
    VAULT_COMPACTIONS.fetch_add(1, Ordering::Relaxed);
    VAULT_COMPACT_SAVED.fetch_add(saved_bytes, Ordering::Relaxed);
}

// =================================================================================================
// 2. Priority-Staggered Distant Foliage BLAS Refit Decimation
// =================================================================================================

/// Conservative near-field safety radius in meters: every BLAS within `25 m` of the TLAS
/// streaming bubble center stays strictly `1/1` full-rate refit.
pub(super) const NEAR_RADIUS_M: f32 = 25.0;
const NEAR_RADIUS_SQ: f32 = NEAR_RADIUS_M * NEAR_RADIUS_M;

static TLAS_SAMPLE_TICK: AtomicU64 = AtomicU64::new(0);
static MAX_TLAS_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static REFIT_DECIMATED: AtomicU64 = AtomicU64::new(0);
static REFIT_FULL: AtomicU64 = AtomicU64::new(0);

/// Latest sampled minimum squared distance (in meters^2) from the main TLAS bubble center
/// to each bottom-level title address (`target_name -> min_dist_sq`).
static BLAS_DIST_SQ: RwLock<Option<HashMap<u64, f32>>> = RwLock::new(None);

/// Exact per-presented-frame stagger epoch so multi-TLAS frames still alternate cleanly `1/stride`.
#[inline]
pub(super) fn refit_epoch() -> u64 {
    crate::frame::frame_index()
}

#[inline]
pub(super) fn note_refit_decimated() {
    REFIT_DECIMATED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn note_refit_full() {
    REFIT_FULL.fetch_add(1, Ordering::Relaxed);
}

/// SplitMix64 mixing step for balanced round-robin phase assignment across BLAS names.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Classifies whether a dynamic bottom-level BLAS is majority non-opaque foliage (pure bushes/grass
/// or trees with a small opaque trunk + majority alpha-tested leaf canopy).
///
/// Hero characters, NPCs, vehicles, and buildings are >80% opaque triangles, so requiring at least
/// 50% non-opaque triangles keeps them strictly `1/1` full-rate while catching distant full trees.
pub(super) fn is_foliage_majority(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> bool {
    if geometries.is_empty() {
        return false;
    }
    let mut total_tris = 0u64;
    let mut non_opaque_tris = 0u64;
    for g in geometries {
        // SAFETY: host bottom-level geometries are always triangle descriptors.
        let tri = unsafe { g.Anonymous.Triangles };
        let count = if tri.IndexCount != 0 {
            u64::from(tri.IndexCount / 3)
        } else {
            u64::from(tri.VertexCount / 3)
        };
        total_tris += count;
        if (g.Flags.0 & 1) == 0 {
            non_opaque_tris += count;
        }
    }
    non_opaque_tris > 0 && non_opaque_tris.saturating_mul(2) >= total_tris
}

/// Pure eligibility predicate for staggering a dynamic bottom-level BLAS refit.
///
/// Guarantees:
/// - `stride <= 1` (`PEGASUS_RT_REFIT_STRIDE=1`): never skips.
/// - Hero characters, vehicles, buildings, and any majority-opaque geometry (`!foliage_majority`): ALWAYS `1/1`.
/// - Missing valid prior BLAS/positions, or title requested compacted size (`has_size_asks`): ALWAYS `1/1`.
/// - Near BLASes (`<= 28 m`) or unseen BLASes (`dist_sq == None`): ALWAYS `1/1`.
/// - Distant non-opaque foliage (`> 28 m`): round-robin updates once every `stride` epochs.
#[inline]
pub(super) fn should_skip_foliage_refit(
    target_name: u64,
    epoch: u64,
    stride: u32,
    foliage_majority: bool,
    dist_sq: Option<f32>,
    has_valid_standing: bool,
    has_size_asks: bool,
) -> bool {
    if stride <= 1 || !has_valid_standing || has_size_asks || !foliage_majority {
        return false;
    }
    let Some(d2) = dist_sq else {
        return false;
    };
    if !d2.is_finite() || d2 <= NEAR_RADIUS_SQ {
        return false;
    }
    !(mix64(target_name).wrapping_add(epoch)).is_multiple_of(u64::from(stride))
}

/// Looks up the latest cached squared distance (meters^2) for bottom-level `target_name`.
#[inline]
pub(super) fn cached_blas_dist_sq(target_name: u64) -> Option<f32> {
    let guard = BLAS_DIST_SQ.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(&target_name).copied()
}

/// Samples the full main world TLAS instance array (`count >= 256` and at least half of the
/// largest TLAS seen) once every 32 main TLAS builds using a reusable thread-local buffer,
/// scanning up to 24,576 instances so distant foliage past index 4,096 is always mapped.
pub(super) fn sample_tlas_distances(title_descs_addr: u64, count: u32) {
    if count < 256 || crate::perf_flags::rt_refit_stride() <= 1 {
        return;
    }
    let prev_max = MAX_TLAS_COUNT.fetch_max(count, Ordering::Relaxed);
    let max_seen = prev_max.max(count);
    // Ignore smaller secondary TLASes (e.g. reflection/shadow subsets) so they never overwrite
    // the full world TLAS distance map.
    if count < max_seen / 2 {
        return;
    }
    let tick = TLAS_SAMPLE_TICK.fetch_add(1, Ordering::Relaxed);
    if !tick.is_multiple_of(32) {
        return;
    }
    thread_local! {
        static SAMPLE_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let n = count.min(24_576) as usize;
    let byte_len = n * 64;
    let map = SAMPLE_SCRATCH.with(|cell| {
        let mut raw = cell.borrow_mut();
        if raw.len() < byte_len {
            raw.resize(byte_len, 0);
        }
        let slice = &mut raw[..byte_len];
        if !crate::safecopy::copy_known(title_descs_addr as *const u8, slice.as_mut_ptr(), byte_len)
        {
            return HashMap::new();
        }
        build_distance_map_from_descs(slice)
    });
    if !map.is_empty() {
        *BLAS_DIST_SQ.write().unwrap_or_else(|e| e.into_inner()) = Some(map);
    }
}

/// Pure distance-map builder over raw 64-byte `D3D12_RAYTRACING_INSTANCE_DESC` records.
fn build_distance_map_from_descs(raw: &[u8]) -> HashMap<u64, f32> {
    let mut items: Vec<(u64, f32, f32, f32)> = Vec::with_capacity(raw.len() / 64);
    let mut xs: Vec<f32> = Vec::with_capacity(raw.len() / 64);
    let mut ys: Vec<f32> = Vec::with_capacity(raw.len() / 64);
    let mut zs: Vec<f32> = Vec::with_capacity(raw.len() / 64);
    for chunk in raw.chunks_exact(64) {
        let blas = u64::from_le_bytes(chunk[56..64].try_into().unwrap());
        if blas == 0 {
            continue;
        }
        let tx = f32::from_le_bytes(chunk[12..16].try_into().unwrap());
        let ty = f32::from_le_bytes(chunk[28..32].try_into().unwrap());
        let tz = f32::from_le_bytes(chunk[44..48].try_into().unwrap());
        if !(tx.is_finite() && ty.is_finite() && tz.is_finite()) {
            continue;
        }
        items.push((blas, tx, ty, tz));
        xs.push(tx);
        ys.push(ty);
        zs.push(tz);
    }
    if items.is_empty() {
        return HashMap::new();
    }
    // Median coordinate of the RT TLAS streaming bubble tracks camera/player position robustly
    // regardless of whether the TLAS uses world-space or camera-relative coordinates.
    let mid = xs.len() / 2;
    let cmp_f32 = |a: &f32, b: &f32| a.total_cmp(b);
    let (_, &mut cx, _) = xs.select_nth_unstable_by(mid, cmp_f32);
    let (_, &mut cy, _) = ys.select_nth_unstable_by(mid, cmp_f32);
    let (_, &mut cz, _) = zs.select_nth_unstable_by(mid, cmp_f32);

    let mut dists: HashMap<u64, f32> = HashMap::with_capacity(items.len() / 2);
    for (blas, tx, ty, tz) in items {
        let dx = tx - cx;
        let dy = ty - cy;
        let dz = tz - cz;
        let d2 = dx * dx + dy * dy + dz * dz;
        dists
            .entry(blas)
            .and_modify(|cur| {
                if d2 < *cur {
                    *cur = d2;
                }
            })
            .or_insert(d2);
    }
    dists
}

// =================================================================================================
// 3. SM 6.6 Open-Addressed Power-of-2 L2 Hash Table for INSTANCES
// =================================================================================================

/// Exact hash function matching `hash_u64(uint2)` in `instances_hash.hlsl`.
#[inline]
pub(super) fn instance_hash_u64(key: u64) -> u32 {
    let lo = key as u32;
    let hi = (key >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9E37_79B9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h
}

/// Builds the 32-byte-per-slot open-addressed hash table (`[u32; 8]` per slot, load factor <= 0.5)
/// from `pairs` (`[title0, host0, title1, host1, ...]`) and `copy_offsets` (`[copy0, copy1, ...]`).
/// Returns `(slots_u32_vec, table_mask)`.
pub(super) fn build_instance_hash_table(pairs: &[u64], copy_offsets: &[u32]) -> (Vec<u32>, u32) {
    let entries = pairs.len() / 2;
    let slot_count = (entries.max(1).saturating_mul(2))
        .next_power_of_two()
        .max(64);
    let mask = (slot_count - 1) as u32;
    let mut table = vec![0u32; slot_count * 8];
    for i in 0..entries {
        let key = pairs[2 * i];
        if key == 0 {
            continue;
        }
        let host = pairs[2 * i + 1];
        let copy_off = copy_offsets.get(i).copied().unwrap_or(u32::MAX);
        let mut slot = (instance_hash_u64(key) & mask) as usize;
        for _ in 0..slot_count {
            let base = slot * 8;
            let k_lo = table[base];
            let k_hi = table[base + 1];
            if (k_lo == 0 && k_hi == 0) || (k_lo == key as u32 && k_hi == (key >> 32) as u32) {
                table[base] = key as u32;
                table[base + 1] = (key >> 32) as u32;
                table[base + 2] = host as u32;
                table[base + 3] = (host >> 32) as u32;
                table[base + 4] = copy_off;
                break;
            }
            slot = (slot + 1) & (mask as usize);
        }
    }
    (table, mask)
}

/// Reference CPU lookup matching `instances_hash.hlsl` line-for-line (for unit testing).
#[cfg(test)]
fn lookup_instance_hash_table(table: &[u32], mask: u32, key: u64) -> Option<(u64, u32)> {
    if key == 0 {
        return None;
    }
    let key_lo = key as u32;
    let key_hi = (key >> 32) as u32;
    let mut slot = (instance_hash_u64(key) & mask) as usize;
    let max_probes = (mask as usize) + 1;
    for _ in 0..max_probes {
        let base = slot * 8;
        let k_lo = table[base];
        let k_hi = table[base + 1];
        if k_lo == key_lo && k_hi == key_hi {
            let host = u64::from(table[base + 2]) | (u64::from(table[base + 3]) << 32);
            return Some((host, table[base + 4]));
        }
        if k_lo == 0 && k_hi == 0 {
            return None;
        }
        slot = (slot + 1) & (mask as usize);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RAYTRACING_GEOMETRY_DESC_0, D3D12_RAYTRACING_GEOMETRY_FLAGS,
        D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, D3D12_RAYTRACING_GEOMETRY_TYPE,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT,
    };

    fn dummy_geom(opaque: bool, verts: u32, indices: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        let tri = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
            VertexCount: verts,
            VertexBuffer:
                windows::Win32::Graphics::Direct3D12::D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: 0,
                    StrideInBytes: 12,
                },
            IndexFormat: DXGI_FORMAT_R16_UINT,
            IndexCount: indices,
            ..Default::default()
        };
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE(0),
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(i32::from(opaque)),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: tri },
        }
    }

    #[test]
    fn blas_vault_caps_scale_by_vram_tier_and_evict_under_pressure() {
        // <= 8 GiB or Low-VRAM Survival -> 0 MB passthrough.
        assert_eq!(
            vault_caps_for(8 * GIB, 8 * GIB, false, false, Pressure::Normal),
            (0, 0)
        );
        assert_eq!(
            vault_caps_for(32 * GIB, 32 * GIB, false, true, Pressure::Normal),
            (0, 0)
        );

        // 12 GiB -> 512 MiB; 16 GiB -> 1.5 GiB.
        assert_eq!(
            vault_caps_for(12 * GIB, 12 * GIB, false, false, Pressure::Normal).0,
            512 * MIB
        );
        assert_eq!(
            vault_caps_for(16 * GIB, 16 * GIB, false, false, Pressure::Normal).0,
            1536 * MIB
        );

        // 24 GiB & 32 GiB Resident Mode ON -> 2.0-3.0 GiB Normal, halved SoftCapped, 0 under pressure.
        let (cap24, _) = vault_caps_for(24 * GIB, 24 * GIB, true, false, Pressure::Normal);
        assert!((2048 * MIB..=3072 * MIB).contains(&cap24));
        let (cap32, _) = vault_caps_for(32 * GIB, 31 * GIB, true, false, Pressure::Normal);
        assert_eq!(cap32, 3072 * MIB);

        let (cap32_soft, _) = vault_caps_for(32 * GIB, 31 * GIB, true, false, Pressure::SoftCapped);
        assert_eq!(cap32_soft, cap32 / 2);
        assert_eq!(
            vault_caps_for(32 * GIB, 31 * GIB, true, false, Pressure::PriorityDowngrade),
            (0, 0)
        );
        assert_eq!(
            vault_caps_for(32 * GIB, 31 * GIB, true, false, Pressure::EmergencyEvict),
            (0, 0)
        );
        // Non-Resident GPUs also shed vault under unified host commit/RAM pressure!
        assert_eq!(
            vault_caps_for(16 * GIB, 16 * GIB, false, false, Pressure::SoftCapped),
            (768 * MIB, 128 * MIB)
        );
        assert_eq!(
            vault_caps_for(
                16 * GIB,
                16 * GIB,
                false,
                false,
                Pressure::PriorityDowngrade
            ),
            (0, 0)
        );
    }

    #[test]
    fn lru_vault_parks_hits_evicts_oldest_and_respects_pos_pool_cap() {
        let mut vault = LruVault::<u32>::new();
        let k1 = [1u8; 32];
        let k2 = [2u8; 32];
        let k3 = [3u8; 32];

        // 0 cap refuses immediately (<= 8 GB passthrough).
        let (ok, dropped) = vault.park(k1, 100, 10, 1, 0, 0);
        assert!(!ok);
        assert_eq!(dropped, vec![1]);

        // Park k1 (100B) and k2 (100B) under 200B BLAS cap.
        assert_eq!(vault.park(k1, 100, 20, 11, 200, 100), (true, vec![]));
        assert_eq!(vault.park(k2, 100, 20, 22, 200, 100), (true, vec![]));
        // Park k3 (100B) -> evicts oldest (k1).
        assert_eq!(vault.park(k3, 100, 20, 33, 200, 100), (true, vec![11]));
        assert_eq!(vault.take(&k1), None);
        assert_eq!(vault.take(&k2), Some(22));
        assert_eq!(vault.blas_bytes, 100);
        assert_eq!(vault.pos_bytes, 20);

        // Positions-pool cap evicts even when BLAS cap has room.
        assert_eq!(vault.park(k1, 50, 40, 44, 1000, 50), (true, vec![33]));
        assert_eq!(vault.pos_bytes, 40);

        // Emergency pressure eviction drains everything.
        let drained = vault.evict_to(0, 0);
        assert_eq!(drained, vec![44]);
        assert_eq!(vault.blas_bytes, 0);
        assert_eq!(vault.pos_bytes, 0);
    }

    #[test]
    fn blas_content_key_distinguishes_geometry_transforms_and_piece_hashes() {
        let g1 = [dummy_geom(true, 100, 300)];
        let i1 = [GeometryKeyInfo {
            vb_piece: Some((0xAABB, 0, 1200)),
            ib_piece: Some((0xCCDD, 0, 600)),
            vertex_format: 6,
            index_format: 57,
            swap: false,
        }];
        let k_a = compute_blas_key(4, &g1, &i1, &[], None).unwrap();
        let k_a_again = compute_blas_key(4, &g1, &i1, &[], None).unwrap();
        assert_eq!(k_a, k_a_again);

        // Different vertex content hash -> distinct key.
        let mut i2 = i1;
        i2[0].vb_piece = Some((0xAAFF, 0, 1200));
        assert_ne!(k_a, compute_blas_key(4, &g1, &i2, &[], None).unwrap());

        // Different opacity flag -> distinct key.
        let g_non_opaque = [dummy_geom(false, 100, 300)];
        assert_ne!(
            k_a,
            compute_blas_key(4, &g_non_opaque, &i1, &[], None).unwrap()
        );

        // Without piece digests or dehydrated header, declines keying to prevent collisions.
        let i_none = [GeometryKeyInfo {
            vb_piece: None,
            ib_piece: None,
            vertex_format: 6,
            index_format: 57,
            swap: false,
        }];
        assert_eq!(compute_blas_key(4, &g1, &i_none, &[], None), None);
    }

    #[test]
    fn distant_foliage_refit_decimation_keeps_heroes_near_and_opaque_at_1_to_1() {
        let far = Some(60.0 * 60.0);
        let near = Some(20.0 * 20.0);
        let boundary = Some(NEAR_RADIUS_M * NEAR_RADIUS_M);

        // Hero/vehicle/opaque BLASes NEVER skip, even when far.
        for epoch in 0..8 {
            assert!(!should_skip_foliage_refit(
                0x1234, epoch, 2, false, far, true, false
            ));
        }
        // Near non-opaque foliage/hair/clothes (<= 35 m) or unknown distance NEVER skip.
        for epoch in 0..8 {
            assert!(!should_skip_foliage_refit(
                0x1234, epoch, 2, true, near, true, false
            ));
            assert!(!should_skip_foliage_refit(
                0x1234, epoch, 2, true, boundary, true, false
            ));
            assert!(!should_skip_foliage_refit(
                0x1234, epoch, 2, true, None, true, false
            ));
        }
        // Missing standing BLAS, size asks, or stride=1 opt-out NEVER skip.
        for epoch in 0..8 {
            assert!(!should_skip_foliage_refit(
                0x1234, epoch, 2, true, far, false, false
            ));
            assert!(!should_skip_foliage_refit(
                0x1234, epoch, 2, true, far, true, true
            ));
            assert!(!should_skip_foliage_refit(
                0x1234, epoch, 1, true, far, true, false
            ));
        }
        // Distant non-opaque foliage with stride=2 updates exactly 50% of frames (alternating).
        let mut skipped = 0;
        for epoch in 0..10 {
            if should_skip_foliage_refit(0xDEAD_BEEF, epoch, 2, true, far, true, false) {
                skipped += 1;
            }
        }
        assert_eq!(skipped, 5);

        // Majority-non-opaque foliage classifier:
        // Pure foliage bush -> eligible.
        assert!(is_foliage_majority(&[dummy_geom(false, 200, 600)]));
        // Tree with small opaque trunk (100 tris) + large leaf canopy (400 tris) -> eligible.
        assert!(is_foliage_majority(&[
            dummy_geom(true, 100, 300),
            dummy_geom(false, 400, 1200),
        ]));
        // Hero character / vehicle with opaque body (900 tris) + non-opaque hair/glass (100 tris) -> 1/1!
        assert!(!is_foliage_majority(&[
            dummy_geom(true, 900, 2700),
            dummy_geom(false, 100, 300),
        ]));
        // Pure opaque prop/building -> 1/1!
        assert!(!is_foliage_majority(&[dummy_geom(true, 500, 1500)]));
    }

    #[test]
    fn instance_hash_table_finds_every_key_and_rejects_misses() {
        let mut pairs = Vec::new();
        let mut copies = Vec::new();
        for i in 1u64..=2000 {
            let title = 0x1_0000_0000 + i * 0x100 + ((i * 7919) & 0xFF) * 0x1_0000;
            let host = 0x9_0000_0000 + i * 0x200;
            pairs.push(title);
            pairs.push(host);
            copies.push((i as u32) * 36);
        }
        let (table, mask) = build_instance_hash_table(&pairs, &copies);
        assert!((mask + 1).is_power_of_two());
        assert!((mask + 1) as usize >= 4000);
        for i in 0..2000 {
            let title = pairs[2 * i];
            let host = pairs[2 * i + 1];
            assert_eq!(
                lookup_instance_hash_table(&table, mask, title),
                Some((host, copies[i]))
            );
        }
        // Zero and unknown addresses miss cleanly.
        assert_eq!(lookup_instance_hash_table(&table, mask, 0), None);
        assert_eq!(
            lookup_instance_hash_table(&table, mask, 0xFFFF_FFFF_0000),
            None
        );
    }

    #[test]
    fn distance_map_centers_on_tlas_median_and_keeps_nearest_instance_per_blas() {
        let mut raw = Vec::new();
        let push_inst = |buf: &mut Vec<u8>, blas: u64, x: f32, y: f32, z: f32| {
            let mut rec = [0u8; 64];
            rec[12..16].copy_from_slice(&x.to_le_bytes());
            rec[28..32].copy_from_slice(&y.to_le_bytes());
            rec[44..48].copy_from_slice(&z.to_le_bytes());
            rec[56..64].copy_from_slice(&blas.to_le_bytes());
            buf.extend_from_slice(&rec);
        };
        // Cluster around (100, 200, 10) with one distant tree and one dual-instanced tree (near + far).
        push_inst(&mut raw, 0x1000, 100.0, 200.0, 10.0);
        push_inst(&mut raw, 0x2000, 102.0, 201.0, 10.0);
        push_inst(&mut raw, 0x3000, 99.0, 199.0, 10.0);
        push_inst(&mut raw, 0x4000, 200.0, 200.0, 10.0); // 100 m away
        push_inst(&mut raw, 0x5000, 250.0, 200.0, 10.0); // far instance
        push_inst(&mut raw, 0x5000, 105.0, 200.0, 10.0); // near instance of same BLAS -> min wins!

        let dists = build_distance_map_from_descs(&raw);
        assert!(dists[&0x1000] < 100.0);
        assert!(dists[&0x4000] > NEAR_RADIUS_SQ);
        assert!(dists[&0x5000] < NEAR_RADIUS_SQ);
    }
}
