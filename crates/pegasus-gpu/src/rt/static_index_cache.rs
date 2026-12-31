//! Phase 4A `static-index-decode`: cache decoded `R16_UINT` meshlet index
//! buffers at full `ALLOW_UPDATE` BLAS build keyed by BLAS GPU VA, and reuse
//! them across every subsequent `PERFORM_UPDATE` refit without re-running the
//! packed-index compute decode shader.
//!
//! # Soundness & Retirement Invariants
//! - DXR `PERFORM_UPDATE` legally guarantees identical geometry count, index
//!   format, index count, and index values as the full build.
//! - Every lookup STILL validates exact `(geometry_index, source_gpu, bias,
//!   triangles, swap_corners)` parity for every packed stream; any mismatch
//!   treats the lookup as a miss and retires the stale entry immediately.
//! - Entries are unconditionally retired on:
//!   1. Full BLAS rebuild (`!PERFORM_UPDATE`)
//!   2. BLAS compaction or copy (`copied` / `blas_compact`)
//!   3. Rehydrate (`rehydrated`)
//!   4. BLAS free or block/arena release (`ended`, `released`, `freed`)
//!   5. High VRAM pressure (`trim_to_pressure`)
//! - Retired host D3D12 buffers go through `crate::host::retire` so in-flight
//!   GPU command lists remain live until fence completion.
//! - Diagnostic opt-out: `PEGASUS_STATIC_INDEX_DECODE=0` (or `off`/`false`).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::resident::Pressure;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Diagnostic opt-out parser for `PEGASUS_STATIC_INDEX_DECODE` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether refit decoded-index caching is enabled.
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_STATIC_INDEX_DECODE").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "rt/static_index_cache: BLAS refit decoded R16_UINT index cache policy"
        );
        on
    })
}

/// Computes the VRAM byte cap for cached decoded R16_UINT index buffers across
/// all PC GPU tiers (`8 GB` AnvilSim -> `64 MiB`, `12–16 GB` -> `192 MiB`,
/// `>= 20 GB` -> `384 MiB`), shedding cleanly under VRAM pressure.
#[inline]
pub(crate) const fn cache_cap_for(
    dedicated_vram: u64,
    low_vram: bool,
    vram_pressure: Pressure,
) -> u64 {
    match vram_pressure {
        Pressure::EmergencyEvict => 0,
        Pressure::PriorityDowngrade => {
            if low_vram || dedicated_vram < 10 * GIB {
                0
            } else {
                32 * MIB
            }
        }
        Pressure::SoftCapped => {
            if low_vram || dedicated_vram < 10 * GIB {
                16 * MIB
            } else if dedicated_vram < 20 * GIB {
                64 * MIB
            } else {
                128 * MIB
            }
        }
        Pressure::Normal => {
            if low_vram || (dedicated_vram != 0 && dedicated_vram < 10 * GIB) {
                64 * MIB
            } else if dedicated_vram != 0 && dedicated_vram < 20 * GIB {
                192 * MIB
            } else {
                384 * MIB
            }
        }
    }
}

/// Exact descriptor of one packed meshlet index stream cached inside a BLAS's
/// decoded `R16_UINT` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CachedStreamSpec {
    pub(crate) geometry: usize,
    pub(crate) source: u64,
    pub(crate) bias: u32,
    pub(crate) triangles: u32,
    pub(crate) swap_corners: bool,
    pub(crate) decoded_gpu: u64,
}

/// One cached decoded `R16_UINT` index buffer owned for an `ALLOW_UPDATE` BLAS.
pub(crate) struct CachedBlasIndices<B> {
    pub(crate) buffer: B,
    pub(crate) total_bytes: u64,
    pub(crate) streams: Vec<CachedStreamSpec>,
    last_used: u64,
}

/// Cumulative telemetry snapshot for `static-index-decode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StaticIndexCacheStats {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) mismatch_invalidations: u64,
    pub(crate) dispatches_saved: u64,
    pub(crate) inserts: u64,
    pub(crate) retirements: u64,
    pub(crate) lru_evictions: u64,
    pub(crate) live_entries: usize,
    pub(crate) live_bytes: u64,
}

/// Pure, GPU-independent BLAS decoded-index cache parameterized on buffer type `B`
/// (`ID3D12Resource` in production, lightweight test token in unit tests).
pub(crate) struct StaticIndexCache<B> {
    entries: HashMap<u64, CachedBlasIndices<B>>,
    live_bytes: u64,
    clock: u64,
    hits: u64,
    misses: u64,
    mismatch_invalidations: u64,
    dispatches_saved: u64,
    inserts: u64,
    retirements: u64,
    lru_evictions: u64,
}

impl<B> Default for StaticIndexCache<B> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            live_bytes: 0,
            clock: 0,
            hits: 0,
            misses: 0,
            mismatch_invalidations: 0,
            dispatches_saved: 0,
            inserts: 0,
            retirements: 0,
            lru_evictions: 0,
        }
    }
}

impl<B: Clone> StaticIndexCache<B> {
    /// Looks up cached decoded `R16_UINT` GPU addresses for a `PERFORM_UPDATE`
    /// refit of `blas_va`, verifying exact parity for every packed stream.
    ///
    /// Returns `Ok(Some((buffer, decoded_gpus)))` on a verified hit.
    /// Returns `Ok(None)` on a cold miss.
    /// Returns `Err(retired_buffer)` when a cached entry existed at `blas_va`
    /// but mismatched geometry/triangle/source parameters (caller retires buffer).
    pub(crate) fn lookup_refit(
        &mut self,
        blas_va: u64,
        expected_streams: &[(usize, u64, u32, u32, bool)],
    ) -> Result<Option<(B, Vec<(usize, u64)>)>, B> {
        if blas_va == 0 || expected_streams.is_empty() {
            return Ok(None);
        }
        let matches = match self.entries.get(&blas_va) {
            None => {
                self.misses += 1;
                return Ok(None);
            }
            Some(entry) => {
                entry.streams.len() == expected_streams.len()
                    && entry.streams.iter().zip(expected_streams).all(
                        |(s, &(geom, src, bias, tris, swap))| {
                            s.geometry == geom
                                && s.source == src
                                && s.bias == bias
                                && s.triangles == tris
                                && s.swap_corners == swap
                        },
                    )
            }
        };
        if !matches {
            self.misses += 1;
            self.mismatch_invalidations += 1;
            let stale = self
                .entries
                .remove(&blas_va)
                .expect("entry checked present");
            self.live_bytes = self.live_bytes.saturating_sub(stale.total_bytes);
            self.retirements += 1;
            return Err(stale.buffer);
        }
        self.clock = self.clock.wrapping_add(1);
        let entry = self
            .entries
            .get_mut(&blas_va)
            .expect("entry checked present");
        entry.last_used = self.clock;
        self.hits += 1;
        self.dispatches_saved += entry.streams.len() as u64;
        let out_addrs: Vec<(usize, u64)> = entry
            .streams
            .iter()
            .map(|s| (s.geometry, s.decoded_gpu))
            .collect();
        Ok(Some((entry.buffer.clone(), out_addrs)))
    }

    /// Inserts a newly decoded `R16_UINT` buffer for full `ALLOW_UPDATE` BLAS
    /// build `blas_va`, returning any evicted/replaced buffers to retire.
    pub(crate) fn insert(
        &mut self,
        blas_va: u64,
        buffer: B,
        total_bytes: u64,
        streams: Vec<CachedStreamSpec>,
        cap_bytes: u64,
    ) -> Vec<B> {
        let mut retired = Vec::new();
        if let Some(old) = self.retire(blas_va) {
            retired.push(old);
        }
        if blas_va == 0 || total_bytes == 0 || streams.is_empty() || total_bytes > cap_bytes {
            retired.push(buffer);
            return retired;
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            blas_va,
            CachedBlasIndices {
                buffer,
                total_bytes,
                streams,
                last_used: self.clock,
            },
        );
        self.live_bytes = self.live_bytes.saturating_add(total_bytes);
        self.inserts += 1;
        retired.extend(self.evict_to_cap(cap_bytes));
        retired
    }

    /// Retires the cached buffer for `blas_va`, if any.
    pub(crate) fn retire(&mut self, blas_va: u64) -> Option<B> {
        let removed = self.entries.remove(&blas_va)?;
        self.live_bytes = self.live_bytes.saturating_sub(removed.total_bytes);
        self.retirements += 1;
        Some(removed.buffer)
    }

    /// Retires every cached entry whose BLAS VA lies in `[start, end)`.
    pub(crate) fn retire_range(&mut self, start: u64, end: u64) -> Vec<B> {
        if start >= end || self.entries.is_empty() {
            return Vec::new();
        }
        let victims: Vec<u64> = self
            .entries
            .keys()
            .copied()
            .filter(|&va| va >= start && va < end)
            .collect();
        let mut retired = Vec::with_capacity(victims.len());
        for va in victims {
            if let Some(buf) = self.retire(va) {
                retired.push(buf);
            }
        }
        retired
    }

    /// Evicts oldest-used entries until `live_bytes <= cap_bytes`.
    pub(crate) fn evict_to_cap(&mut self, cap_bytes: u64) -> Vec<B> {
        let mut retired = Vec::new();
        while self.live_bytes > cap_bytes {
            let Some((&victim_va, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used) else {
                break;
            };
            if let Some(entry) = self.entries.remove(&victim_va) {
                self.live_bytes = self.live_bytes.saturating_sub(entry.total_bytes);
                self.lru_evictions += 1;
                self.retirements += 1;
                retired.push(entry.buffer);
            }
        }
        retired
    }

    #[allow(dead_code)]
    pub(crate) fn stats(&self) -> StaticIndexCacheStats {
        StaticIndexCacheStats {
            hits: self.hits,
            misses: self.misses,
            mismatch_invalidations: self.mismatch_invalidations,
            dispatches_saved: self.dispatches_saved,
            inserts: self.inserts,
            retirements: self.retirements,
            lru_evictions: self.lru_evictions,
            live_entries: self.entries.len(),
            live_bytes: self.live_bytes,
        }
    }
}

struct SendRes(ID3D12Resource);
impl Clone for SendRes {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
// SAFETY: `ID3D12Resource` COM interfaces are free-threaded.
unsafe impl Send for SendRes {}

static GLOBAL_CACHE: OnceLock<Mutex<StaticIndexCache<SendRes>>> = OnceLock::new();

fn global_cache() -> &'static Mutex<StaticIndexCache<SendRes>> {
    GLOBAL_CACHE.get_or_init(|| Mutex::new(StaticIndexCache::default()))
}

fn active_cap_bytes() -> u64 {
    cache_cap_for(
        crate::resident::last_dedicated_vram(),
        crate::low_vram::is_active(),
        crate::resident::vram_pressure(),
    )
}

/// Looks up cached decoded `R16_UINT` indices for a `PERFORM_UPDATE` refit BLAS.
pub(super) fn lookup_refit(
    blas_va: u64,
    expected_streams: &[(usize, u64, u32, u32, bool)],
) -> Option<(ID3D12Resource, Vec<(usize, u64)>)> {
    if !is_enabled() || blas_va == 0 || expected_streams.is_empty() {
        return None;
    }
    let result = {
        let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.lookup_refit(blas_va, expected_streams)
    };
    match result {
        Ok(Some((buf, addrs))) => Some((buf.0, addrs)),
        Ok(None) => None,
        Err(stale) => {
            crate::host::retire(stale.0);
            None
        }
    }
}

/// Inserts a newly decoded `R16_UINT` buffer for an `ALLOW_UPDATE` full BLAS build.
pub(super) fn insert_full_build(
    blas_va: u64,
    buffer: ID3D12Resource,
    total_bytes: u64,
    streams: Vec<CachedStreamSpec>,
) {
    if !is_enabled() {
        return;
    }
    let cap = active_cap_bytes();
    let retired = {
        let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.insert(blas_va, SendRes(buffer), total_bytes, streams, cap)
    };
    for buf in retired {
        crate::host::retire(buf.0);
    }
}

/// Retires any cached decoded index buffer for BLAS `blas_va`.
pub(super) fn retire(blas_va: u64) {
    if GLOBAL_CACHE.get().is_none() || blas_va == 0 {
        return;
    }
    let gone = {
        let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.retire(blas_va)
    };
    if let Some(buf) = gone {
        crate::host::retire(buf.0);
    }
}

/// Retires all cached decoded index buffers whose BLAS VA lies in `[start, end)`.
pub(super) fn retire_range(start: u64, end: u64) {
    if GLOBAL_CACHE.get().is_none() || start >= end {
        return;
    }
    let retired = {
        let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.retire_range(start, end)
    };
    for buf in retired {
        crate::host::retire(buf.0);
    }
}

/// Trims cached decoded index buffers to the current VRAM pressure budget.
pub(crate) fn trim_to_pressure() {
    if GLOBAL_CACHE.get().is_none() {
        return;
    }
    let cap = active_cap_bytes();
    let retired = {
        let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.evict_to_cap(cap)
    };
    for buf in retired {
        crate::host::retire(buf.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(geom: usize, src: u64, tris: u32, swap: bool, gpu: u64) -> CachedStreamSpec {
        CachedStreamSpec {
            geometry: geom,
            source: src,
            bias: 0,
            triangles: tris,
            swap_corners: swap,
            decoded_gpu: gpu,
        }
    }

    #[test]
    fn static_index_cache_hits_on_refit_and_saves_decode_dispatches() {
        let mut cache: StaticIndexCache<u32> = StaticIndexCache::default();
        let blas = 0x1_0000_0000u64;
        let retired = cache.insert(
            blas,
            101,
            4096,
            vec![
                spec(0, 0xA000, 300, false, 0x5000_0000),
                spec(1, 0xB000, 120, true, 0x5000_0800),
            ],
            64 * MIB,
        );
        assert!(retired.is_empty());

        // Matching PERFORM_UPDATE refit hits cleanly and returns both cached R16_UINT GPU VAs.
        let hit = cache
            .lookup_refit(
                blas,
                &[(0, 0xA000, 0, 300, false), (1, 0xB000, 0, 120, true)],
            )
            .expect("no mismatch")
            .expect("cache hit");
        assert_eq!(hit.0, 101);
        assert_eq!(hit.1, vec![(0, 0x5000_0000), (1, 0x5000_0800)]);

        // Second refit frame hits again.
        let hit2 = cache
            .lookup_refit(
                blas,
                &[(0, 0xA000, 0, 300, false), (1, 0xB000, 0, 120, true)],
            )
            .unwrap()
            .unwrap();
        assert_eq!(hit2.0, 101);

        let st = cache.stats();
        assert_eq!(st.hits, 2);
        assert_eq!(st.dispatches_saved, 4);
        assert_eq!(st.live_entries, 1);
        assert_eq!(st.live_bytes, 4096);
    }

    #[test]
    fn static_index_cache_invalidates_on_mismatch_rebuild_compaction_free_and_aliasing() {
        let mut cache: StaticIndexCache<u32> = StaticIndexCache::default();
        let blas_a = 0x2_0000_0000u64;
        let blas_b = 0x2_0001_0000u64;
        let blas_c = 0x2_0002_0000u64;

        cache.insert(
            blas_a,
            1,
            2048,
            vec![spec(0, 0x1000, 64, false, 0x9000)],
            64 * MIB,
        );
        cache.insert(
            blas_b,
            2,
            2048,
            vec![spec(0, 0x2000, 64, false, 0xA000)],
            64 * MIB,
        );
        cache.insert(
            blas_c,
            3,
            2048,
            vec![spec(0, 0x3000, 64, false, 0xB000)],
            64 * MIB,
        );

        // 1. Triangle count / swap mismatch -> automatic Err(retired_buf) + removed!
        let mismatch = cache.lookup_refit(blas_a, &[(0, 0x1000, 0, 65, false)]);
        assert_eq!(mismatch, Err(1));
        assert_eq!(cache.stats().mismatch_invalidations, 1);
        assert_eq!(
            cache.lookup_refit(blas_a, &[(0, 0x1000, 0, 64, false)]),
            Ok(None)
        );

        // 2. Full rebuild at same VA (aliasing): replaces old buffer and returns it for retirement.
        let replaced = cache.insert(
            blas_b,
            22,
            4096,
            vec![spec(0, 0x2200, 128, true, 0xAA00)],
            64 * MIB,
        );
        assert_eq!(replaced, vec![2]);
        // Old geometry against aliased VA cannot hit!
        assert_eq!(
            cache.lookup_refit(blas_b, &[(0, 0x2000, 0, 64, false)]),
            Err(22)
        );

        // 3. Re-insert blas_a and blas_b, then retire_range frees ONLY [0x2_0000_0000..0x2_0002_0000).
        cache.insert(
            blas_a,
            10,
            1024,
            vec![spec(0, 0x1000, 64, false, 0x9000)],
            64 * MIB,
        );
        cache.insert(
            blas_b,
            20,
            1024,
            vec![spec(0, 0x2000, 64, false, 0xA000)],
            64 * MIB,
        );
        let mut range_freed = cache.retire_range(0x2_0000_0000, 0x2_0002_0000);
        range_freed.sort_unstable();
        assert_eq!(range_freed, vec![10, 20]);
        // Neighbor blas_c at 0x2_0002_0000 survived untouched!
        assert!(
            cache
                .lookup_refit(blas_c, &[(0, 0x3000, 0, 64, false)])
                .unwrap()
                .is_some()
        );

        // 4. Single retire (compaction / rehydrate / free) removes blas_c cleanly.
        assert_eq!(cache.retire(blas_c), Some(3));
        assert_eq!(cache.stats().live_entries, 0);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    #[test]
    fn static_index_cache_enforces_lru_cap_and_pressure_caps_across_gpu_tiers() {
        assert_eq!(cache_cap_for(8 * GIB, true, Pressure::Normal), 64 * MIB);
        assert_eq!(cache_cap_for(8 * GIB, true, Pressure::SoftCapped), 16 * MIB);
        assert_eq!(cache_cap_for(8 * GIB, true, Pressure::PriorityDowngrade), 0);
        assert_eq!(cache_cap_for(32 * GIB, false, Pressure::Normal), 384 * MIB);
        assert_eq!(cache_cap_for(32 * GIB, false, Pressure::EmergencyEvict), 0);

        let mut cache: StaticIndexCache<u32> = StaticIndexCache::default();
        cache.insert(0x100, 1, 1000, vec![spec(0, 1, 10, false, 1)], 2500);
        cache.insert(0x200, 2, 1000, vec![spec(0, 2, 10, false, 2)], 2500);
        // Touch 0x100 so 0x200 becomes LRU victim.
        assert!(
            cache
                .lookup_refit(0x100, &[(0, 1, 0, 10, false)])
                .unwrap()
                .is_some()
        );
        // Inserting 1000 B pushes live to 3000 > 2500 -> evicts 0x200!
        let evicted = cache.insert(0x300, 3, 1000, vec![spec(0, 3, 10, false, 3)], 2500);
        assert_eq!(evicted, vec![2]);
        assert_eq!(cache.stats().live_bytes, 2000);
        assert_eq!(cache.stats().lru_evictions, 1);

        // Emergency trim drains everything.
        let mut drained = cache.evict_to_cap(0);
        drained.sort_unstable();
        assert_eq!(drained, vec![1, 3]);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    #[test]
    fn static_index_cache_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("FALSE")));
    }
}
