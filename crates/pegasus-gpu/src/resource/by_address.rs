//! Pass 29C-1 (*Project Phoenix*): O(1) Shard-Indexed Direct `HostTextureHandle`
//! Cache & Address Lookup Tables (`TARGETS_AT`, `ADDRESSED`, `TEXTURES`, `BUFFERS`).
//!
//! Eliminates hot-path global `Mutex<BTreeMap>` / `Mutex<BTreeSet>` contention
//! across all recording threads via:
//! 1. **Compact generational [`HostTextureHandle`]** (`(generation: u32, slot: u32)`)
//!    backed by a flat generational slab so stale handles after release/reuse
//!    can never alias a newer texture object.
//! 2. **64-way cache-line-aligned shards (`#[repr(align(64))]`)** with exact-on-miss
//!    per-shard 64-bit Bloom bitmasks (`AtomicU64`) — rejecting non-target /
//!    non-addressed texture queries in **1 lock-free atomic load** with zero
//!    false negatives and serving hits via shared `RwLock` + `FastMap` in O(1).
//! 3. **Direct RAGE owner/placed registration (`0x0193_DE10` & `0x01E8_6440`)**
//!    binding `grcTexture*` pointers straight to their [`HostTextureHandle`].
//! 4. **Zero-regression kill-switch (`PEGASUS_DIRECT_TEX_HANDLES=0`)** falling
//!    back cleanly to legacy global `BTreeMap`/`BTreeSet` tables while leaving
//!    `crate::texheap` (D3D12MA 64 MiB pooling) completely untouched.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use crate::host::{FastMap, FastSet};

use super::*;

/// Number of cache-line-aligned shards in each O(1) direct texture index.
const SHARDS: usize = 64;

/// Compact generational handle referencing a live title texture slot in the
/// direct handle slab. Encodes `(generation << 32) | slot_index`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct HostTextureHandle(u64);

impl HostTextureHandle {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn new(slot: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | (slot as u64))
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        (self.0 >> 32) != 0
    }

    #[inline]
    pub const fn slot(self) -> u32 {
        self.0 as u32
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Snapshot metadata resolved from a valid [`HostTextureHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectTextureInfo {
    pub resource_key: usize,
    pub guest_va: u64,
    pub is_host_target: bool,
}

#[inline]
const fn mix_u64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

/// Maps a texture guest VA (typically 256 B / 4 KiB / 64 KiB aligned) into
/// `(shard_index 0..64, bloom_bit_mask 1u64 << 0..64)`.
#[inline]
const fn addr_shard_and_bit(addr: u64) -> (usize, u64) {
    let h = mix_u64(addr >> 4);
    let shard = (h as usize) & (SHARDS - 1);
    let bit = 1u64 << ((h >> 6) & 63);
    (shard, bit)
}

/// Maps a COM `Resource` pointer key into `(shard_index 0..64, bloom_bit_mask)`.
#[inline]
const fn key_shard_and_bit(key: usize) -> (usize, u64) {
    let h = mix_u64((key as u64) >> 3);
    let shard = (h as usize) & (SHARDS - 1);
    let bit = 1u64 << ((h >> 6) & 63);
    (shard, bit)
}

// === Generational Direct Handle Slab ===

#[derive(Clone, Copy)]
struct HandleSlot {
    generation: u32,
    resource_key: usize,
    guest_va: u64,
    is_host_target: bool,
}

#[derive(Default)]
struct HandleSlabInner {
    slots: Vec<HandleSlot>,
    free_list: Vec<u32>,
    by_resource: FastMap<usize, HostTextureHandle>,
}

struct DirectHandleSlab {
    inner: RwLock<Option<HandleSlabInner>>,
}

impl DirectHandleSlab {
    const fn new() -> Self {
        Self {
            inner: RwLock::new(None),
        }
    }

    fn alloc(&self, resource_key: usize, guest_va: u64, desc: ResourceDesc) -> HostTextureHandle {
        let is_host_target = !fills(&desc);
        let mut opt = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        let guard = opt.get_or_insert_with(HandleSlabInner::default);
        if let Some(&existing) = guard.by_resource.get(&resource_key) {
            return existing;
        }
        let handle = if let Some(idx) = guard.free_list.pop() {
            let slot = &mut guard.slots[idx as usize];
            let next_gen = slot.generation.wrapping_add(1).max(1);
            *slot = HandleSlot {
                generation: next_gen,
                resource_key,
                guest_va,
                is_host_target,
            };
            HostTextureHandle::new(idx, next_gen)
        } else {
            let idx = guard.slots.len() as u32;
            let init_gen = 1u32;
            guard.slots.push(HandleSlot {
                generation: init_gen,
                resource_key,
                guest_va,
                is_host_target,
            });
            HostTextureHandle::new(idx, init_gen)
        };
        guard.by_resource.insert(resource_key, handle);
        handle
    }

    fn free_by_resource(&self, resource_key: usize) -> Option<HostTextureHandle> {
        let mut opt = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        let guard = opt.as_mut()?;
        let handle = guard.by_resource.remove(&resource_key)?;
        let idx = handle.slot() as usize;
        if let Some(slot) = guard.slots.get_mut(idx)
            && slot.generation == handle.generation()
        {
            slot.generation = slot.generation.wrapping_add(1).max(1);
            slot.resource_key = 0;
            guard.free_list.push(handle.slot());
        }
        Some(handle)
    }

    fn handle_of_resource(&self, resource_key: usize) -> Option<HostTextureHandle> {
        let opt = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        opt.as_ref()?.by_resource.get(&resource_key).copied()
    }

    fn resolve(&self, handle: HostTextureHandle) -> Option<DirectTextureInfo> {
        if !handle.is_valid() {
            return None;
        }
        let opt = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        let guard = opt.as_ref()?;
        let slot = guard.slots.get(handle.slot() as usize)?;
        if slot.generation != handle.generation() || slot.resource_key == 0 {
            return None;
        }
        Some(DirectTextureInfo {
            resource_key: slot.resource_key,
            guest_va: slot.guest_va,
            is_host_target: slot.is_host_target,
        })
    }
}

static HANDLE_SLAB: DirectHandleSlab = DirectHandleSlab::new();

// === 64-Way Cache-Line-Aligned Sharded Indexes ===

#[derive(Clone, Copy)]
struct TargetEntry {
    resource_key: usize,
    handle: HostTextureHandle,
    desc: ResourceDesc,
}

#[repr(align(64))]
struct TargetShard {
    /// Exact-on-miss 64-bit presence filter: bit is always 1 for every live key
    /// in `map`; a 0 bit guarantees absence in 1 lock-free atomic load.
    bloom: AtomicU64,
    map: RwLock<Option<FastMap<u64, TargetEntry>>>,
}

impl TargetShard {
    const fn new() -> Self {
        Self {
            bloom: AtomicU64::new(0),
            map: RwLock::new(None),
        }
    }

    fn insert(&self, addr: u64, entry: TargetEntry) {
        let (_, bit) = addr_shard_and_bit(addr);
        let mut guard = self.map.write().unwrap_or_else(PoisonError::into_inner);
        guard
            .get_or_insert_with(FastMap::default)
            .insert(addr, entry);
        self.bloom.fetch_or(bit, Ordering::Release);
    }

    fn remove_if_key(&self, addr: u64, expected_key: usize) -> bool {
        let (_, bit) = addr_shard_and_bit(addr);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return false;
        }
        let mut guard = self.map.write().unwrap_or_else(PoisonError::into_inner);
        let Some(map) = guard.as_mut() else {
            return false;
        };
        if map
            .get(&addr)
            .is_some_and(|e| e.resource_key == expected_key)
        {
            map.remove(&addr);
            let rebuilt = map
                .keys()
                .fold(0u64, |acc, &k| acc | addr_shard_and_bit(k).1);
            self.bloom.store(rebuilt, Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline]
    fn get(&self, addr: u64) -> Option<TargetEntry> {
        let (_, bit) = addr_shard_and_bit(addr);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return None;
        }
        let guard = self.map.read().unwrap_or_else(PoisonError::into_inner);
        guard.as_ref()?.get(&addr).copied()
    }

    #[inline]
    fn contains(&self, addr: u64) -> bool {
        self.get(addr).is_some()
    }
}

#[repr(align(64))]
struct AddressedShard {
    bloom: AtomicU64,
    map: RwLock<Option<FastMap<u64, Vec<usize>>>>,
}

impl AddressedShard {
    const fn new() -> Self {
        Self {
            bloom: AtomicU64::new(0),
            map: RwLock::new(None),
        }
    }

    fn push(&self, addr: u64, object_key: usize) {
        let (_, bit) = addr_shard_and_bit(addr);
        let mut guard = self.map.write().unwrap_or_else(PoisonError::into_inner);
        guard
            .get_or_insert_with(FastMap::default)
            .entry(addr)
            .or_default()
            .push(object_key);
        self.bloom.fetch_or(bit, Ordering::Release);
    }

    fn remove_key(&self, addr: u64, object_key: usize) -> bool {
        let (_, bit) = addr_shard_and_bit(addr);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return false;
        }
        let mut guard = self.map.write().unwrap_or_else(PoisonError::into_inner);
        let Some(map) = guard.as_mut() else {
            return false;
        };
        let now_empty = map.get_mut(&addr).is_some_and(|list| {
            list.retain(|&o| o != object_key);
            list.is_empty()
        });
        if now_empty {
            map.remove(&addr);
            let rebuilt = map
                .keys()
                .fold(0u64, |acc, &k| acc | addr_shard_and_bit(k).1);
            self.bloom.store(rebuilt, Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline]
    fn contains(&self, addr: u64) -> bool {
        let (_, bit) = addr_shard_and_bit(addr);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return false;
        }
        let guard = self.map.read().unwrap_or_else(PoisonError::into_inner);
        guard.as_ref().is_some_and(|m| m.contains_key(&addr))
    }

    #[inline]
    fn with_objects<R>(&self, addr: u64, f: impl FnOnce(&[usize]) -> R) -> R {
        let (_, bit) = addr_shard_and_bit(addr);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return f(&[]);
        }
        let guard = self.map.read().unwrap_or_else(PoisonError::into_inner);
        let slice = guard
            .as_ref()
            .and_then(|m| m.get(&addr))
            .map_or(&[][..], Vec::as_slice);
        f(slice)
    }
}

#[repr(align(64))]
struct LiveTextureShard {
    bloom: AtomicU64,
    set: RwLock<Option<FastSet<usize>>>,
}

impl LiveTextureShard {
    const fn new() -> Self {
        Self {
            bloom: AtomicU64::new(0),
            set: RwLock::new(None),
        }
    }

    fn insert(&self, key: usize) {
        let (_, bit) = key_shard_and_bit(key);
        let mut guard = self.set.write().unwrap_or_else(PoisonError::into_inner);
        guard.get_or_insert_with(FastSet::default).insert(key);
        self.bloom.fetch_or(bit, Ordering::Release);
    }

    fn remove(&self, key: usize) {
        let (_, bit) = key_shard_and_bit(key);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return;
        }
        let mut guard = self.set.write().unwrap_or_else(PoisonError::into_inner);
        let Some(set) = guard.as_mut() else {
            return;
        };
        if set.remove(&key) {
            let rebuilt = set
                .iter()
                .fold(0u64, |acc, &k| acc | key_shard_and_bit(k).1);
            self.bloom.store(rebuilt, Ordering::Release);
        }
    }

    #[inline]
    fn with_if_alive<R>(&self, key: usize, f: impl FnOnce() -> R) -> Option<R> {
        let (_, bit) = key_shard_and_bit(key);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return None;
        }
        let guard = self.set.read().unwrap_or_else(PoisonError::into_inner);
        guard.as_ref().is_some_and(|s| s.contains(&key)).then(f)
    }
}

#[repr(align(64))]
struct BufferShard {
    bloom: AtomicU64,
    map: RwLock<Option<FastMap<usize, (u64, u64)>>>,
}

impl BufferShard {
    const fn new() -> Self {
        Self {
            bloom: AtomicU64::new(0),
            map: RwLock::new(None),
        }
    }

    fn insert(&self, key: usize, span: (u64, u64)) -> bool {
        let (_, bit) = key_shard_and_bit(key);
        let mut guard = self.map.write().unwrap_or_else(PoisonError::into_inner);
        let is_new = guard
            .get_or_insert_with(FastMap::default)
            .insert(key, span)
            .is_none();
        self.bloom.fetch_or(bit, Ordering::Release);
        is_new
    }

    fn remove(&self, key: usize) -> bool {
        let (_, bit) = key_shard_and_bit(key);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return false;
        }
        let mut guard = self.map.write().unwrap_or_else(PoisonError::into_inner);
        let Some(map) = guard.as_mut() else {
            return false;
        };
        if map.remove(&key).is_some() {
            let rebuilt = map
                .keys()
                .fold(0u64, |acc, &k| acc | key_shard_and_bit(k).1);
            self.bloom.store(rebuilt, Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline]
    fn get(&self, key: usize) -> Option<(u64, u64)> {
        let (_, bit) = key_shard_and_bit(key);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return None;
        }
        let guard = self.map.read().unwrap_or_else(PoisonError::into_inner);
        guard.as_ref()?.get(&key).copied()
    }
}

#[repr(align(64))]
struct OwnerHandleShard {
    bloom: AtomicU64,
    /// `grcTexture*` (from `0x0193_DE10`) -> `HostTextureHandle`.
    map: RwLock<Option<FastMap<usize, HostTextureHandle>>>,
}

impl OwnerHandleShard {
    const fn new() -> Self {
        Self {
            bloom: AtomicU64::new(0),
            map: RwLock::new(None),
        }
    }

    fn insert(&self, owner: usize, handle: HostTextureHandle) {
        let (_, bit) = key_shard_and_bit(owner);
        let mut guard = self.map.write().unwrap_or_else(PoisonError::into_inner);
        guard
            .get_or_insert_with(FastMap::default)
            .insert(owner, handle);
        self.bloom.fetch_or(bit, Ordering::Release);
    }

    #[inline]
    fn get(&self, owner: usize) -> Option<HostTextureHandle> {
        let (_, bit) = key_shard_and_bit(owner);
        if (self.bloom.load(Ordering::Acquire) & bit) == 0 {
            return None;
        }
        let guard = self.map.read().unwrap_or_else(PoisonError::into_inner);
        guard.as_ref()?.get(&owner).copied()
    }
}

static TARGET_SHARDS: [TargetShard; SHARDS] = [const { TargetShard::new() }; SHARDS];
static ADDRESSED_SHARDS: [AddressedShard; SHARDS] = [const { AddressedShard::new() }; SHARDS];
static TEXTURE_SHARDS: [LiveTextureShard; SHARDS] = [const { LiveTextureShard::new() }; SHARDS];
static BUFFER_SHARDS: [BufferShard; SHARDS] = [const { BufferShard::new() }; SHARDS];
static OWNER_SHARDS: [OwnerHandleShard; SHARDS] = [const { OwnerHandleShard::new() }; SHARDS];

/// Fast-reject count of live title buffer `Resource` objects.
static BUFFER_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Diagnostics telemetry for direct texture handles (`0x0193_DE10` / `0x01E8_6440`).
static DIRECT_OWNER_REGISTRATIONS: AtomicU64 = AtomicU64::new(0);
static DIRECT_PLACED_REGISTRATIONS: AtomicU64 = AtomicU64::new(0);

// === Legacy Fallback Tables (`PEGASUS_DIRECT_TEX_HANDLES=0` kill switch) ===

type Keys = BTreeSet<usize>;
static LEGACY_TEXTURES: Mutex<Keys> = Mutex::new(BTreeSet::new());
static LEGACY_BUFFERS: RwLock<Option<HashMap<usize, (u64, u64)>>> = RwLock::new(None);
static LEGACY_TARGETS_AT: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());
static LEGACY_ADDRESSED: Mutex<BTreeMap<u64, Vec<usize>>> = Mutex::new(BTreeMap::new());

#[inline]
fn use_direct_handles() -> bool {
    crate::perf_flags::opt_direct_tex_handles()
}

fn locked<T>(table: &Mutex<T>) -> MutexGuard<'_, T> {
    table.lock().unwrap_or_else(|e| e.into_inner())
}

fn objects_in(addressed: &BTreeMap<u64, Vec<usize>>, address: u64) -> &[usize] {
    addressed.get(&address).map_or(&[], Vec::as_slice)
}

// === Direct Handle Public Registration & Lookup API (`0x0193_DE10` / `0x01E8_6440`) ===

/// Registers a RAGE `grcTexture*` owner pointer (captured by the `+0x0193_DE10`
/// hook) directly against its emulated `ID3D12Resource` (`d3d_resource`),
/// returning the O(1) [`HostTextureHandle`] when valid.
pub fn register_direct_texture_owner(
    grc_texture_ptr: usize,
    d3d_resource: usize,
) -> Option<HostTextureHandle> {
    if !use_direct_handles() || grc_texture_ptr == 0 || d3d_resource == 0 {
        return None;
    }
    let res_ptr = d3d_resource as This;
    if !super::is_resource(res_ptr) {
        return None;
    }
    let r = resource(res_ptr);
    if !r.is_texture() {
        return None;
    }
    let handle = HANDLE_SLAB
        .handle_of_resource(r.key())
        .unwrap_or_else(|| HANDLE_SLAB.alloc(r.key(), r.data() as u64, r.desc));
    let (shard_idx, _) = key_shard_and_bit(grc_texture_ptr);
    OWNER_SHARDS[shard_idx].insert(grc_texture_ptr, handle);
    DIRECT_OWNER_REGISTRATIONS.fetch_add(1, Ordering::Relaxed);
    Some(handle)
}

/// Records a placed resource initialized by `+0x01E8_6440` into the direct
/// handle cache if it resolves to a live emulated texture resource.
pub fn register_direct_placed_resource(
    d3d_resource: usize,
    guest_va: u64,
) -> Option<HostTextureHandle> {
    if !use_direct_handles() || d3d_resource == 0 {
        return None;
    }
    let res_ptr = d3d_resource as This;
    if !super::is_resource(res_ptr) {
        return None;
    }
    let r = resource(res_ptr);
    if !r.is_texture() {
        return None;
    }
    let va = if guest_va != 0 {
        guest_va
    } else {
        r.data() as u64
    };
    let handle = HANDLE_SLAB
        .handle_of_resource(r.key())
        .unwrap_or_else(|| HANDLE_SLAB.alloc(r.key(), va, r.desc));
    DIRECT_PLACED_REGISTRATIONS.fetch_add(1, Ordering::Relaxed);
    Some(handle)
}

/// O(1) lookup of the [`HostTextureHandle`] associated with a RAGE `grcTexture*`.
#[inline]
pub fn lookup_direct_texture_by_owner(grc_texture_ptr: usize) -> Option<HostTextureHandle> {
    if !use_direct_handles() || grc_texture_ptr == 0 {
        return None;
    }
    let (shard_idx, _) = key_shard_and_bit(grc_texture_ptr);
    let handle = OWNER_SHARDS[shard_idx].get(grc_texture_ptr)?;
    // Verify the handle's generation is still live so stale owner pointers never alias.
    HANDLE_SLAB.resolve(handle).map(|_| handle)
}

/// Resolves a [`HostTextureHandle`] to its live texture metadata if not yet released.
#[inline]
pub fn resolve_direct_texture(handle: HostTextureHandle) -> Option<DirectTextureInfo> {
    HANDLE_SLAB.resolve(handle)
}

/// Returns `(owner_registrations, placed_registrations)` counters for diagnostics.
pub fn direct_handle_stats() -> (u64, u64) {
    (
        DIRECT_OWNER_REGISTRATIONS.load(Ordering::Relaxed),
        DIRECT_PLACED_REGISTRATIONS.load(Ordering::Relaxed),
    )
}

// === Resource Lifecycle & Hot-Path Table Operations ===

/// Executes `f` while holding the read guard covering `key` if texture `key` is
/// still alive (prevents concurrent `leave()` + drop while inspecting `key`).
pub(super) fn with_live_texture<R>(key: usize, f: impl FnOnce() -> R) -> Option<R> {
    if use_direct_handles() {
        let (shard_idx, _) = key_shard_and_bit(key);
        TEXTURE_SHARDS[shard_idx].with_if_alive(key, f)
    } else {
        let alive = locked(&LEGACY_TEXTURES);
        alive.contains(&key).then(f)
    }
}

/// Iterates every live texture `Resource` key while holding only one shard read
/// lock at a time (used by diagnostics `census::texture_census`).
#[cfg(feature = "diagnostics")]
pub(super) fn for_each_live_texture(mut visit: impl FnMut(usize)) {
    if use_direct_handles() {
        for shard in &TEXTURE_SHARDS {
            if shard.bloom.load(Ordering::Acquire) == 0 {
                continue;
            }
            let guard = shard.set.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(set) = guard.as_ref() {
                for &key in set.iter() {
                    visit(key);
                }
            }
        }
    } else {
        let alive = locked(&LEGACY_TEXTURES);
        for &key in alive.iter() {
            visit(key);
        }
    }
}

/// Title texture `r` was made: into the live texture set, direct handle slab,
/// and (if host-written) the sharded target address table.
pub(super) fn enter_texture(r: &Resource) {
    let key = r.key();
    let start = r.data() as u64;
    if use_direct_handles() {
        let handle = HANDLE_SLAB.alloc(key, start, r.desc);
        let (t_shard, _) = key_shard_and_bit(key);
        TEXTURE_SHARDS[t_shard].insert(key);
        if !fills(&r.desc) {
            let (a_shard, _) = addr_shard_and_bit(start);
            TARGET_SHARDS[a_shard].insert(
                start,
                TargetEntry {
                    resource_key: key,
                    handle,
                    desc: r.desc,
                },
            );
            answer_changed(start);
        }
        return;
    }
    locked(&LEGACY_TEXTURES).insert(key);
    if !fills(&r.desc) {
        locked(&LEGACY_TARGETS_AT).insert(start, key);
        answer_changed(start);
    }
}

/// Title buffer `r` was made: record its `(guest_va, bytes)` span for safe
/// non-dereferencing lookup by barrier translation.
pub(super) fn enter_buffer(r: &Resource) {
    let key = r.key();
    let span = (r.data() as u64, r.desc.width);
    if use_direct_handles() {
        let (shard_idx, _) = key_shard_and_bit(key);
        if BUFFER_SHARDS[shard_idx].insert(key, span) {
            BUFFER_COUNT.fetch_add(1, Ordering::Release);
        }
        crate::shadow::bump_barrier_epoch();
        return;
    }
    let mut guard = LEGACY_BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    map.insert(key, span);
    BUFFER_COUNT.store(map.len(), Ordering::Release);
    crate::shadow::bump_barrier_epoch();
}

/// Title buffer `key` is being freed: remove it from the buffer span table.
pub(super) fn leave_buffer(key: usize) {
    if use_direct_handles() {
        let (shard_idx, _) = key_shard_and_bit(key);
        if BUFFER_SHARDS[shard_idx].remove(key) {
            let _ = BUFFER_COUNT.try_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            });
            crate::shadow::bump_barrier_epoch();
        }
        return;
    }
    let mut guard = LEGACY_BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut()
        && map.remove(&key).is_some()
    {
        BUFFER_COUNT.store(map.len(), Ordering::Release);
        crate::shadow::bump_barrier_epoch();
    }
}

/// Safe non-dereferencing lookup of a live title buffer's `(guest_va, total_bytes)`
/// by its opaque COM pointer key (`object: usize`). Returns `None` if `object`
/// is zero, unknown, a texture, or already released.
#[inline]
pub(crate) fn buffer_span_safe(object: usize) -> Option<(u64, u64)> {
    if object == 0 || BUFFER_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    if use_direct_handles() {
        let (shard_idx, _) = key_shard_and_bit(object);
        return BUFFER_SHARDS[shard_idx].get(object);
    }
    let guard = LEGACY_BUFFERS.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(&object).copied()
}

/// The title created texture object `object` at `address` itself.
pub(super) fn enter_addressed(address: u64, object: usize) {
    if use_direct_handles() {
        let (shard_idx, _) = addr_shard_and_bit(address);
        ADDRESSED_SHARDS[shard_idx].push(address, object);
        answer_changed(address);
        return;
    }
    locked(&LEGACY_ADDRESSED)
        .entry(address)
        .or_default()
        .push(object);
    answer_changed(address);
}

/// Evaluates `pred` against every title-addressed texture object at `address`
/// under only the owning shard's read lock.
pub(super) fn any_addressed_at(address: u64, mut pred: impl FnMut(usize) -> bool) -> bool {
    if use_direct_handles() {
        let (shard_idx, _) = addr_shard_and_bit(address);
        ADDRESSED_SHARDS[shard_idx]
            .with_objects(address, |objs| objs.iter().copied().any(&mut pred))
    } else {
        let addressed = locked(&LEGACY_ADDRESSED);
        objects_in(&addressed, address)
            .iter()
            .copied()
            .any(&mut pred)
    }
}

/// Title texture `r` is being freed: out of every table first (and its
/// events' bookkeeping told between the first and the others).
pub(super) fn leave(r: &Resource) {
    let key = r.key();
    if use_direct_handles() {
        let (t_shard, _) = key_shard_and_bit(key);
        TEXTURE_SHARDS[t_shard].remove(key);
        let _ = HANDLE_SLAB.free_by_resource(key);
        crate::texevents::object_released(std::ptr::from_ref(r).cast());
        if !fills(&r.desc) {
            let start = r.data() as u64;
            let (a_shard, _) = addr_shard_and_bit(start);
            if TARGET_SHARDS[a_shard].remove_if_key(start, key) {
                answer_changed(start);
            }
        }
        if let Backing::Address(start) = r.backing
            && !r.host.placed()
        {
            let start = start as u64;
            let (a_shard, _) = addr_shard_and_bit(start);
            if ADDRESSED_SHARDS[a_shard].remove_key(start, key) {
                answer_changed(start);
            }
        }
        return;
    }

    locked(&LEGACY_TEXTURES).remove(&key);
    crate::texevents::object_released(std::ptr::from_ref(r).cast());
    if !fills(&r.desc) {
        let mut targets = locked(&LEGACY_TARGETS_AT);
        let start = r.data() as u64;
        if targets.get(&start) == Some(&key) {
            targets.remove(&start);
            answer_changed(start);
        }
    }
    if let Backing::Address(start) = r.backing
        && !r.host.placed()
    {
        let start = start as u64;
        let mut addressed = locked(&LEGACY_ADDRESSED);
        let now_empty = addressed.get_mut(&start).is_some_and(|there| {
            there.retain(|&o| o != key);
            there.is_empty()
        });
        if now_empty {
            addressed.remove(&start);
            answer_changed(start);
        }
    }
}

/// For `this`, a texture `texture_at` made for a view the title placed in
/// memory: the title texture the host writes that occupies the same memory,
/// if it has the same size, levels and layers and texels of the same width.
pub(crate) fn alias_of(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    let view = resource(this);
    if !view.host.placed() || !fills(&view.desc) || !counted_single_sample(&view.desc) {
        return None;
    }
    let addr = view.data() as u64;
    if use_direct_handles() {
        let (shard_idx, _) = addr_shard_and_bit(addr);
        let entry = TARGET_SHARDS[shard_idx].get(addr)?;
        let _ = entry.handle;
        return same_shape(&entry.desc, &view.desc).then_some(entry.resource_key as This);
    }
    let targets = locked(&LEGACY_TARGETS_AT);
    let found = *targets.get(&addr)? as This;
    same_shape(&resource(found).desc, &view.desc).then_some(found)
}

/// Whether `asked` is a texture with a stated number of levels and layers
/// and a single sample. (0 levels means a full chain, which is left out.)
fn counted_single_sample(asked: &ResourceDesc) -> bool {
    asked.dimension != BUFFER
        && asked.mip_levels > 0
        && asked.depth_or_array_size > 0
        && asked.sample_count < 2
}

/// Whether `drawn`, a texture the host writes, and `viewed`, the texture of
/// a view placed in its memory, agree in dimension, size, levels and layers
/// and have uncompressed texels of the same width ([`alias_of`],
/// [`cast_view_at`]).
fn same_shape(drawn: &ResourceDesc, viewed: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    counted_single_sample(drawn)
        && (drawn.dimension, drawn.width, drawn.height)
            == (viewed.dimension, viewed.width, viewed.height)
        && (drawn.mip_levels, drawn.depth_or_array_size)
            == (viewed.mip_levels, viewed.depth_or_array_size)
        && drawn.flags & DEPTH == 0
        && target_format(drawn.format) == drawn.format
        && element(drawn.format)
            .is_some_and(|texel| texel.1 == 1 && Some(texel) == element(viewed.format))
}

/// Why a view placed over a texture the host writes, in a format the pair
/// table casts that texture to (`crate::formatviews`), still goes through
/// the copy ([`cast_view_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViaCopy {
    /// The shapes differ in a way [`alias_of`] would not accept either.
    ShapeDiffers,
    /// The texture's copy cannot be viewed in that format: made before the
    /// rule, without the host's say, or refused.
    NoCast,
}

/// For a view placed at `address` over a texture described by the words
/// `view_words`, in the view's format `format`: the texture the host writes
/// at that address, provided the pair table casts its format to `format`.
pub(crate) fn cast_view_at(
    address: u64,
    view_words: &[u32; 14],
    format: u32,
) -> Option<Result<(This, Arc<HostTexture>), ViaCopy>> {
    // SAFETY: 56 bytes in the description's layout.
    let viewed = unsafe { view_words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let judged = if use_direct_handles() {
        let (shard_idx, _) = addr_shard_and_bit(address);
        let entry = TARGET_SHARDS[shard_idx].get(address)?;
        if !crate::formatviews::pair(entry.desc.format, format) {
            return None;
        }
        let fitting =
            fills(&viewed) && counted_single_sample(&viewed) && same_shape(&entry.desc, &viewed);
        if fitting {
            Ok(entry.resource_key as This)
        } else {
            Err(ViaCopy::ShapeDiffers)
        }
    } else {
        let targets = locked(&LEGACY_TARGETS_AT);
        let there = *targets.get(&address)? as This;
        let own = &resource(there).desc;
        if !crate::formatviews::pair(own.format, format) {
            return None;
        }
        let fitting = fills(&viewed) && counted_single_sample(&viewed) && same_shape(own, &viewed);
        if fitting {
            Ok(there)
        } else {
            Err(ViaCopy::ShapeDiffers)
        }
    };
    let drawn = match judged {
        Ok(there) => there,
        Err(why) => return Some(Err(why)),
    };
    let castable = hosted(drawn, true)
        .map(|(copy, _)| copy)
        .filter(|copy| copy.cast_formats().contains(&format));
    Some(castable.map(|copy| (drawn, copy)).ok_or(ViaCopy::NoCast))
}

/// A title texture whose memory begins at a given address
/// ([`textures_at`]).
pub(crate) struct TextureAt {
    pub(crate) resource: This,
    pub(crate) for_views: bool,
    pub(crate) desc: ResourceDesc,
    pub(crate) host: Option<Arc<HostTexture>>,
}

/// The textures whose memory begins at `address` and which the title fills
/// ([`fills`]): the objects it made there, and the textures views placed
/// there go through (`texture_at`, one per description).
pub(crate) fn textures_at(start: u64) -> Vec<TextureAt> {
    let entry_for = |key: usize, for_views: bool| {
        let object = key as This;
        TextureAt {
            resource: object,
            for_views,
            desc: resource(object).desc,
            host: copy_if_made(object),
        }
    };
    let mut found: Vec<TextureAt> = placed::placed_at(start)
        .into_iter()
        .map(|key| entry_for(key, true))
        .collect();
    if use_direct_handles() {
        let (shard_idx, _) = addr_shard_and_bit(start);
        ADDRESSED_SHARDS[shard_idx].with_objects(start, |objects| {
            found.extend(objects.iter().map(|&key| entry_for(key, false)));
        });
    } else {
        let addressed = locked(&LEGACY_ADDRESSED);
        let objects = objects_in(&addressed, start);
        found.extend(objects.iter().map(|&key| entry_for(key, false)));
    }
    found.retain(|one| fills(&one.desc));
    found
}

/// Which kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectThere {
    /// A texture the host writes.
    HostTarget,
    /// An object the title made at that address.
    TitleObject,
}

/// Which title texture object, if any, has its memory at `address`: one the
/// host writes (target, depth or unordered access) wherever its memory
/// lies, else one the title made there ([`create_at_address`]).
pub(crate) fn object_at(start: u64) -> Option<ObjectThere> {
    if use_direct_handles() {
        let (shard_idx, _) = addr_shard_and_bit(start);
        if TARGET_SHARDS[shard_idx].contains(start) {
            return Some(ObjectThere::HostTarget);
        }
        return ADDRESSED_SHARDS[shard_idx]
            .contains(start)
            .then_some(ObjectThere::TitleObject);
    }
    if locked(&LEGACY_TARGETS_AT).contains_key(&start) {
        return Some(ObjectThere::HostTarget);
    }
    locked(&LEGACY_ADDRESSED)
        .contains_key(&start)
        .then_some(ObjectThere::TitleObject)
}

fn answer_changed(start: u64) {
    crate::descriptor::stage::changed(start, start + 1);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(start: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let about = |this: This| {
        let asked = &resource(this).desc;
        let copy = fed_if_made(this).map_or("none", |fed| ["not fed", "fed"][usize::from(fed)]);
        let (wide, tall, layers) = (asked.width, asked.height, asked.depth_or_array_size);
        let (format, levels, flags) = (asked.format, asked.mip_levels, asked.flags);
        let filled_by = if fills(asked) {
            "the title fills it"
        } else {
            "the host writes it"
        };
        let events = if evented(this) {
            "from the title's events"
        } else {
            "not from the title's events"
        };
        let came = creation(this).words();
        let host_wrote = crate::texture::host_wrote(this as usize);
        let mapped = crate::texevents::seen(this);
        format!(
            "{this:?} {wide}x{tall}x{layers} format {format} levels {levels} flags {flags:#x} ({came}; {filled_by}), \
             contents {events}, host copy {copy}, the host wrote it {host_wrote}, {mapped}"
        )
    };
    let mut text = String::from(match object_at(start) {
        Some(ObjectThere::TitleObject) => "the title's object lies there",
        Some(ObjectThere::HostTarget) => "a texture the host writes lies there",
        _none => "no texture object lies there",
    });
    let not_viewed = |key: usize| Some(key as This) != viewed;
    if let Some(slot) = viewed {
        with_live_texture(slot as usize, || {
            let _ = write!(text, "; the slot's view names {}", about(slot));
        });
    }
    if use_direct_handles() {
        let (shard_idx, _) = addr_shard_and_bit(start);
        ADDRESSED_SHARDS[shard_idx].with_objects(start, |objects| {
            for &key in objects.iter().filter(|&&key| not_viewed(key)) {
                let _ = write!(text, "; object {}", about(key as This));
            }
        });
    } else {
        let addressed = locked(&LEGACY_ADDRESSED);
        let objects = objects_in(&addressed, start);
        for &key in objects.iter().filter(|&&key| not_viewed(key)) {
            let _ = write!(text, "; object {}", about(key as This));
        }
    }
    for key in placed::placed_at(start)
        .into_iter()
        .filter(|&key| not_viewed(key))
    {
        let _ = write!(text, "; for placed views {}", about(key as This));
    }
    text
}

#[cfg(test)]
mod direct_handle_tests {
    use super::*;

    fn sample_desc(flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 128,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        }
    }

    #[test]
    fn handle_slab_recycles_slots_with_monotonic_generation_preventing_aba() {
        let slab = DirectHandleSlab::new();
        let d = sample_desc(1);
        let h1 = slab.alloc(0x1000, 0xA000_0000, d);
        assert!(h1.is_valid());
        let info1 = slab.resolve(h1).expect("live handle resolves");
        assert_eq!(info1.resource_key, 0x1000);
        assert_eq!(info1.guest_va, 0xA000_0000);
        assert!(info1.is_host_target);

        // Free invalidates h1 immediately.
        assert_eq!(slab.free_by_resource(0x1000), Some(h1));
        assert!(slab.resolve(h1).is_none());

        // Next allocation reuses slot 0 with a strictly higher generation.
        let h2 = slab.alloc(0x2000, 0xB000_0000, sample_desc(0));
        assert_eq!(h2.slot(), h1.slot());
        assert_ne!(h2.generation(), h1.generation());
        assert!(
            slab.resolve(h1).is_none(),
            "stale handle must never alias reused slot"
        );
        let info2 = slab.resolve(h2).expect("reused slot resolves cleanly");
        assert_eq!(info2.resource_key, 0x2000);
        assert!(!info2.is_host_target);
    }

    #[test]
    fn sharded_target_and_addressed_bloom_filters_have_zero_false_negatives() {
        let target_shard = TargetShard::new();
        let addr_shard = AddressedShard::new();
        let d = sample_desc(1);

        // Insert 128 distinct addresses (guaranteed Bloom bit collisions) and verify
        // removing half never hides any surviving key.
        let addrs: Vec<u64> = (0..128u64).map(|i| 0x4000_0000 + i * 0x1000).collect();
        for (i, &a) in addrs.iter().enumerate() {
            let key = 0x8000 + i * 16;
            target_shard.insert(
                a,
                TargetEntry {
                    resource_key: key,
                    handle: HostTextureHandle::new(i as u32, 1),
                    desc: d,
                },
            );
            addr_shard.push(a, key);
        }
        for (i, &a) in addrs.iter().enumerate().step_by(2) {
            let key = 0x8000 + i * 16;
            assert!(target_shard.remove_if_key(a, key));
            assert!(addr_shard.remove_key(a, key));
        }
        for (i, &a) in addrs.iter().enumerate() {
            let key = 0x8000 + i * 16;
            if i % 2 == 0 {
                assert!(target_shard.get(a).is_none());
                assert!(!addr_shard.contains(a));
            } else {
                assert_eq!(target_shard.get(a).map(|e| e.resource_key), Some(key));
                assert!(addr_shard.contains(a));
            }
        }
    }

    #[test]
    fn sharded_tables_handle_concurrent_readers_and_writers_cleanly() {
        let threads: Vec<_> = (0..4usize)
            .map(|tid| {
                std::thread::spawn(move || {
                    let base = 0x7000_0000u64 + (tid as u64) * 0x100_0000;
                    for i in 0..256u64 {
                        let addr = base + i * 0x1000;
                        let key = 0x1_0000 + tid * 0x1000 + (i as usize) * 8;
                        let (s, _) = key_shard_and_bit(key);
                        BUFFER_SHARDS[s].insert(key, (addr, 4096));
                        assert_eq!(BUFFER_SHARDS[s].get(key), Some((addr, 4096)));
                        assert!(BUFFER_SHARDS[s].remove(key));
                        assert_eq!(BUFFER_SHARDS[s].get(key), None);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("shard concurrency thread succeeded");
        }
    }
}
