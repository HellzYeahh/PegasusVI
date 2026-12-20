//! Clean-room PegasusVI 40-bit raw-address page directory and dynamic shadow table.
//!
//! Translated shaders that dereference raw Xbox UMA virtual addresses
//! (`pegasus_shader::emit::SLOT_MEMORY`) look up `(slot_id, byte_offset)` in a
//! 64 KiB page directory and bind raw UAV descriptors for up to `1,023` active
//! shadow copies (slot 0 is a null UAV). Pages missing at dispatch time are
//! logged by shaders into a write-back `faults` buffer, harvested once per
//! frame, and populated for subsequent frames.
//!
//! # Hardware Physics Invariants
//! - **Zero CPU reads from VRAM/WC directory:** The directory prefers card-mapped
//!   memory for low-latency GPU pointer chasing; the CPU consults a mirrored
//!   system-RAM `dir_mirror: Vec<u32>` so CPU lookups never touch PCIe BAR reads.
//! - **Ordered WC directory publication:** Writes publish `(offset, fence, slot)`
//!   and clears publish `(0, fence, 0)` so concurrent GPU shaders never observe
//!   a valid slot ID paired with a stale offset.
//! - **Deferred retirement outside mutex:** Evicted/orphaned `Arc<Shadow>` copies
//!   are dropped into `crate::host::retire` strictly after releasing the directory lock.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pegasus_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ID3D12Resource,
};

use crate::{
    askwhy::{Ask, Who},
    descriptor::host::HostHeap,
    host::{HostList, host},
    shadow::Shadow,
};

const MAX_SLOTS: u32 = 1023;
const WINDOW_STRIDE: u64 = 4 << 20;
const DIR_PAGE_BYTES: u64 = 64 << 10;
const PIECE_SECTION_BYTES: u64 = crate::pieces::LARGE;
const IDLE_EVICT_FRAMES: u64 = 8;

/// GPU virtual addresses and descriptor-heap run base bound by raw-address dispatches.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// View-heap descriptor index of slot 0 (null UAV); numbered copy `n` is at `base + n`.
    pub(crate) base: u32,
}

struct MappedGpuBuf {
    buffer: ID3D12Resource,
    cpu_ptr: *mut u32,
    gpu_va: u64,
}

struct SlotEntry {
    copy: Arc<Shadow>,
    epoch_id: u64,
    last_frame: Cell<u64>,
    mapped_pages: Vec<u32>,
    piece_slice: Option<(u64, u64)>,
}

impl SlotEntry {
    fn active_span(&self) -> (u64, u64) {
        let (base, total) = self.copy.span();
        match self.piece_slice {
            Some((off, len)) => (base + off, len),
            None => (base, total),
        }
    }

    fn lookup_key(&self) -> (usize, u64) {
        (
            Arc::as_ptr(&self.copy) as usize,
            self.piece_slice.map_or(u64::MAX, |(off, _)| off),
        )
    }

    fn touch(&self, frame: u64) {
        self.last_frame.set(self.last_frame.get().max(frame));
    }
}

struct HeapDescriptorRun {
    base_slot: u32,
    bound_epochs: Vec<u64>,
    synced_generation: u64,
}

struct DirectoryMetrics {
    slots_reclaimed: AtomicU64,
    slot_exhaustions: AtomicU64,
    orphans_count: AtomicU64,
    orphans_bytes: AtomicU64,
    lists_scanned: AtomicU64,
    copies_refreshed: AtomicU64,
    bytes_refreshed: AtomicU64,
    copies_skipped_idle: AtomicU64,
    bytes_skipped_idle: AtomicU64,
    #[cfg(feature = "diagnostics")]
    dir_placement: std::sync::atomic::AtomicU8,
}

impl DirectoryMetrics {
    const fn zero() -> Self {
        Self {
            slots_reclaimed: AtomicU64::new(0),
            slot_exhaustions: AtomicU64::new(0),
            orphans_count: AtomicU64::new(0),
            orphans_bytes: AtomicU64::new(0),
            lists_scanned: AtomicU64::new(0),
            copies_refreshed: AtomicU64::new(0),
            bytes_refreshed: AtomicU64::new(0),
            copies_skipped_idle: AtomicU64::new(0),
            bytes_skipped_idle: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            dir_placement: std::sync::atomic::AtomicU8::new(0),
        }
    }
}

static METRICS: DirectoryMetrics = DirectoryMetrics::zero();

#[inline]
fn is_orphan_ready(strong_refs: usize, last_used_frame: u64, current_frame: u64) -> bool {
    // Plain addition: a frame number near `u64::MAX` overflows, which
    // panics in builds with overflow checks and wraps in release.
    strong_refs == 1 && last_used_frame + IDLE_EVICT_FRAMES <= current_frame
}

fn orphan_reclaim_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        pegasus_core::env::var_os("PEGASUS_MEMORY_ORPHANS").is_some_and(|val| val == "1")
    })
}

/// Drops evicted `Arc<Shadow>` handles into GPU-fence-gated retirement strictly
/// after the directory mutex guard has been released.
struct DeferredRetire(Vec<Arc<Shadow>>);

impl Drop for DeferredRetire {
    fn drop(&mut self) {
        for held in self.0.drain(..) {
            crate::host::retire(held);
        }
    }
}

struct PageDirectory {
    directory: MappedGpuBuf,
    /// System-RAM mirror of the directory so CPU queries never read WC/BAR VRAM.
    dir_mirror: Vec<u32>,
    faults: MappedGpuBuf,
    slots: Vec<Option<SlotEntry>>,
    shadow_to_slot: HashMap<(usize, u64), u32>,
    free_slots: Vec<u32>,
    generation: u64,
    heap_runs: HashMap<usize, HeapDescriptorRun>,
    fault_poll_frame: u64,
    active_frame: u64,
    rejected_pages: HashSet<u64>,
}

// SAFETY: GPU buffer pointers belong exclusively to `PageDirectory` and are synchronized by `DIRECTORY`.
unsafe impl Send for PageDirectory {}

static DIRECTORY: Mutex<Option<PageDirectory>> = Mutex::new(None);

fn lock_directory() -> std::sync::MutexGuard<'static, Option<PageDirectory>> {
    DIRECTORY.lock().unwrap_or_else(|p| p.into_inner())
}

impl PageDirectory {
    fn create() -> Option<Self> {
        let h = host()?;
        let alloc_shared = |dword_len: u64, tag: &str| -> Option<MappedGpuBuf> {
            let byte_len = dword_len * 4;
            let (resource, mapped) = h.shared_buffer(crate::hostmem::HostPool::Bind, byte_len)?;
            crate::host::name(&resource, || format!("pegasus raw-addr {tag}"));
            // SAFETY: freshly mapped host-visible buffer of `byte_len` bytes.
            unsafe { std::ptr::write_bytes(mapped, 0, byte_len as usize) };
            // SAFETY: live D3D12 buffer.
            let gpu_va = unsafe { resource.GetGPUVirtualAddress() };
            Some(MappedGpuBuf {
                buffer: resource,
                cpu_ptr: mapped.cast::<u32>(),
                gpu_va,
            })
        };

        tracing::debug!("memory: initializing 40-bit raw-address page directory");
        let dir_dwords = u64::from(MEMORY_PAGES) * 2;
        let dir_buf = match h.card_mapped_buffer(crate::hostmem::HostPool::Bind, dir_dwords * 4) {
            Some((made, mapped)) => {
                crate::host::name(&made, || {
                    String::from("pegasus raw-addr directory (card-mapped)")
                });
                // SAFETY: write-only sequential zero-init of fresh card-mapped buffer.
                unsafe { std::ptr::write_bytes(mapped, 0, (dir_dwords * 4) as usize) };
                // SAFETY: live D3D12 buffer.
                let gpu_va = unsafe { made.GetGPUVirtualAddress() };
                tracing::debug!("memory: directory placed in card-mapped memory");
                MappedGpuBuf {
                    buffer: made,
                    cpu_ptr: mapped.cast::<u32>(),
                    gpu_va,
                }
            }
            None => {
                tracing::debug!(
                    "memory: card-mapped buffer unavailable; directory placed in shared PC memory"
                );
                alloc_shared(dir_dwords, "directory")?
            }
        };

        #[cfg(feature = "diagnostics")]
        {
            let loc_code = if crate::host::memory_kind_of(&dir_buf.buffer).contains("PC memory") {
                1u8
            } else {
                2u8
            };
            METRICS.dir_placement.store(loc_code, Ordering::Relaxed);
        }

        let fault_ring = alloc_shared(u64::from(MEMORY_FAULTS), "fault-ring")?;
        Some(Self {
            directory: dir_buf,
            dir_mirror: vec![0u32; dir_dwords as usize],
            faults: fault_ring,
            slots: Vec::default(),
            shadow_to_slot: HashMap::new(),
            free_slots: Vec::new(),
            generation: 0,
            heap_runs: HashMap::new(),
            fault_poll_frame: u64::MAX,
            active_frame: crate::frame::frame_index(),
            rejected_pages: HashSet::new(),
        })
    }

    #[inline]
    fn mirror_slot(&self, page_idx: u64) -> u32 {
        self.dir_mirror[(page_idx as usize) * 2]
    }

    fn publish_page(&mut self, page_idx: u64, slot_num: u32, byte_offset: u32) {
        let base = (page_idx as usize) * 2;
        self.dir_mirror[base] = slot_num;
        self.dir_mirror[base + 1] = byte_offset;
        // SAFETY: `base + 1 < dir_mirror.len()`, strictly inside mapped directory buffer.
        // Publish offset first, fence, then slot_num so GPU never reads a live slot with stale offset.
        unsafe {
            let ptr = self.directory.cpu_ptr.add(base);
            ptr.add(1).write_volatile(byte_offset);
            core::sync::atomic::fence(Ordering::SeqCst);
            ptr.write_volatile(slot_num);
        }
    }

    fn clear_page(&mut self, page_idx: u64) {
        let base = (page_idx as usize) * 2;
        self.dir_mirror[base] = 0;
        self.dir_mirror[base + 1] = 0;
        // SAFETY: `base + 1 < dir_mirror.len()`, strictly inside mapped directory buffer.
        // Clear slot_num first, fence, then offset.
        unsafe {
            let ptr = self.directory.cpu_ptr.add(base);
            ptr.write_volatile(0);
            core::sync::atomic::fence(Ordering::SeqCst);
            ptr.add(1).write_volatile(0);
        }
    }

    fn allocate_slot_index(&mut self) -> Option<usize> {
        if let Some(reused) = self.free_slots.pop() {
            return Some(reused as usize);
        }
        if self.slots.len() < MAX_SLOTS as usize {
            self.slots.push(None);
            return Some(self.slots.len() - 1);
        }
        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| entry.as_ref().map(|e| (idx, e.last_frame.get())))
            .filter(|&(_, last)| last + IDLE_EVICT_FRAMES <= self.active_frame)
            .min_by_key(|&(_, last)| last)
            .map(|(idx, _)| idx)?;
        let _ = self.evict_slot(victim);
        self.free_slots.pop().map(|idx| idx as usize)
    }

    fn evict_slot(&mut self, slot_idx: usize) -> Option<SlotEntry> {
        let entry = self.slots.get_mut(slot_idx)?.take()?;
        let expected_num = slot_idx as u32 + 1;
        for &pg in &entry.mapped_pages {
            if self.mirror_slot(u64::from(pg)) == expected_num {
                self.clear_page(u64::from(pg));
            }
        }
        self.shadow_to_slot.remove(&entry.lookup_key());
        self.free_slots.push(slot_idx as u32);
        METRICS.slots_reclaimed.fetch_add(1, Ordering::Relaxed);
        Some(entry)
    }

    fn map_address(&mut self, addr: u64) -> Result<(), &'static str> {
        let page_idx = addr / DIR_PAGE_BYTES;
        if page_idx >= u64::from(MEMORY_PAGES) - 1 {
            return Err("address exceeds directory range");
        }
        let existing_num = self.mirror_slot(page_idx);
        if existing_num != 0 {
            if let Some(Some(entry)) = self.slots.get(existing_num as usize - 1) {
                entry.touch(self.active_frame);
            }
            return Ok(());
        }
        if self.rejected_pages.contains(&page_idx) {
            return Err("non-title page");
        }
        let page_va = page_idx * DIR_PAGE_BYTES;
        if !crate::pieces::holds(page_va, DIR_PAGE_BYTES)
            && !crate::texture::committed(page_va as *const u8, DIR_PAGE_BYTES as usize)
        {
            self.rejected_pages.insert(page_idx);
            return Err("uncommitted page");
        }

        let covers_page =
            |s: &Arc<Shadow>| s.offset_in(page_va).is_some() && s.left(page_va) >= DIR_PAGE_BYTES;
        let Some(shadow) = crate::shadow::find(page_va, 1)
            .filter(covers_page)
            .or_else(|| crate::shadow::find(page_va, DIR_PAGE_BYTES).filter(covers_page))
        else {
            return Err("no covering shadow copy");
        };

        // SAFETY: live D3D12 buffer descriptor query.
        let res_flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if (res_flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0 {
            return Err("shadow buffer lacks UAV flag");
        }

        let piece_slice = shadow.pieces_buffer().then(|| {
            let (span_base, span_len) = shadow.span();
            let sec_off = ((page_va - span_base) / PIECE_SECTION_BYTES) * PIECE_SECTION_BYTES;
            (sec_off, PIECE_SECTION_BYTES.min(span_len - sec_off))
        });
        let key = (
            Arc::as_ptr(&shadow) as usize,
            piece_slice.map_or(u64::MAX, |(off, _)| off),
        );

        let slot_idx = match self.shadow_to_slot.get(&key) {
            Some(&idx) => idx as usize,
            None => {
                let Some(fresh_idx) = self.allocate_slot_index() else {
                    METRICS.slot_exhaustions.fetch_add(1, Ordering::Relaxed);
                    static WARN_ONCE: std::sync::Once = std::sync::Once::new();
                    WARN_ONCE.call_once(|| {
                        tracing::warn!(
                            max_slots = MAX_SLOTS,
                            "memory: raw-address copy slots exhausted; unmapped pages read zero"
                        );
                    });
                    return Err("slot table full");
                };
                self.generation += 1;
                self.shadow_to_slot.insert(key, fresh_idx as u32);

                let (raw_base, raw_len) = shadow.span();
                let (sec_base, sec_len) =
                    piece_slice.map_or((raw_base, raw_len), |(off, len)| (raw_base + off, len));
                let mut mapped_pages = Vec::new();
                let mut cursor = sec_base.next_multiple_of(DIR_PAGE_BYTES);
                let max_page = u64::from(MEMORY_PAGES) - 1;
                while cursor + DIR_PAGE_BYTES <= sec_base + sec_len
                    && cursor / DIR_PAGE_BYTES < max_page
                {
                    let pg = cursor / DIR_PAGE_BYTES;
                    if self.mirror_slot(pg) == 0 {
                        self.publish_page(pg, fresh_idx as u32 + 1, (cursor - sec_base) as u32);
                        mapped_pages.push(pg as u32);
                    }
                    cursor += DIR_PAGE_BYTES;
                }
                self.slots[fresh_idx] = Some(SlotEntry {
                    copy: Arc::clone(&shadow),
                    epoch_id: self.generation,
                    last_frame: Cell::new(self.active_frame),
                    mapped_pages,
                    piece_slice,
                });
                fresh_idx
            }
        };

        let rel_offset =
            shadow.offset_in(page_va).unwrap_or(0) - piece_slice.map_or(0, |(off, _)| off);
        if self.mirror_slot(page_idx) == 0 {
            self.publish_page(page_idx, slot_idx as u32 + 1, rel_offset as u32);
            if let Some(Some(entry)) = self.slots.get_mut(slot_idx) {
                entry.mapped_pages.push(page_idx as u32);
            }
        }
        if let Some(Some(entry)) = self.slots.get(slot_idx) {
            entry.touch(self.active_frame);
        }
        Ok(())
    }

    fn drain_gpu_faults(&mut self) {
        let mut fault_pages = Vec::new();
        for idx in 1..MEMORY_FAULTS as usize {
            // SAFETY: mapped host-visible write-back faults buffer of `MEMORY_FAULTS` dwords.
            let cell = unsafe { self.faults.cpu_ptr.add(idx) };
            let pg = unsafe { cell.read_volatile() };
            if pg != 0 {
                fault_pages.push(pg);
                unsafe { cell.write_volatile(0) };
            }
        }
        if !fault_pages.is_empty() {
            static FAULT_LOG_COUNT: AtomicU32 = AtomicU32::new(0);
            if FAULT_LOG_COUNT.fetch_add(1, Ordering::Relaxed) < 50 {
                tracing::warn!(
                    count = fault_pages.len(),
                    first_va = format_args!("{:#x}", u64::from(fault_pages[0]) * DIR_PAGE_BYTES),
                    "memory: shaders faulted on unmapped raw-address pages; mapping now"
                );
            }
        }
        for pg in fault_pages {
            let _ = self.map_address(u64::from(pg) * DIR_PAGE_BYTES);
        }
    }

    fn collect_orphans(&mut self) -> Vec<Arc<Shadow>> {
        let cur = self.active_frame;
        let targets: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| entry.as_ref().map(|e| (idx, e)))
            .filter(|&(_, e)| is_orphan_ready(Arc::strong_count(&e.copy), e.last_frame.get(), cur))
            .map(|(idx, _)| idx)
            .collect();

        let mut evicted = Vec::with_capacity(targets.len());
        let mut freed_bytes = 0u64;
        for idx in targets {
            if let Some(entry) = self.evict_slot(idx) {
                // Counted by the whole copy's length, not by the section
                // this entry named: the orphan line reports copies let go.
                freed_bytes += entry.copy.span().1;
                evicted.push(entry.copy);
            }
        }
        if !evicted.is_empty() {
            self.generation += 1;
            METRICS
                .orphans_count
                .fetch_add(evicted.len() as u64, Ordering::Relaxed);
            METRICS
                .orphans_bytes
                .fetch_add(freed_bytes, Ordering::Relaxed);
        }
        evicted
    }

    fn premap_with_next_window(&mut self, addr: u64) {
        let _ = self.map_address(addr);
        let next_window = (addr & !(WINDOW_STRIDE - 1)) + WINDOW_STRIDE;
        let _ = self.map_address(next_window);
    }
}

/// Returns `[total_slots, total_bytes, idle_slots, idle_bytes, orphans_count, orphans_bytes]`
/// for `crate::shadow::log_memory_line`.
pub(crate) fn held_counts() -> [u64; 6] {
    let mut stats = [0u64; 6];
    if let Some(dir) = lock_directory().as_ref() {
        let cur = crate::frame::frame_index();
        for entry in dir.slots.iter().flatten() {
            let (_, len) = entry.active_span();
            stats[0] += 1;
            stats[1] += len;
            if entry.last_frame.get() + IDLE_EVICT_FRAMES <= cur {
                stats[2] += 1;
                stats[3] += len;
            }
        }
    }
    stats[4] = METRICS.orphans_count.load(Ordering::Relaxed);
    stats[5] = METRICS.orphans_bytes.load(Ordering::Relaxed);
    stats
}

/// Removes cached descriptor-run state when a host view heap is destroyed.
pub(crate) fn forget_heap(host_heap: &HostHeap) {
    let run_key = std::ptr::from_ref(host_heap) as usize;
    let removed = lock_directory()
        .as_mut()
        .and_then(|dir| dir.heap_runs.remove(&run_key));
    drop(removed);
}

/// Reports whether the raw-address page directory lives in PC memory (`Some(true)`),
/// card VRAM (`Some(false)`), or has not been created yet (`None`).
#[cfg(feature = "diagnostics")]
pub(crate) fn directory_in_system_memory() -> Option<bool> {
    // 0: not made yet, 1: PC memory, 2: card memory.
    let code = METRICS.dir_placement.load(Ordering::Relaxed);
    matches!(code, 1 | 2).then_some(code == 1)
}

/// Diagnostics description of raw-address directory/fault placement and active copy residency.
#[cfg(feature = "diagnostics")]
pub(crate) fn placement_text() -> String {
    let guard = lock_directory();
    let Some(dir) = guard.as_ref() else {
        return String::from("directory uninitialized");
    };
    let mut buckets: Vec<(&'static str, u64, u64, u64, u64)> = Vec::new();
    for entry in dir.slots.iter().flatten() {
        let (_, len) = entry.active_span();
        let active_now = entry.last_frame.get() == dir.active_frame;
        let place_name = entry.copy.placement();
        if let Some(row) = buckets.iter_mut().find(|r| r.0 == place_name) {
            row.1 += 1;
            row.2 += len;
            row.3 += u64::from(active_now);
            row.4 += if active_now { len } else { 0 };
        } else {
            buckets.push((
                place_name,
                1,
                len,
                u64::from(active_now),
                if active_now { len } else { 0 },
            ));
        }
    }
    let summary = buckets
        .iter()
        .map(|(p, n, bytes, cur_n, cur_b)| {
            format!(
                "{p} {n} ({:.1}MB; active {cur_n}, {:.1}MB)",
                *bytes as f64 / 1e6,
                *cur_b as f64 / 1e6,
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "dir={}, faults={}, copies=[{summary}]",
        crate::host::memory_kind_of(&dir.directory.buffer),
        crate::host::memory_kind_of(&dir.faults.buffer),
    )
}

/// Diagnostics snapshot `(active_slots, recent_slots, capacity, reclaimed, exhausted)`.
#[cfg(feature = "diagnostics")]
pub(crate) fn numbered_counts() -> (usize, usize, u32, u64, u64) {
    let (total, recent) = lock_directory().as_ref().map_or((0, 0), |dir| {
        let cur = crate::frame::frame_index();
        let mut t = 0usize;
        let mut r = 0usize;
        for entry in dir.slots.iter().flatten() {
            t += 1;
            if entry.last_frame.get() + IDLE_EVICT_FRAMES > cur {
                r += 1;
            }
        }
        (t, r)
    });
    (
        total,
        recent,
        MAX_SLOTS,
        METRICS.slots_reclaimed.swap(0, Ordering::Relaxed),
        METRICS.slot_exhaustions.swap(0, Ordering::Relaxed),
    )
}

/// Emits the per-frame diagnostics summary for raw-address memory access.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    if lock_directory().is_none() {
        return;
    }
    let (active, recent, cap, reclaimed, exhausted) = numbered_counts();
    let lists = METRICS.lists_scanned.swap(0, Ordering::Relaxed) as f64 / frame_count;
    let ref_n = METRICS.copies_refreshed.swap(0, Ordering::Relaxed) as f64 / frame_count;
    let ref_mb = METRICS.bytes_refreshed.swap(0, Ordering::Relaxed) as f64
        / (frame_count * (1 << 20) as f64);
    let idle_n = METRICS.copies_skipped_idle.swap(0, Ordering::Relaxed) as f64 / frame_count;
    let idle_mb = METRICS.bytes_skipped_idle.swap(0, Ordering::Relaxed) as f64
        / (frame_count * (1 << 20) as f64);
    tracing::debug!(
        "  raw-address memory: slots {active}/{cap} ({recent} active in last {IDLE_EVICT_FRAMES}f) | per-frame: reclaimed {:.1}, exhausted {:.1}, lists {lists:.1}, refreshed {ref_n:.0} ({ref_mb:.1}MB), idle-skipped {idle_n:.0} ({idle_mb:.1}MB)",
        reclaimed as f64 / frame_count,
        exhausted as f64 / frame_count,
    );
}

/// Prepares the 40-bit page directory, fault ring, and per-heap raw-UAV run
/// before a raw-address shader dispatch, refreshing active copies and declaring
/// GPU writes when `writes` is true.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    root_addresses: &[u64],
    root_constants: &[u32],
    writes: bool,
) -> Option<Ready> {
    // Declared BEFORE the mutex guard so dropped shadows retire unlocked.
    let mut to_retire = DeferredRetire(Vec::new());
    let mut guard = lock_directory();
    let dir = match &mut *guard {
        Some(existing) => existing,
        vacant @ None => vacant.insert(PageDirectory::create()?),
    };

    let cur_frame = crate::frame::frame_index();
    dir.active_frame = cur_frame;
    if dir.fault_poll_frame != cur_frame {
        dir.fault_poll_frame = cur_frame;
        dir.rejected_pages.clear();
        dir.drain_gpu_faults();
        if orphan_reclaim_enabled() {
            to_retire.0.extend(dir.collect_orphans());
        }
    }

    for &va in root_addresses {
        dir.premap_with_next_window(va);
    }
    for (idx, &lo_word) in root_constants.iter().enumerate() {
        if let Some(&hi_word) = root_constants.get(idx + 1) {
            if (1..=0xFF).contains(&hi_word) && lo_word >= 0x1_0000 {
                let addr64 = u64::from(lo_word) | (u64::from(hi_word) << 32);
                dir.premap_with_next_window(addr64);
            }
        }
        if lo_word >= 0x0100_0000 {
            dir.premap_with_next_window(u64::from(lo_word) << 8);
        }
    }

    let run_key = std::ptr::from_ref(heap) as usize;
    if !dir.heap_runs.contains_key(&run_key) {
        let base_slot = heap.dynamic(MAX_SLOTS + 1)?;
        heap.null_raw_uav_at(base_slot);
        dir.heap_runs.insert(
            run_key,
            HeapDescriptorRun {
                base_slot,
                bound_epochs: Vec::new(),
                synced_generation: 0,
            },
        );
    }

    let cur_gen = dir.generation;
    let slots_ref = &dir.slots;
    let run = dir.heap_runs.get_mut(&run_key)?;
    if run.synced_generation != cur_gen {
        run.bound_epochs.resize(slots_ref.len(), 0);
        for (idx, entry) in slots_ref.iter().enumerate() {
            let desired_epoch = entry.as_ref().map_or(0, |e| e.epoch_id);
            if run.bound_epochs[idx] == desired_epoch {
                continue;
            }
            let desc_slot = run.base_slot + 1 + idx as u32;
            match entry {
                Some(e) => {
                    let (_, len) = e.active_span();
                    let off = e.piece_slice.map_or(0, |(o, _)| o);
                    heap.raw_uav_at(desc_slot, &e.copy.buffer, off, len);
                }
                None => heap.null_raw_uav_at(desc_slot),
            }
            run.bound_epochs[idx] = desired_epoch;
        }
        run.synced_generation = cur_gen;
    }
    let base_slot = run.base_slot;

    const KEEP_DIR_KEY: usize = usize::MAX - 0x6d;
    let need_keep = list.first_use(KEEP_DIR_KEY);

    let dedup_key = |tag: usize, val: u64| -> usize {
        (3usize << 62) | (tag << 59) | ((val as usize) & ((1usize << 59) - 1))
    };

    let passes = [(0usize, 2usize, true), (1usize, 3usize, writes)];
    for (gen_tag, entry_tag, enabled) in passes {
        if !enabled || !list.first_use(dedup_key(gen_tag, dir.generation)) {
            continue;
        }
        let is_read_pass = entry_tag == 2;
        if is_read_pass {
            METRICS.lists_scanned.fetch_add(1, Ordering::Relaxed);
        }
        for entry in dir.slots.iter().flatten() {
            if !list.first_use(dedup_key(entry_tag, entry.epoch_id)) {
                continue;
            }
            let (span_start, span_len) = entry.active_span();
            if entry.last_frame.get() + IDLE_EVICT_FRAMES <= cur_frame {
                if is_read_pass {
                    METRICS.copies_skipped_idle.fetch_add(1, Ordering::Relaxed);
                    METRICS
                        .bytes_skipped_idle
                        .fetch_add(span_len, Ordering::Relaxed);
                }
                continue;
            }
            if is_read_pass {
                METRICS.copies_refreshed.fetch_add(1, Ordering::Relaxed);
                METRICS
                    .bytes_refreshed
                    .fetch_add(span_len, Ordering::Relaxed);
                entry
                    .copy
                    .refresh(list, span_start, span_len, Ask::sizeless(Who::RtWhole));
            } else if entry.copy.uploaded() {
                crate::bufobj::by_address_store_declared();
            } else {
                entry.copy.gpu_writes(list, span_start, span_len);
            }
        }
    }

    if need_keep {
        list.keep(&dir.directory.buffer);
        list.keep(&dir.faults.buffer);
    }

    Some(Ready {
        directory: dir.directory.gpu_va,
        faults: dir.faults.gpu_va,
        base: base_slot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_someone_else_still_holds_is_never_reclaimed() {
        for holders in [2usize, 3, 16, 64] {
            let idle_for_a_run = u64::from(u32::MAX);
            for now in [0, IDLE_EVICT_FRAMES, 10_000, idle_for_a_run] {
                assert!(
                    !is_orphan_ready(holders, 0, now),
                    "{holders} holders, frame {now}"
                );
            }
        }
    }

    #[test]
    fn a_copy_only_the_table_holds_goes_once_it_has_been_idle_long_enough() {
        for last_use in [100u64, 200] {
            for now in last_use..last_use + IDLE_EVICT_FRAMES {
                assert!(
                    !is_orphan_ready(1, last_use, now),
                    "used {last_use}, asked {now}"
                );
            }
            for now in [
                last_use + IDLE_EVICT_FRAMES,
                last_use + 50,
                last_use + 10 * IDLE_EVICT_FRAMES,
            ] {
                assert!(
                    is_orphan_ready(1, last_use, now),
                    "used {last_use}, asked {now}"
                );
            }
            // A clock behind the last use never reclaims.
            assert!(!is_orphan_ready(1, last_use, last_use - 1));
        }
    }
}

#[cfg(test)]
mod old_edges {
    use super::*;

    fn panics<R>(work: impl FnOnce() -> R) -> Result<R, ()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).map_err(|_| ())
    }

    /// Whether this build checks integer overflow (debug and test builds
    /// do, `--release` does not).
    fn overflow_checked() -> bool {
        panics(|| std::hint::black_box(u64::MAX) + std::hint::black_box(1)).is_err()
    }

    /// As the old code (read): the frame sum is plain. Near `u64::MAX` it
    /// panics where overflow is checked and wraps where it is not, where the
    /// sum wraps to a small number and the copy counts as idle.
    #[test]
    fn a_last_use_near_the_top_of_the_frame_count_overflows() {
        let near_top = u64::MAX - (IDLE_EVICT_FRAMES - 1);
        let outcome = panics(|| is_orphan_ready(1, near_top, 0));
        if overflow_checked() {
            assert!(outcome.is_err());
        } else {
            assert_eq!(outcome, Ok(true));
        }
        assert_eq!(panics(|| is_orphan_ready(1, near_top - 1, 0)), Ok(false));
    }
}
