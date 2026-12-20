//! Ledger of the host D3D12 memory the layer holds.
//!
//! Live VRAM (`MemoryPlace::Vram`) and system RAM (`MemoryPlace::Pc`) are counted per
//! [`HostPool`] without a lock on the create or destroy path. Committed resources
//! and whole heaps carry a small COM object as private data
//! (`AccountingSentinel`); D3D12 releases it when the object dies, and its
//! last release takes the object's bytes off the ledger.

use std::{
    ffi::c_void,
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use windows::{
    Win32::{
        Foundation::{E_NOINTERFACE, E_POINTER, S_OK},
        Graphics::Direct3D12::{
            D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_MEMORY_POOL_L1, D3D12_RESOURCE_DIMENSION_BUFFER,
            ID3D12Heap, ID3D12Object, ID3D12Resource,
        },
    },
    core::{GUID, HRESULT, IUnknown, Interface},
};

/// One table defines the pools: their order (the ledger index), the list
/// `POOLS` and the text each shows in logs and the HUD.
macro_rules! pool_table {
    ($($variant:ident: $key:literal, $label:literal;)*) => {
        /// What a host D3D12 allocation is for.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(usize)]
        pub(crate) enum HostPool {
            $($variant,)*
        }

        /// Every [`HostPool`], in ledger order.
        pub(crate) const POOLS: [HostPool; 13] = [$(HostPool::$variant,)*];

        impl HostPool {
            /// Locale key and English fallback of the pool's label.
            fn label_texts(self) -> (&'static str, &'static str) {
                match self {
                    $(HostPool::$variant => ($key, $label),)*
                }
            }
        }
    };
}

pool_table! {
    Streamed: "pool.streamed", "streamed textures";
    Textures: "pool.textures", "texture objects";
    Copies: "pool.copies", "title memory copies";
    FedHeap: "pool.fed_heap", "fed graphics heap";
    Geometry: "pool.geometry", "geometry pieces";
    RayTracing: "pool.ray_tracing", "ray tracing";
    Bind: "pool.bind", "bind scratch, tables";
    FrameGen: "pool.frame_gen", "frame generation";
    Sharpen: "pool.sharpen", "sharpening";
    Upload: "pool.upload", "upload, staging";
    ReadBack: "pool.read_back", "read-backs";
    Diagnostics: "pool.diagnostics", "diagnostics";
    AliasPool: "pool.alias_pool", "alias pool, shared";
}

const POOL_COUNT: usize = POOLS.len();
const BUFFER_PLACEMENT_GRANULARITY: u64 = 64 << 10;

impl HostPool {
    /// Label for logs and the performance HUD, in the user's language when known.
    pub(crate) fn label(self) -> &'static str {
        let (key, english) = self.label_texts();
        pegasus_core::i18n::lookup(key).unwrap_or(english)
    }
}

/// Where a host D3D12 heap lives. The value indexes the two-entry arrays below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum MemoryPlace {
    /// Video memory: `DEFAULT`, `GPU_UPLOAD`, or `CUSTOM` in pool `L1`.
    Vram,
    /// System memory: `UPLOAD`, `READBACK`, or `CUSTOM` in pool `L0`.
    Pc,
}

/// Sorts a heap's properties into video memory (`MemoryPlace::Vram`) or system memory (`MemoryPlace::Pc`).
pub(crate) fn place_of(props: &D3D12_HEAP_PROPERTIES) -> MemoryPlace {
    let kind = props.Type;
    let card_type = kind == D3D12_HEAP_TYPE_DEFAULT || kind == D3D12_HEAP_TYPE_GPU_UPLOAD;
    let card_custom =
        kind == D3D12_HEAP_TYPE_CUSTOM && props.MemoryPoolPreference == D3D12_MEMORY_POOL_L1;
    if card_type || card_custom {
        MemoryPlace::Vram
    } else {
        MemoryPlace::Pc
    }
}

struct MemoryLedger {
    live_by_pool: [[AtomicU64; 2]; POOL_COUNT],
    suballoc_heap_bytes: [AtomicU64; 2],
    suballoc_used_bytes: [AtomicU64; 2],
    untagged_objects: AtomicU64,
    title_wc_allocator: AtomicU64,
}

impl MemoryLedger {
    const fn zero() -> Self {
        Self {
            live_by_pool: [const { [const { AtomicU64::new(0) }; 2] }; POOL_COUNT],
            suballoc_heap_bytes: [const { AtomicU64::new(0) }; 2],
            suballoc_used_bytes: [const { AtomicU64::new(0) }; 2],
            untagged_objects: AtomicU64::new(0),
            title_wc_allocator: AtomicU64::new(0),
        }
    }

    #[inline]
    fn cell(&self, bucket: HostPool, domain: MemoryPlace) -> &AtomicU64 {
        &self.live_by_pool[bucket as usize][domain as usize]
    }

    #[inline]
    fn credit(&self, bucket: HostPool, domain: MemoryPlace, amount: u64) {
        self.cell(bucket, domain)
            .fetch_add(amount, Ordering::Relaxed);
    }

    #[inline]
    fn debit(&self, bucket: HostPool, domain: MemoryPlace, amount: u64) {
        self.cell(bucket, domain)
            .fetch_sub(amount, Ordering::Relaxed);
    }
}

static LEDGER: MemoryLedger = MemoryLedger::zero();

/// Accounts for a committed D3D12 resource under `pool` until D3D12 destroys it.
pub(crate) fn committed(
    bucket: HostPool,
    heap_props: &D3D12_HEAP_PROPERTIES,
    resource: &ID3D12Resource,
) {
    // SAFETY: the resource is alive; GetDesc only reads it.
    let described = unsafe { resource.GetDesc() };
    let byte_size = if described.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        // Buffers take whole 64 KiB placement units.
        described
            .Width
            .next_multiple_of(BUFFER_PLACEMENT_GRANULARITY)
    } else {
        let Some(host) = crate::host::host() else {
            return;
        };
        // SAFETY: the device is alive; the call only reads the description.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[described]) };
        info.SizeInBytes
    };
    attach_sentinel(resource, bucket, place_of(heap_props), byte_size);
}

/// Accounts for an entire standalone D3D12 heap under `pool` until D3D12 destroys it.
pub(crate) fn heap(bucket: HostPool, d3d_heap: &ID3D12Heap) {
    // SAFETY: the heap is alive; GetDesc only reads it.
    let described = unsafe { d3d_heap.GetDesc() };
    attach_sentinel(
        d3d_heap,
        bucket,
        place_of(&described.Properties),
        described.SizeInBytes,
    );
}

/// Records creation of a sub-allocated backing heap (`crate::heaps`).
pub(crate) fn heap_of_pieces(domain: MemoryPlace, amount: u64) {
    LEDGER.suballoc_heap_bytes[domain as usize].fetch_add(amount, Ordering::Relaxed);
}

/// Records destruction of a sub-allocated backing heap (`crate::heaps`).
pub(crate) fn heap_of_pieces_gone(domain: MemoryPlace, amount: u64) {
    LEDGER.suballoc_heap_bytes[domain as usize].fetch_sub(amount, Ordering::Relaxed);
}

/// Records checkout of a placed slice from a sub-allocated heap.
pub(crate) fn piece(bucket: HostPool, domain: MemoryPlace, amount: u64) {
    LEDGER.credit(bucket, domain, amount);
    LEDGER.suballoc_used_bytes[domain as usize].fetch_add(amount, Ordering::Relaxed);
}

/// Records return of a placed slice to its sub-allocated heap.
pub(crate) fn piece_back(bucket: HostPool, domain: MemoryPlace, amount: u64) {
    LEDGER.debit(bucket, domain, amount);
    LEDGER.suballoc_used_bytes[domain as usize].fetch_sub(amount, Ordering::Relaxed);
}

/// Private-data GUID tagging resources/heaps with an [`AccountingSentinel`].
const SENTINEL_GUID: GUID = GUID::from_u128(0x2b7e_41c9_d305_4a86_b1f2_6c0e_93a5_d71b);

/// The three `IUnknown` entries, in COM order.
#[repr(C)]
struct SentinelVtbl {
    query_interface_fn:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref_fn: unsafe extern "system" fn(*mut c_void) -> u32,
    release_fn: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// A COM object with nothing but a reference count and the bytes it stands for.
/// The table pointer must stay the first field.
#[repr(C)]
struct AccountingSentinel {
    vtbl: &'static SentinelVtbl,
    ref_count: AtomicU32,
    bucket: HostPool,
    domain: MemoryPlace,
    amount: u64,
}

static SENTINEL_VTBL: SentinelVtbl = SentinelVtbl {
    query_interface_fn: AccountingSentinel::qi,
    add_ref_fn: AccountingSentinel::inc,
    release_fn: AccountingSentinel::dec,
};

impl AccountingSentinel {
    fn into_unknown(bucket: HostPool, domain: MemoryPlace, amount: u64) -> IUnknown {
        let boxed = Box::new(AccountingSentinel {
            vtbl: &SENTINEL_VTBL,
            ref_count: AtomicU32::new(1),
            bucket,
            domain,
            amount,
        });
        // SAFETY: the table pointer sits at offset 0 as `IUnknown` expects; the
        // one reference the box starts with moves into the returned interface.
        unsafe { IUnknown::from_raw(Box::into_raw(boxed).cast()) }
    }

    unsafe extern "system" fn qi(
        this: *mut c_void,
        iid: *const GUID,
        out_ptr: *mut *mut c_void,
    ) -> HRESULT {
        if out_ptr.is_null() {
            return E_POINTER;
        }
        // SAFETY: COM hands valid pointers; `this` is a live sentinel.
        let wants_unknown = !iid.is_null() && unsafe { *iid } == IUnknown::IID;
        // SAFETY: `out_ptr` was checked above.
        unsafe {
            if wants_unknown {
                Self::inc(this);
                out_ptr.write(this);
                return S_OK;
            }
            out_ptr.write(std::ptr::null_mut());
        }
        E_NOINTERFACE
    }

    /// The live sentinel behind a COM `this` pointer.
    ///
    /// # Safety
    /// `this` must point to a sentinel made by `into_unknown` that is still alive.
    unsafe fn counter<'a>(this: *mut c_void) -> &'a AtomicU32 {
        // SAFETY: guaranteed by the caller.
        unsafe { &(*this.cast::<AccountingSentinel>()).ref_count }
    }

    unsafe extern "system" fn inc(this: *mut c_void) -> u32 {
        // SAFETY: COM only calls this on a live sentinel.
        let count = unsafe { Self::counter(this) };
        count.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn dec(this: *mut c_void) -> u32 {
        // SAFETY: COM only calls this on a live sentinel. AcqRel orders every
        // earlier use before the free below.
        let count = unsafe { Self::counter(this) };
        let before = count.fetch_sub(1, Ordering::AcqRel);
        if before == 1 {
            // SAFETY: the last release; the box from `into_unknown` is freed here.
            let last = unsafe { Box::from_raw(this.cast::<AccountingSentinel>()) };
            LEDGER.debit(last.bucket, last.domain, last.amount);
        }
        before - 1
    }
}

fn attach_sentinel(object: &ID3D12Object, bucket: HostPool, domain: MemoryPlace, amount: u64) {
    let sentinel = AccountingSentinel::into_unknown(bucket, domain, amount);
    // Credit first: if D3D12 refuses the sentinel, dropping it debits the same amount.
    LEDGER.credit(bucket, domain, amount);
    // SAFETY: live D3D12 object; D3D12 AddRefs `sentinel` and releases it upon object destruction.
    if let Err(err) = unsafe { object.SetPrivateDataInterface(&SENTINEL_GUID, &sentinel) } {
        if LEDGER.untagged_objects.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                error = %err,
                pool = bucket.label(),
                bytes = amount,
                "hostmem: SetPrivateDataInterface rejected (logged once)"
            );
        }
    }
}

/// Point-in-time snapshot of host D3D12 memory grouped by [`HostPool`] and [`MemoryPlace`].
pub(crate) struct HostAccount {
    pub(crate) pools: [[u64; 2]; POOL_COUNT],
    pub(crate) free_bytes: [u64; 2],
    pub(crate) streamed_spare: u64,
}

impl HostAccount {
    /// Total bytes held in `domain` across all named pools plus unallocated heap headroom.
    pub(crate) fn total(&self, domain: MemoryPlace) -> u64 {
        let column = domain as usize;
        let held: u64 = self.pools.iter().map(|per_place| per_place[column]).sum();
        held + self.free_bytes[column]
    }

    /// Non-empty pools in `domain`, largest first.
    pub(crate) fn largest(&self, domain: MemoryPlace) -> Vec<(HostPool, u64)> {
        let column = domain as usize;
        let mut used: Vec<(HostPool, u64)> = POOLS
            .into_iter()
            .map(|bucket| (bucket, self.pools[bucket as usize][column]))
            .filter(|&(_, amount)| amount != 0)
            .collect();
        used.sort_by_key(|&(_, amount)| std::cmp::Reverse(amount));
        used
    }
}

/// Reads the ledger now, with the streamed-texture heaps from D3D12MA added in.
pub(crate) fn read_ledger() -> HostAccount {
    const CARD: usize = MemoryPlace::Vram as usize;
    let mut held = [[0u64; 2]; POOL_COUNT];
    for (row, cells) in held.iter_mut().zip(&LEDGER.live_by_pool) {
        *row = [0, 1].map(|column| cells[column].load(Ordering::Relaxed));
    }
    let headroom = [0, 1].map(|column| {
        let made = LEDGER.suballoc_heap_bytes[column].load(Ordering::Relaxed);
        made.saturating_sub(LEDGER.suballoc_used_bytes[column].load(Ordering::Relaxed))
    });
    let [tex_heaps, tex_used] = crate::texheap::pool_bytes().unwrap_or_default();
    let tex_headroom = tex_heaps.saturating_sub(tex_used);
    held[HostPool::Streamed as usize][CARD] += tex_used;
    let mut spare = headroom;
    spare[CARD] += tex_headroom;
    HostAccount {
        pools: held,
        free_bytes: spare,
        streamed_spare: tex_headroom,
    }
}

/// Registers the title's write-combined external-heap allocator address for diagnostic sampling.
pub fn note_title_wc_allocator(allocator_addr: usize) {
    LEDGER
        .title_wc_allocator
        .store(allocator_addr as u64, Ordering::Relaxed);
}

/// Reads `(allocated_bytes, total_capacity, largest_alloc)` from the title's WC heap allocator.
fn read_title_wc_stats() -> Option<[u64; 3]> {
    // Byte offsets of the three counters inside the allocator object.
    const OFF_USED: usize = 88;
    const OFF_CAPACITY: usize = 48;
    const OFF_LARGEST: usize = 128;
    let raw = LEDGER.title_wc_allocator.load(Ordering::Relaxed) as usize;
    let allocator = std::num::NonZeroUsize::new(raw)?.get();
    // SAFETY: the allocator is a static object in the loaded title image and
    // its u64 counters are 8-byte aligned.
    let counter = |off: usize| unsafe { ((allocator + off) as *const u64).read_volatile() };
    Some([
        counter(OFF_USED),
        counter(OFF_CAPACITY),
        counter(OFF_LARGEST),
    ])
}

const REPORT_INTERVAL_MS: u64 = Duration::from_secs(30).as_millis() as u64;

struct ReportClock {
    origin: OnceLock<Instant>,
    last_emit_ms: AtomicU64,
    prev_over_budget: AtomicBool,
}

impl ReportClock {
    const fn new() -> Self {
        Self {
            origin: OnceLock::new(),
            last_emit_ms: AtomicU64::new(0),
            prev_over_budget: AtomicBool::new(false),
        }
    }
}

static REPORT_CLOCK: ReportClock = ReportClock::new();

/// Whether the card's use has just gone over its budget: `over_now`, and
/// not over at the last look. The look is stored every time, so the next
/// time it goes over says so again.
fn just_crossed(was_over: &AtomicBool, over_now: bool) -> bool {
    let before = was_over.swap(over_now, Ordering::Relaxed);
    over_now && !before
}

/// Invoked once per second; logs a structured host-memory breakdown every 30s or
/// immediately when dedicated VRAM consumption crosses the DXGI budget.
pub(crate) fn per_second() {
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let epoch = *REPORT_CLOCK.origin.get_or_init(Instant::now);
    let elapsed_ms = epoch.elapsed().as_millis() as u64;
    let mem_groups = crate::host::host().and_then(|h| h.video_memory_groups());
    let over_now = mem_groups.is_some_and(|[local, _]| local[1] > local[0]);
    let crossed_over = just_crossed(&REPORT_CLOCK.prev_over_budget, over_now);
    let last_ms = REPORT_CLOCK.last_emit_ms.load(Ordering::Relaxed);
    if !crossed_over && elapsed_ms < last_ms + REPORT_INTERVAL_MS {
        return;
    }
    REPORT_CLOCK
        .last_emit_ms
        .store(elapsed_ms, Ordering::Relaxed);
    emit_summary_line(mem_groups, crossed_over);
}

/// Render counters directly into the report, preserving empty fields and input order.
pub(crate) fn report_list<T>(
    rows: impl IntoIterator<Item = T>,
    separator: &str,
    empty: &str,
    mut render: impl FnMut(&mut String, T) -> std::fmt::Result,
) -> String {
    let mut rows = rows.into_iter();
    let Some(first) = rows.next() else {
        return empty.to_owned();
    };
    let mut text = String::new();
    render(&mut text, first).expect("write to String");
    for row in rows {
        text.push_str(separator);
        render(&mut text, row).expect("write to String");
    }
    text
}

fn emit_summary_line(groups: Option<[[u64; 4]; 2]>, crossed_budget: bool) {
    let to_mb = |b: u64| b >> 20;
    let acct = read_ledger();
    let kept_mips = crate::mips::store_idle_bytes();

    use std::fmt::Write as _;
    let format_pools = |place| {
        report_list(acct.largest(place), ", ", "", |out, (bucket, amount)| {
            write!(out, "{} {}MB", bucket.label(), to_mb(amount))?;
            if matches!(bucket, HostPool::Streamed) {
                write!(out, " (kept mips {}MB)", to_mb(kept_mips))?;
            }
            Ok(())
        })
    };

    let card_total = acct.total(MemoryPlace::Vram);
    let dxgi_summary = match groups {
        Some([local, shared]) => {
            let untracked_mb = (local[1] as i64 - card_total as i64) / (1 << 20);
            format!(
                "dxgi local {}MB/{}MB, shared {}MB/{}MB, runtime/driver/other {}MB",
                to_mb(local[1]),
                to_mb(local[0]),
                to_mb(shared[1]),
                to_mb(shared[0]),
                untracked_mb,
            )
        }
        None => String::from("dxgi memory figures unavailable"),
    };

    let wc_summary = match read_title_wc_stats() {
        Some([used, cap, largest]) if cap > 0 => {
            let demand_part = match crate::wcdemand::demand_figures() {
                Some(([cur, peak, veh_pg, refused], [c_n, c_ms, d_n, d_ms])) => format!(
                    " | demand commit {}MB (peak {}MB, veh_faults {veh_pg}, refused {refused}, {c_n:.1}c/{c_ms:.3}ms, {d_n:.1}d/{d_ms:.3}ms)",
                    to_mb(cur),
                    to_mb(peak),
                ),
                None => String::from(" | committed whole"),
            };
            format!(
                "; title WC heap {}MB/{}MB (max alloc {}MB){demand_part}",
                to_mb(used),
                to_mb(cap),
                to_mb(largest),
            )
        }
        _ => String::new(),
    };

    let untagged = LEDGER.untagged_objects.load(Ordering::Relaxed);
    let untagged_note = if untagged == 0 {
        String::new()
    } else {
        format!("; {untagged} untagged objects")
    };

    tracing::debug!(
        "hostmem{}: VRAM {}MB [{}] (free {}MB, streamed_free {}MB) | RAM {}MB [{}] (free {}MB) | {dxgi_summary}{wc_summary}{untagged_note}{}",
        if crossed_budget { " [OVER BUDGET]" } else { "" },
        to_mb(card_total),
        format_pools(MemoryPlace::Vram),
        to_mb(acct.free_bytes[MemoryPlace::Vram as usize]),
        to_mb(acct.streamed_spare),
        to_mb(acct.total(MemoryPlace::Pc)),
        format_pools(MemoryPlace::Pc),
        to_mb(acct.free_bytes[MemoryPlace::Pc as usize]),
        crate::cardmem::line(&acct, kept_mips),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL,
        D3D12_MEMORY_POOL_L0,
    };

    #[test]
    fn report_lists_distinguish_absent_and_empty_fields() {
        use std::fmt::Write as _;
        let list =
            |fields: &[&str]| report_list(fields, "; ", "none", |s, field| write!(s, "{field}"));
        assert_eq!(list(&[]), "none");
        assert_eq!(list(&[""]), "");
        assert_eq!(list(&["z"]), "z");
        assert_eq!(list(&["z", "", "a"]), "z; ; a");
    }

    fn props_of(kind: D3D12_HEAP_TYPE, pool: D3D12_MEMORY_POOL) -> D3D12_HEAP_PROPERTIES {
        D3D12_HEAP_PROPERTIES {
            Type: kind,
            MemoryPoolPreference: pool,
            ..Default::default()
        }
    }

    #[test]
    fn heap_types_sort_into_card_and_system_memory() {
        let unset = D3D12_MEMORY_POOL::default();
        let expected = [
            (D3D12_HEAP_TYPE_DEFAULT, unset, MemoryPlace::Vram),
            (D3D12_HEAP_TYPE_GPU_UPLOAD, unset, MemoryPlace::Vram),
            (
                D3D12_HEAP_TYPE_CUSTOM,
                D3D12_MEMORY_POOL_L1,
                MemoryPlace::Vram,
            ),
            (
                D3D12_HEAP_TYPE_CUSTOM,
                D3D12_MEMORY_POOL_L0,
                MemoryPlace::Pc,
            ),
            (D3D12_HEAP_TYPE_UPLOAD, unset, MemoryPlace::Pc),
            (D3D12_HEAP_TYPE_READBACK, unset, MemoryPlace::Pc),
        ];
        for (kind, pool, home) in expected {
            assert_eq!(
                place_of(&props_of(kind, pool)),
                home,
                "{kind:?} in {pool:?}"
            );
        }
    }

    #[test]
    fn totals_add_headroom_and_largest_lists_biggest_first() {
        let card = MemoryPlace::Vram as usize;
        let system = MemoryPlace::Pc as usize;
        let mut held = [[0u64; 2]; POOL_COUNT];
        held[HostPool::Textures as usize][card] = 300;
        held[HostPool::RayTracing as usize][card] = 900;
        held[HostPool::Upload as usize][system] = 512;
        let snapshot = HostAccount {
            pools: held,
            free_bytes: [100, 64],
            streamed_spare: 40,
        };

        assert_eq!(snapshot.total(MemoryPlace::Vram), 900 + 300 + 100);
        assert_eq!(snapshot.total(MemoryPlace::Pc), 512 + 64);
        assert_eq!(
            snapshot.largest(MemoryPlace::Vram),
            [(HostPool::RayTracing, 900), (HostPool::Textures, 300)]
        );
        assert_eq!(snapshot.largest(MemoryPlace::Pc), [(HostPool::Upload, 512)]);
    }

    #[test]
    fn last_release_of_the_sentinel_takes_its_bytes_off() {
        let live = || {
            LEDGER
                .cell(HostPool::Diagnostics, MemoryPlace::Pc)
                .load(Ordering::Relaxed)
        };
        let start = live();
        LEDGER.credit(HostPool::Diagnostics, MemoryPlace::Pc, 4096);
        let first = AccountingSentinel::into_unknown(HostPool::Diagnostics, MemoryPlace::Pc, 4096);
        let other = first.clone();
        drop(first);
        // One reference left: still counted.
        assert_eq!(live(), start + 4096);
        drop(other);
        assert_eq!(live(), start);
    }
}

#[cfg(test)]
mod crossing {
    use super::*;

    /// As the old code (read): the last look is swapped in every second,
    /// so going over, back under and over again says so twice.
    #[test]
    fn going_over_the_budget_again_is_said_again() {
        let was_over = AtomicBool::new(false);
        let looks = [false, true, true, false, true, true, false, false, true];
        let said: Vec<bool> = looks
            .iter()
            .map(|&over| just_crossed(&was_over, over))
            .collect();
        assert_eq!(
            said,
            [false, true, false, false, true, false, false, false, true]
        );
    }
}
