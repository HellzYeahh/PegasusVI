//! The store of finished mip textures, by content.
//!
//! A mip texture is named by what its bytes are: the hash of its mip file's
//! path (file record +36), the texinfo's index in that file, and the first
//! title level it holds. Not by the file index or texinfo address, which
//! are reused after an unregister, nor by the texture key alone, which two
//! files may share. The name ignores how the bytes were read (whole or in
//! place, shifted or not): the detiling undoes that, so the texels on the
//! card are the same. `PEGASUS_KEPT_CHECK` tests that assumption.
//!
//! A texture enters when a change that read it finishes with every piece
//! filled (its reads plus card copies from a texture that was whole too).
//! Its users are the handles showing it and the open changes that took it.
//! When the last user goes, a texture the host made is kept instead of
//! retired. Opening a change asks the store first: a hit takes that texture
//! with no read, no detiling and no copy, and finishes in its turn.
//!
//! Showing a found texture is safe: it was entered only after the change
//! that filled it queued all of its writes, under the queue's lock, ahead
//! of its own swap; the found change's swap is queued later still.
//!
//! **Ceiling.** Kept textures are a cache inside the card's budget
//! (`crate::cardmem`). Far below the target nothing is dropped. Near it the
//! oldest kept textures are dropped until the host texture heaps' free
//! space covers `use + reserve - target`; with no budget reported nothing is
//! kept at all. Free heap space is the measure, not the system's figure,
//! because a dropped texture's memory goes back to its heap and the heap
//! stays: judged by the system's figure alone, a driven run with a 15 GB
//! limit emptied 3.4 GB of kept textures in six seconds with no change in
//! use. Bytes just dropped count as free until their textures can be gone.
//! Nothing with a user is ever dropped, and the title's pool count never
//! includes a kept texture.

use std::collections::HashMap;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, OnceLock};

use super::RangeKind;
use super::detile::Piece;
use super::report::{Doubt, Tally, doubt, tally};
use super::with_layer;
use crate::{
    cardmem,
    texevents::{LevelShape, RegistryTexture},
};

/// A texture's content name.
#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub(super) struct Name {
    pub(super) path: u32,
    pub(super) index: u32,
    pub(super) first: u32,
}

/// Under the check: a hash of each piece's detiled bytes, with the kind of
/// read and `shifted` of the handle that brought it.
pub(super) type Hashes = BTreeMap<Piece, (u64, RangeKind, bool)>;

/// Lock-free mirrors of `Stock::idle.len()`, `Stock::idle_bytes`, deferred
/// `given_up` count/bytes, and the last frame checked so idle submissions and
/// telemetry skip `LAYER.lock()`.
static STOCK_IDLE_COUNT: AtomicUsize = AtomicUsize::new(0);
static STOCK_IDLE_BYTES: AtomicU64 = AtomicU64::new(0);
static GIVEN_UP_COUNT: AtomicUsize = AtomicUsize::new(0);
static GIVEN_UP_BYTES: AtomicU64 = AtomicU64::new(0);
static STOCK_LAST_CHECK_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

#[inline]
pub(super) fn sync_idle_mirrors(stock: &Stock, given_up_count: usize, given_up_bytes: u64) {
    STOCK_IDLE_BYTES.store(stock.idle_bytes, Relaxed);
    GIVEN_UP_BYTES.store(given_up_bytes, Relaxed);
    GIVEN_UP_COUNT.store(given_up_count, Relaxed);
    STOCK_LAST_CHECK_FRAME.store(stock.looked_at.unwrap_or(u64::MAX), Relaxed);
    STOCK_IDLE_COUNT.store(stock.idle.len(), Release);
}
/// Always-on kept-mip store telemetry counters (populated even in release builds).
static STOCK_HITS: AtomicU64 = AtomicU64::new(0);
static STOCK_MISSES: AtomicU64 = AtomicU64::new(0);
static STOCK_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static STOCK_EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static STOCK_READS_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of kept-mip store residency and hit/eviction counters.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StockTelemetry {
    pub(crate) idle_count: usize,
    pub(crate) idle_bytes: u64,
    pub(crate) ceiling: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) evictions: u64,
    pub(crate) evicted_bytes: u64,
    pub(crate) reads_saved_bytes: u64,
}

pub(super) fn note_read_saved(bytes: u64) {
    STOCK_READS_SAVED_BYTES.fetch_add(bytes, Relaxed);
}

pub(crate) fn stock_telemetry() -> StockTelemetry {
    let (idle_count, idle_bytes, ceiling) = with_layer(|layer| {
        (
            layer.store.idle.len(),
            layer.store.idle_bytes,
            layer.store.ceiling,
        )
    });
    StockTelemetry {
        idle_count,
        idle_bytes,
        ceiling,
        hits: STOCK_HITS.load(Relaxed),
        misses: STOCK_MISSES.load(Relaxed),
        evictions: STOCK_EVICTIONS.load(Relaxed),
        evicted_bytes: STOCK_EVICTED_BYTES.load(Relaxed),
        reads_saved_bytes: STOCK_READS_SAVED_BYTES.load(Relaxed),
    }
}

/// Frames after a drop before its bytes count as the allocator's free space:
/// slots may keep the texture for `crate::texevents`' two frames of linger,
/// and its memory goes once the submissions running at the drop end
/// (`crate::host::retire`).
const SETTLE_FRAMES: u64 = 3;

pub(super) struct Item {
    texture: Arc<RegistryTexture>,
    /// The description it was made for; a lookup with another misses.
    desc_key: [u32; 14],
    /// Handles showing it plus open changes that took it; 0 means kept.
    user_count: u32,
    /// Kept: its place in [`Stock::kept`] and its size.
    kept_at: u64,
    size: u64,
    fill_hashes: Option<Arc<Hashes>>,
}

/// Bytes dropped that the system may still be counting.
struct Going {
    submitted: u64,
    frame: u64,
    bytes: u64,
}

#[derive(Default)]
pub(super) struct Stock {
    pub(super) named: HashMap<Name, Item>,
    /// Kept textures, oldest keep first.
    pub(super) idle: BTreeMap<u64, Name>,
    clock: u64,
    pub(super) idle_bytes: u64,
    going: VecDeque<Going>,
    /// The frame of the last look at the card, and the ceiling it set (0
    /// without a budget).
    looked_at: Option<u64>,
    ceiling: u64,
}

#[cfg(test)]
impl Item {
    pub(super) fn users(&self) -> u32 {
        self.user_count
    }
}

impl Stock {
    /// `content`'s texture for a change of a handle described by `wanted`,
    /// with its hashes; the change becomes a user. None on a miss (counted).
    pub(super) fn take_user(
        &mut self,
        content: Name,
        wanted: &[u32; 14],
        texinfo: usize,
    ) -> Option<(Arc<RegistryTexture>, Option<Arc<Hashes>>)> {
        let Some(entry) = self.named.get_mut(&content) else {
            tally(Tally::NotFound, 1);
            STOCK_MISSES.fetch_add(1, Relaxed);
            return None;
        };
        if entry.desc_key != *wanted {
            let theirs = entry.desc_key;
            doubt(Doubt::KeptOtherDesc, || {
                format!(
                    "{content:?} (texinfo {texinfo:#x}) wanted as {wanted:x?} but stored as {theirs:x?}"
                )
            });
            tally(Tally::NotFound, 1);
            STOCK_MISSES.fetch_add(1, Relaxed);
            return None;
        }
        if entry.texture.refused_memory() {
            tally(Tally::NotFound, 1);
            STOCK_MISSES.fetch_add(1, Relaxed);
            return None;
        }
        if entry.user_count > 0 {
            tally(Tally::FromShown, 1);
        } else {
            self.idle.remove(&entry.kept_at);
            self.idle_bytes = self.idle_bytes.saturating_sub(entry.size);
            tally(Tally::FromKept, 1);
            STOCK_HITS.fetch_add(1, Relaxed);
        }
        entry.user_count += 1;
        Some((entry.texture.clone(), entry.fill_hashes.clone()))
    }

    /// `texture`, a finished texture of `content` that a handle now shows,
    /// read by its own change: indexed with that handle as user. Not when a
    /// texture of the name has users already (read again while another was
    /// on its way): then it is shown but left out. A kept one of the name
    /// gives way to it.
    pub(super) fn index(
        &mut self,
        content: Name,
        desc_key: [u32; 14],
        texture: &Arc<RegistryTexture>,
        fill_hashes: Option<Arc<Hashes>>,
    ) -> bool {
        if let Some(old) = self.named.get(&content) {
            if old.user_count != 0 {
                tally(Tally::NotIndexed, 1);
                return false;
            }
            self.idle.remove(&old.kept_at);
            self.idle_bytes = self.idle_bytes.saturating_sub(old.size);
            tally(Tally::Superseded, 1);
        }
        let entry = Item {
            texture: Arc::clone(texture),
            desc_key,
            user_count: 1,
            kept_at: 0,
            size: 0,
            fill_hashes,
        };
        self.named.insert(content, entry);
        true
    }

    /// A user of `name`'s texture `hosted` is gone. The last one turns it
    /// into a kept texture if the host made it, or removes it.
    pub(super) fn drop_user(&mut self, name: Name, hosted: &Arc<RegistryTexture>) {
        let Some(entry) = self.named.get_mut(&name) else {
            return;
        };
        if !Arc::ptr_eq(&entry.texture, hosted) {
            return;
        }
        entry.user_count = entry.user_count.saturating_sub(1);
        if entry.user_count != 0 {
            return;
        }
        match entry.texture.bytes() {
            None => {
                drop(self.named.remove(&name));
            }
            Some(size) => {
                self.clock += 1;
                entry.kept_at = self.clock;
                entry.size = size;
                self.idle.insert(self.clock, name);
                self.idle_bytes += size;
                tally(Tally::KeptNew, 1);
                self.look();
            }
        }
    }

    /// Refreshes and returns the unified VRAM retention ceiling (covering both
    /// idle `Stock` textures and live deferred-shrink `given_up` top mips),
    /// strictly honoring `low_vram` 8 GB and `resident` pressure budgets.
    pub(super) fn unified_ceiling(&mut self) -> u64 {
        #[cfg(test)]
        if let Some(forced) = super::given_up::TEST_CEILING.with(std::cell::Cell::get) {
            self.ceiling = forced;
            return forced;
        }
        let Some(card) = crate::cardmem::figures() else {
            self.ceiling = 0;
            return 0;
        };
        let vram_pressure = crate::resident::vram_pressure();
        let host_pressure = crate::resident::host_memory_pressure();
        let avail_phys = crate::resident::last_avail_phys();
        let commit_spare = crate::resident::last_commit_spare();
        let total_phys = crate::host::total_physical_ram().unwrap_or(0);
        self.ceiling = if crate::low_vram::is_active() {
            let base =
                crate::low_vram::kept_mip_ceiling(card.budget_bytes, card.in_use, cap_from_env());
            low_vram_ceiling_for_split(base, vram_pressure, avail_phys, commit_spare)
        } else {
            ceiling_for_split(
                card.working_ceiling(),
                total_phys,
                cap_from_env(),
                crate::resident::is_active(),
                vram_pressure,
                host_pressure,
                avail_phys,
                commit_spare,
            )
        };
        self.ceiling
    }

    /// Evicts oldest idle `Stock` entries until `idle_bytes + given_up_bytes <= ceiling`.
    pub(super) fn trim_idle_for_unified_cap(&mut self, given_up_bytes: u64, ceiling: u64) {
        let frame = crate::frame::frame_index();
        while !self.idle.is_empty()
            && (ceiling == 0 || self.idle_bytes.saturating_add(given_up_bytes) > ceiling)
        {
            if self.evict_oldest(frame).is_none() {
                break;
            }
        }
    }

    /// Drops kept textures, oldest first, until the host texture heaps have
    /// the free space the card's budget asks for. The card is asked once a
    /// frame; the ceiling holds at every keep, as one frame can release many.
    fn look(&mut self) {
        if self.idle.first_key_value().is_none() {
            return;
        }
        let frame = crate::frame::frame_index();
        if self.looked_at == Some(frame) {
            self.shrink_to_ceiling(frame);
            return;
        }
        self.looked_at = Some(frame);
        let done = crate::host::finished_through();
        self.going
            .retain(|g| done < g.submitted || frame < g.frame + SETTLE_FRAMES);
        let Some(card) = crate::cardmem::figures() else {
            doubt(Doubt::KeptNoBudget, || {
                "no memory budget reported for the card; keeping nothing".to_owned()
            });
            self.ceiling = 0;
            self.shrink_to_ceiling(frame);
            return;
        };
        let vram_pressure = crate::resident::vram_pressure();
        let host_pressure = crate::resident::host_memory_pressure();
        let avail_phys = crate::resident::last_avail_phys();
        let commit_spare = crate::resident::last_commit_spare();
        let total_phys = crate::host::total_physical_ram().unwrap_or(0);
        self.ceiling = if crate::low_vram::is_active() {
            let base =
                crate::low_vram::kept_mip_ceiling(card.budget_bytes, card.in_use, cap_from_env());
            low_vram_ceiling_for_split(base, vram_pressure, avail_phys, commit_spare)
        } else {
            ceiling_for_split(
                card.working_ceiling(),
                total_phys,
                cap_from_env(),
                crate::resident::is_active(),
                vram_pressure,
                host_pressure,
                avail_phys,
                commit_spare,
            )
        };
        self.shrink_to_ceiling(frame);
        let still_counted: u64 = self.going.iter().map(|g| g.bytes).sum();
        let wanted = card
            .in_use
            .saturating_add(card.heap_headroom())
            .saturating_sub(card.working_ceiling());
        let Some([heap_size, heap_used]) = (wanted != 0).then(crate::texheap::pool_bytes).flatten()
        else {
            return;
        };
        let mut free = heap_size.saturating_sub(heap_used) + still_counted;
        let min_floor = if crate::low_vram::is_active()
            && vram_pressure < crate::resident::Pressure::EmergencyEvict
            && self.ceiling >= crate::low_vram::SURVIVAL_KEPT_MIP_FLOOR_BYTES
        {
            crate::low_vram::SURVIVAL_KEPT_MIP_FLOOR_BYTES
        } else {
            0
        };
        while free < wanted && self.idle_bytes > min_floor {
            match self.evict_oldest(frame) {
                Some(bytes) => free += bytes,
                None => break,
            }
        }
    }

    fn shrink_to_ceiling(&mut self, frame: u64) {
        while self.ceiling == 0 || self.idle_bytes > self.ceiling {
            let Some(_) = self.evict_oldest(frame) else {
                return;
            };
        }
    }

    /// The oldest kept texture leaves; its size, or none when nothing is kept.
    fn evict_oldest(&mut self, now: u64) -> Option<u64> {
        let name = self.idle.pop_first()?.1;
        let entry = self.named.remove(&name)?;
        let bytes = entry.size;
        self.idle_bytes = self.idle_bytes.saturating_sub(bytes);
        self.going.push_back(Going {
            submitted: crate::host::started_through(),
            frame: now,
            bytes,
        });
        tally(Tally::DroppedKept, 1);
        tally(Tally::DroppedBytes, bytes);
        STOCK_EVICTIONS.fetch_add(1, Relaxed);
        STOCK_EVICTED_BYTES.fetch_add(bytes, Relaxed);
        cardmem::add(cardmem::KEPT_DROPPED, 1);
        cardmem::add(cardmem::KEPT_DROPPED_BYTES, bytes);
        bytes.into()
    }
}

/// Most bytes kept: the launch's explicit cap if given, else a 24th of the
/// card's target, no less than 128 MiB and no more than 512 MiB.
pub(super) fn ceiling(target: u64, cap: Option<u64>) -> u64 {
    match cap {
        Some(bytes) => bytes,
        None => (target / 24).clamp(128 << 20, 512 << 20),
    }
}

/// Low-VRAM (`< 10 GiB` VRAM) kept-mip ceiling: obeys `vram_pressure` strictly and only sheds
/// for host memory under genuine critical/OOM host starvation.
fn low_vram_ceiling_for_split(
    base: u64,
    vram_pressure: crate::resident::Pressure,
    avail_phys: Option<u64>,
    commit_spare: Option<u64>,
) -> u64 {
    let vram_cap = match vram_pressure {
        crate::resident::Pressure::EmergencyEvict => 0,
        crate::resident::Pressure::PriorityDowngrade => base.min(256 << 20),
        _ => base,
    };
    if vram_cap == 0 {
        return 0;
    }
    if avail_phys.is_some_and(|a| a < (768 << 20)) || commit_spare.is_some_and(|c| c < (256 << 20))
    {
        return 0;
    }
    if avail_phys.is_some_and(|a| a < (1536 << 20)) || commit_spare.is_some_and(|c| c < (512 << 20))
    {
        return vram_cap.min(128 << 20);
    }
    vram_cap
}

/// Effective kept-mip ceiling governed primarily by local GPU VRAM pressure (`kept_mips` live in
/// `D3D12_HEAP_TYPE_DEFAULT` VRAM, with only compact Rust metadata in RAM).
///
/// - In Resident Mode (`>= 20 GiB` VRAM), delegates to `resident::kept_mip_ceiling_for_split`
///   (retains `>= 2 GiB` floor whenever `vram_pressure == Normal` and host RAM >= `2 GiB`).
/// - In Standard Mode (`12–32 GiB` VRAM), obeys `vram_pressure` strictly and applies only a
///   gentle host damper while maintaining a `>= 256 MiB` floor when `vram_pressure == Normal`
///   and `free_ram >= 2 GiB` (`commit_spare >= 512 MiB`).
#[allow(clippy::too_many_arguments)]
fn ceiling_for_split(
    target: u64,
    total_phys: u64,
    cap: Option<u64>,
    resident_active: bool,
    vram_pressure: crate::resident::Pressure,
    host_pressure: crate::resident::Pressure,
    avail_phys: Option<u64>,
    commit_spare: Option<u64>,
) -> u64 {
    if resident_active {
        return crate::resident::kept_mip_ceiling_for_split(
            target,
            total_phys,
            vram_pressure,
            host_pressure,
            avail_phys,
            commit_spare,
            cap,
        );
    }
    let base = ceiling(target, cap);
    let vram_cap = match vram_pressure {
        crate::resident::Pressure::Normal => base,
        crate::resident::Pressure::SoftCapped => base / 2,
        crate::resident::Pressure::PriorityDowngrade => base.min(256 << 20),
        crate::resident::Pressure::EmergencyEvict => 0,
    };
    if vram_cap == 0 {
        return 0;
    }
    if avail_phys.is_some_and(|a| a < (768 << 20)) || commit_spare.is_some_and(|c| c < (256 << 20))
    {
        return 0;
    }
    if avail_phys.is_some_and(|a| a < (1536 << 20)) || commit_spare.is_some_and(|c| c < (512 << 20))
    {
        return vram_cap.min(128 << 20);
    }
    let ram_healthy = avail_phys.map_or(
        host_pressure != crate::resident::Pressure::EmergencyEvict,
        |a| a >= (2 << 30),
    );
    let commit_healthy = commit_spare.map_or(
        host_pressure != crate::resident::Pressure::EmergencyEvict,
        |c| c >= (512 << 20),
    );
    if vram_pressure == crate::resident::Pressure::Normal && ram_healthy && commit_healthy {
        let floor = base.min(256 << 20);
        match host_pressure {
            crate::resident::Pressure::Normal => vram_cap,
            crate::resident::Pressure::SoftCapped
            | crate::resident::Pressure::PriorityDowngrade
            | crate::resident::Pressure::EmergencyEvict => ((vram_cap * 3) / 4).max(floor),
        }
    } else {
        match host_pressure {
            crate::resident::Pressure::Normal => vram_cap,
            crate::resident::Pressure::SoftCapped => (vram_cap * 3) / 4,
            crate::resident::Pressure::PriorityDowngrade
            | crate::resident::Pressure::EmergencyEvict => vram_cap.min(256 << 20),
        }
    }
}

#[cfg(test)]
fn ceiling_for(
    target: u64,
    total_phys: u64,
    cap: Option<u64>,
    resident_active: bool,
    pressure: crate::resident::Pressure,
) -> u64 {
    ceiling_for_split(
        target,
        total_phys,
        cap,
        resident_active,
        pressure,
        crate::resident::Pressure::Normal,
        None,
        None,
    )
}

/// `PEGASUS_KEPT_MIPS_MB=<n>`, read once.
fn cap_from_env() -> Option<u64> {
    static READ_ONCE: OnceLock<Option<u64>> = OnceLock::new();
    *READ_ONCE.get_or_init(|| {
        let value = pegasus_core::env::var("PEGASUS_KEPT_MIPS_MB").ok();
        let cap = parse_cap(value.as_deref());
        if let Some(limit) = cap {
            tracing::info!(
                mb = limit >> 20,
                "kept mip levels: capped at this size (PEGASUS_KEPT_MIPS_MB)"
            );
        }
        cap
    })
}

/// Mebibytes as bytes, at most 2^40; anything not a number is no cap.
pub(super) fn parse_cap(text: Option<&str>) -> Option<u64> {
    let megabytes = text?.trim().parse::<u64>().ok()?;
    Some(megabytes.min(1 << 20) << 20)
}

/// Bytes of kept textures (for `crate::hostmem`'s line).
pub(crate) fn store_idle_bytes() -> u64 {
    STOCK_IDLE_BYTES.load(Relaxed)
}

/// The store looks at the card once per submission (`Host::mips_send`).
/// Skips acquiring `LAYER` completely when no idle kept textures or deferred
/// mip shrinks exist or the store was already evaluated this frame.
pub(crate) fn store_check() {
    if STOCK_IDLE_COUNT.load(Acquire) == 0 && GIVEN_UP_COUNT.load(Relaxed) == 0 {
        return;
    }
    let frame = crate::frame::frame_index();
    if STOCK_LAST_CHECK_FRAME.load(Acquire) == frame {
        return;
    }
    let shrink_jobs = with_layer(|layer| {
        layer.store.look();
        let ceiling = layer.store.unified_ceiling();
        super::changes::collect_overflow_shrink_jobs(layer, ceiling, 8)
    });
    super::given_up::dispatch_async_shrinks(shrink_jobs);
}

/// (kept textures, their bytes, all stored textures).
#[cfg(feature = "diagnostics")]
pub(super) fn census() -> (usize, u64, usize) {
    with_layer(|layer| {
        (
            layer.store.idle.len(),
            layer.store.idle_bytes,
            layer.store.named.len(),
        )
    })
}

/// `PEGASUS_KEPT_CHECK=1` in a diagnostics build, read once: a change the
/// store answered is read and detiled anyway, and each piece's hash is
/// compared with what filled the stored texture (hashes made at the fill
/// and carried through the card copies of kept levels). The stored texture
/// is shown regardless.
pub(crate) fn kept_check() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            pegasus_core::env::var_os("PEGASUS_KEPT_CHECK").is_some_and(|v| v == "1")
        })
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// A read made only for the check: the stored texture, what filled it, and
/// what the read would have brought.
pub(super) struct Check {
    pub(super) name: Name,
    pub(super) key: [u32; 14],
    pub(super) kind: RangeKind,
    pub(super) was_shifted: bool,
    pub(super) first: u32,
    pub(super) levels: (u32, u32),
    pub(super) form: Arc<LevelShape>,
    pub(super) texture: Arc<RegistryTexture>,
    pub(super) expected: Option<Arc<Hashes>>,
}

/// Differences logged in detail; the rest are only counted.
const LOGGED_DIFFERENCES: u64 = 8;
static MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// Compares the hashes a check read produced with those of the stored
/// texture's fill.
pub(super) fn compare(probe: &Check, handle: u64, got: &[(Piece, u64)]) {
    for &((level, slice), hash) in got {
        let known = probe.expected.as_ref().and_then(|e| e.get(&(level, slice)));
        let Some(&(want, filled_kind, filled_shifted)) = known else {
            tally(Tally::Uncompared, 1);
            continue;
        };
        tally(Tally::PiecesCompared, 1);
        if want == hash {
            continue;
        }
        tally(Tally::Different, 1);
        let describe = || {
            format!(
                "{:?}: level {level}, slice {slice} as read by handle {handle:#x} ({:?}, shifted {}) is not what \
                 filled the stored texture (a {filled_kind:?} read, shifted {filled_shifted})",
                probe.name, probe.kind, probe.was_shifted
            )
        };
        if MISMATCHES.fetch_add(1, Relaxed) < LOGGED_DIFFERENCES {
            tracing::debug!("kept mip textures: check mismatch: {}", describe());
        }
        doubt(Doubt::KeptDifferent, describe);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::Pressure;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn kept_mip_ceiling_for_responds_to_unified_pressure_in_both_resident_and_standard_modes() {
        let soft32 = crate::resident::soft_ceiling(32 * GIB);
        // Resident ON on 32 GiB RAM: 6 GiB normal -> 3 GiB SoftCapped -> 512 MiB Downgrade -> 0 Emergency.
        assert_eq!(
            ceiling_for(soft32, 32 * GIB, None, true, Pressure::Normal),
            6 * GIB
        );
        assert_eq!(
            ceiling_for(soft32, 32 * GIB, None, true, Pressure::SoftCapped),
            3 * GIB
        );
        assert_eq!(
            ceiling_for(soft32, 32 * GIB, None, true, Pressure::PriorityDowngrade),
            512 * MIB
        );
        assert_eq!(
            ceiling_for(soft32, 32 * GIB, None, true, Pressure::EmergencyEvict),
            0
        );

        // Resident OFF (e.g. 16 GiB GPU): 512 MiB normal -> 256 MiB SoftCapped -> 256 MiB Downgrade -> 0 Emergency.
        assert_eq!(
            ceiling_for(14 * GIB, 16 * GIB, None, false, Pressure::Normal),
            512 * MIB
        );
        assert_eq!(
            ceiling_for(14 * GIB, 16 * GIB, None, false, Pressure::SoftCapped),
            256 * MIB
        );
        assert_eq!(
            ceiling_for(14 * GIB, 16 * GIB, None, false, Pressure::PriorityDowngrade),
            256 * MIB
        );
        assert_eq!(
            ceiling_for(14 * GIB, 16 * GIB, None, false, Pressure::EmergencyEvict),
            0
        );
    }

    #[test]
    fn kept_mip_ceiling_split_matrix_across_vram_and_ram_tiers() {
        let soft32 = crate::resident::soft_ceiling(32 * GIB);
        let soft24 = crate::resident::soft_ceiling(24 * GIB);

        // 1. 32 GB RTX 5090 + 32 GB RAM, VRAM Normal, host commit dip (1,938 MiB spare, 5.5 GiB RAM):
        //    must NEVER slam kept_mip_cap to 0!
        let cap_5090 = ceiling_for_split(
            soft32,
            32 * GIB,
            None,
            true,
            Pressure::Normal,
            Pressure::SoftCapped,
            Some(5632 * MIB),
            Some(1938 * MIB),
        );
        assert!(cap_5090 >= 4 * GIB, "got {} MiB", cap_5090 >> 20);

        // 2. 24 GB VRAM + 16 GB RAM, Resident ON, VRAM Normal:
        //    - Above commit_downgrade_floor (1.2 GiB commit, 2.2 GiB RAM): holds >= 2 GiB floor.
        //    - Below commit_downgrade_floor (700 MiB commit < 1.0 GiB on 16 GB): trims smoothly
        //      to 512 MiB (non-zero, protecting Windows commit well before 512 MiB emergency).
        let cap_24_16_healthy_commit = ceiling_for_split(
            soft24,
            16 * GIB,
            None,
            true,
            Pressure::Normal,
            Pressure::PriorityDowngrade,
            Some(2252 * MIB),
            Some(1200 * MIB),
        );
        assert!(
            cap_24_16_healthy_commit >= 2 * GIB,
            "got {} MiB",
            cap_24_16_healthy_commit >> 20
        );
        let cap_24_16_low_commit = ceiling_for_split(
            soft24,
            16 * GIB,
            None,
            true,
            Pressure::Normal,
            Pressure::PriorityDowngrade,
            Some(2252 * MIB),
            Some(700 * MIB),
        );
        assert_eq!(cap_24_16_low_commit, 512 * MIB);

        // 3. 12 GB VRAM + 16 GB RAM (Standard Mode), VRAM Normal, host tight (2.5 GiB RAM, 800 MiB commit):
        //    holds healthy >= 256 MiB floor instead of slamming to 0.
        let cap_12_16 = ceiling_for_split(
            10 * GIB,
            16 * GIB,
            None,
            false,
            Pressure::Normal,
            Pressure::PriorityDowngrade,
            Some(2560 * MIB),
            Some(800 * MIB),
        );
        assert!(cap_12_16 >= 256 * MIB, "got {} MiB", cap_12_16 >> 20);

        // 4. 32 GB VRAM + 64 GB RAM, Resident ON, everything Normal -> full 12 GiB.
        assert_eq!(
            ceiling_for_split(
                soft32,
                64 * GIB,
                None,
                true,
                Pressure::Normal,
                Pressure::Normal,
                Some(40 * GIB),
                Some(40 * GIB),
            ),
            12 * GIB
        );

        // 5. 8 GB low_vram GPU: VRAM EmergencyEvict MUST immediately drop kept mips to 0 even
        //    with plentiful host RAM, and VRAM PriorityDowngrade clamps to <= 256 MiB.
        let base_8g = 384 * MIB;
        assert_eq!(
            low_vram_ceiling_for_split(base_8g, Pressure::Normal, Some(16 * GIB), Some(16 * GIB)),
            base_8g
        );
        assert_eq!(
            low_vram_ceiling_for_split(
                base_8g,
                Pressure::PriorityDowngrade,
                Some(16 * GIB),
                Some(16 * GIB)
            ),
            256 * MIB
        );
        assert_eq!(
            low_vram_ceiling_for_split(
                base_8g,
                Pressure::EmergencyEvict,
                Some(16 * GIB),
                Some(16 * GIB)
            ),
            0
        );
        // Critical host OOM (< 256 MiB commit spare) still sheds low_vram kept mips to 0.
        assert_eq!(
            low_vram_ceiling_for_split(base_8g, Pressure::Normal, Some(4 * GIB), Some(200 * MIB)),
            0
        );
    }
}
