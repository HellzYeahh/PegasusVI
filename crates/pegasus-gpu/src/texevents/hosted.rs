//! The host textures behind registry entries.
//!
//! An event only describes its host texture: the texture itself is created
//! by whoever first needs it ([`RegistryTexture::texture`]). Usually that is the
//! texture thread, handed the upload at once and creating the texture just
//! before it reads the bytes; otherwise the drain that sends the upload, or
//! a bind or copy that makes a slot show it. The title's call never waits
//! on a creation: making textures inside the call once took 3.5 ms of a
//! 20 ms stretch of the title's serial thread (a kernel trace).

use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATES, ID3D12Resource,
};

use super::{LevelShape, SHADER_READ};

/// What brought a host texture into being: a placed view event of one of
/// the first three kinds (`super::NEW`, `LEVELS`, `OTHER`), or a mip handle.
/// Indexes the made and retired counts.
pub(super) const FOR_MIP_HANDLE: usize = 3;

/// Who needed a registry texture first and so created it.
#[derive(Clone, Copy)]
pub(crate) enum FirstNeed {
    /// The texture thread, right before it reads the levels.
    ReaderThread,
    /// A drain: its upload, or a read the texture thread had not reached.
    DrainUpload,
    /// A bind or copy making a slot that shows it.
    SlotMaking,
}

impl FirstNeed {
    /// Which first-need count this asker bumps (declaration order).
    fn tally_index(self) -> usize {
        match self {
            FirstNeed::ReaderThread => 0,
            FirstNeed::DrainUpload => 1,
            FirstNeed::SlotMaking => 2,
        }
    }
}

/// One registry host texture.
pub(crate) struct RegistryTexture {
    /// The host description it is (or will be) created with.
    host_desc: D3D12_RESOURCE_DESC,
    /// The title description it is made from (its shape's).
    title_desc: [u32; 14],
    /// Created texture and its bytes on the card; `None` inside: the host
    /// had no memory for it.
    created: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// Index of what brought it into being (an event kind, or
    /// [`FOR_MIP_HANDLE`]).
    origin: usize,
    /// It has had a drain and sits in its resting state.
    drained_flag: AtomicBool,
    /// The submission its first drain's copy went ahead of (0: none yet).
    /// Lists of earlier submissions may run before the copy (`super::hold`).
    pub(super) sent_in: AtomicU64,
    /// Queued copies into it not drained yet.
    pub(super) queued: AtomicU32,
    /// The last registry entry holding it has gone (released, or replaced
    /// at its address): a slot held for it is decided again (`super::due`).
    /// A mip handle's texture may sit in several entries at once and come
    /// back (`crate::mips` kept textures); see [`RegistryTexture::enter`].
    pub(super) unheld: AtomicBool,
    /// Registry entries holding it.
    holders: AtomicU32,
    /// Initial state the resource is created in (`COPY_DEST` for stock uploads,
    /// `COMMON` for DirectStorage GPU DMA).
    initial_state: D3D12_RESOURCE_STATES,
    /// The state every drain leaves it in, where every slot showing it
    /// reads it: shader read, plus copy source for a loaded handle's.
    resting: D3D12_RESOURCE_STATES,
    /// Bitmask of populated title mip levels (`bit m == 1` means level `m` has
    /// valid texel data queued/copied). Views clamp `MostDetailedMip` to the
    /// first populated level so streamed textures never sample uninitialized
    /// black top mips while lower mips are already resident.
    filled_levels: AtomicU32,
    /// Diagnostics (`crate::texlevels`): the first title level from which
    /// every level's bytes were there at the last read that went into a
    /// copy (`NEVER_READ`, `NONE_THERE`).
    #[cfg(feature = "diagnostics")]
    pub(super) present: AtomicU32,
}
// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for RegistryTexture {}
// SAFETY: as above; every other field is atomic or immutable.
unsafe impl Sync for RegistryTexture {}

/// Size classes of what a texture takes of its heap: up to each bound, then
/// more. A texture at the default alignment takes 64 KiB at least
/// (see `crate::texheap`).
const SIZE_BOUNDS: [u64; 7] = [
    16 << 10,
    32 << 10,
    64 << 10,
    128 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
];

/// The class of [`SIZE_BOUNDS`] `bytes` falls in.
pub(super) fn size_class(bytes: u64) -> usize {
    SIZE_BOUNDS.partition_point(|&bound| bound < bytes)
}

/// Registry host textures alive and their bytes; the same per size class;
/// created and retired since the start by origin; created by [`FirstNeed`];
/// refused for memory; created with a description other than the one their
/// copy plan was worked out from (expected never).
struct Census {
    alive: [AtomicU64; 2],
    by_size: [[AtomicU64; 2]; SIZE_BOUNDS.len() + 1],
    created: [AtomicU64; 4],
    retired: [AtomicU64; 4],
    first_need: [AtomicU64; 3],
    refused: AtomicU64,
    mismatched: AtomicU64,
}

static CENSUS: Census = Census {
    alive: [const { AtomicU64::new(0) }; 2],
    by_size: [const { [const { AtomicU64::new(0) }; 2] }; SIZE_BOUNDS.len() + 1],
    created: [const { AtomicU64::new(0) }; 4],
    retired: [const { AtomicU64::new(0) }; 4],
    first_need: [const { AtomicU64::new(0) }; 3],
    refused: AtomicU64::new(0),
    mismatched: AtomicU64::new(0),
};

impl Census {
    /// A texture of `bytes` was created (`arriving`) or retired.
    fn alive_change(&self, bytes: u64, arriving: bool) {
        let class = &self.by_size[size_class(bytes)];
        for (counter, n) in [
            (&self.alive[0], 1),
            (&self.alive[1], bytes),
            (&class[0], 1),
            (&class[1], bytes),
        ] {
            if arriving {
                counter.fetch_add(n, Relaxed);
            } else {
                counter.fetch_sub(n, Relaxed);
            }
        }
    }
}

impl RegistryTexture {
    /// A texture for `shape`'s levels, described only. `None` without a
    /// host device or for a description that is no texture's.
    pub(super) fn describe(shape: &LevelShape, origin: usize) -> Option<RegistryTexture> {
        crate::host::host().and_then(|_| Self::described(shape, origin))
    }

    fn described(shape: &LevelShape, origin: usize) -> Option<RegistryTexture> {
        let host_desc = crate::resource::placed_host_desc(shape.host_title())?;
        Some(Self {
            host_desc,
            title_desc: *shape.host_title(),
            created: OnceLock::new(),
            origin,
            drained_flag: AtomicBool::new(false),
            sent_in: AtomicU64::new(0),
            queued: AtomicU32::new(0),
            unheld: AtomicBool::new(false),
            holders: AtomicU32::new(0),
            initial_state: D3D12_RESOURCE_STATE_COPY_DEST,
            resting: SHADER_READ,
            filled_levels: AtomicU32::new(0),
            #[cfg(feature = "diagnostics")]
            present: AtomicU32::new(crate::texlevels::NEVER_READ),
        })
    }

    /// Tests: a mip handle's texture described for `shape` with no host
    /// device (never created).
    #[cfg(test)]
    pub(crate) fn unhosted(shape: &LevelShape) -> Arc<RegistryTexture> {
        Arc::new(Self::described(shape, FOR_MIP_HANDLE).expect("a texture description"))
    }

    /// For a mip handle's `shape` (`crate::mips`): described, not created.
    pub(crate) fn for_handle(levels_of: &LevelShape) -> Option<Arc<RegistryTexture>> {
        Self::describe(levels_of, FOR_MIP_HANDLE).map(Arc::new)
    }

    /// For a Hyperion DirectStorage GPU-DMA mip handle texture: starts in
    /// `D3D12_RESOURCE_STATE_COMMON` so DirectStorage writes directly to the texture
    /// and `Host::mips_send` transitions `COMMON -> resting_state()` (or `COPY_DEST`
    /// if kept subresources are copied) with zero D3D12 Debug Layer state errors.
    pub(crate) fn for_hyperion_direct(levels_of: &LevelShape) -> Option<Arc<RegistryTexture>> {
        let mut tex = Self::describe(levels_of, FOR_MIP_HANDLE)?;
        tex.initial_state = D3D12_RESOURCE_STATE_COMMON;
        Some(Arc::new(tex))
    }

    /// Initial D3D12 resource state before the texture's first drain.
    pub(crate) fn initial_state(&self) -> D3D12_RESOURCE_STATES {
        self.initial_state
    }

    /// For a loaded handle's texture (`crate::mips`): as
    /// [`RegistryTexture::for_handle`], resting in shader read and copy source at
    /// once, so a view and a copy out of it both read it unmoved
    /// (`crate::mips::level_image`).
    pub(crate) fn for_loaded(levels_of: &LevelShape) -> Option<Arc<RegistryTexture>> {
        let mut loaded = Self::describe(levels_of, FOR_MIP_HANDLE)?;
        loaded.resting = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        Some(Arc::new(loaded))
    }

    /// The state each drain leaves it in.
    pub(crate) fn resting_state(&self) -> D3D12_RESOURCE_STATES {
        self.resting
    }

    /// The host description.
    pub(crate) fn host_description(&self) -> &D3D12_RESOURCE_DESC {
        &self.host_desc
    }

    /// Records a bitmask of title mip levels whose data has been populated.
    #[inline]
    pub(crate) fn record_filled_levels(&self, mask: u32) {
        if mask != 0 {
            self.filled_levels.fetch_or(mask, Release);
        }
    }

    /// Records a contiguous range of populated title mip levels `[first .. first + count)`.
    #[inline]
    pub(crate) fn record_filled_range(&self, first: u32, count: u32) {
        let start = first.min(32);
        let end = first.saturating_add(count).min(32);
        if start >= end {
            return;
        }
        let width = end - start;
        let mask = if width >= 32 {
            u32::MAX
        } else {
            ((1u32 << width) - 1) << start
        };
        self.record_filled_levels(mask);
    }

    /// Bitmask of populated title mip levels recorded on this texture so far (`0` = untracked).
    #[inline]
    pub(crate) fn filled_levels(&self) -> u32 {
        self.filled_levels.load(Acquire)
    }

    /// First title mip level known to be populated, clamped to at least `fallback`.
    /// Returns `fallback` unchanged if no per-level fill bitmask has been recorded yet.
    #[inline]
    pub(crate) fn first_populated_level(&self, fallback: u32) -> u32 {
        let mask = self.filled_levels.load(Acquire);
        if mask == 0 {
            fallback
        } else {
            mask.trailing_zeros().max(fallback)
        }
    }

    /// A drain moved it to its resting state ahead of a submission readers
    /// may not rely on yet ([`RegistryTexture::set_sent`] is told that one): a mip
    /// handle's texture between its first upload and its full level set.
    pub(crate) fn mark_drained(&self) {
        self.drained_flag.store(true, Relaxed);
    }

    /// Diagnostics: reading `shape`'s levels at `address` for a copy into
    /// it found `missing` bytes absent: notes the first level from which
    /// all were there.
    #[cfg(feature = "diagnostics")]
    pub(super) fn read_for_copy(&self, address: u64, shape: &LevelShape, missing: u64) {
        let complete = if missing == 0 {
            shape.first_read()
        } else {
            super::doubts::complete_from(address, shape)
        };
        self.present.store(complete, Relaxed);
    }

    /// The texture, created now if nobody did before (`by`: who asks; a
    /// second asker waits for the first). `None`: the host had no memory
    /// for it, and never will for this one.
    pub(crate) fn texture(&self, asker: FirstNeed) -> Option<&ID3D12Resource> {
        let created = self.created.get_or_init(|| self.create(asker));
        created.as_ref().map(|(texture, _)| texture)
    }

    fn create(&self, asker: FirstNeed) -> Option<(ID3D12Resource, u64)> {
        let _zone = pegasus_tracy::zone!("texture events: creating a placement's host texture");
        let host = crate::host::host()?;
        let Some(resource) = (if self.initial_state == D3D12_RESOURCE_STATE_COMMON {
            crate::resource::placed_host_texture_common(&self.title_desc)
        } else {
            crate::resource::placed_host_texture(&self.title_desc)
        }) else {
            CENSUS.refused.fetch_add(1, Relaxed);
            return None;
        };
        // SAFETY: plain queries of a live texture and device.
        let (actual, bytes) = unsafe {
            let actual = resource.GetDesc();
            let bytes = host
                .device
                .GetResourceAllocationInfo(0, &[actual])
                .SizeInBytes;
            (actual, bytes)
        };
        // The copy plan was worked out from `desc`: the fields it depends
        // on must agree.
        let planned = &self.host_desc;
        let agrees = actual.Dimension == planned.Dimension
            && actual.Width == planned.Width
            && actual.Height == planned.Height
            && actual.DepthOrArraySize == planned.DepthOrArraySize
            && actual.MipLevels == planned.MipLevels
            && actual.Format == planned.Format
            && actual.SampleDesc.Count == planned.SampleDesc.Count;
        if !agrees && CENSUS.mismatched.fetch_add(1, Relaxed) == 0 {
            tracing::error!(
                created = ?actual,
                planned = ?planned,
                "texture events: a host texture came out unlike the description its copy plan was made from \
                 (logged once, counted)"
            );
        }
        CENSUS.alive_change(bytes, true);
        CENSUS.created[self.origin].fetch_add(1, Relaxed);
        CENSUS.first_need[asker.tally_index()].fetch_add(1, Relaxed);
        Some((resource, bytes))
    }

    /// The texture, if it was created.
    pub(crate) fn created_texture(&self) -> Option<&ID3D12Resource> {
        self.created.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// Its bytes on the card, if it was created.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.created.get()?.as_ref().map(|&(_, bytes)| bytes)
    }

    /// The host had no memory for it (and never will).
    pub(crate) fn refused_memory(&self) -> bool {
        matches!(self.created.get(), Some(None))
    }

    /// One more registry entry holds it.
    pub(super) fn enter(&self) {
        self.holders.fetch_add(1, Relaxed);
        self.unheld.store(false, Relaxed);
    }

    /// A registry entry holding it went: with the last it has left.
    pub(super) fn leave(&self) {
        let was_last = self.holders.fetch_sub(1, Relaxed) <= 1;
        if was_last {
            self.holders.store(0, Relaxed);
            self.unheld.store(true, Relaxed);
        }
    }

    /// One more copy into it is queued, not drained yet.
    pub(super) fn one_more_queued(&self) {
        self.queued.fetch_add(1, Relaxed);
    }

    /// A drain took one of its queued copies.
    pub(super) fn one_less_queued(&self) {
        self.queued.fetch_sub(1, Relaxed);
    }

    /// Whether it has had a drain.
    pub(crate) fn has_drained(&self) -> bool {
        self.drained_flag.load(Relaxed)
    }

    /// Records its drain: its copy was queued ahead of submission `number`'s
    /// lists (the first number told is kept).
    pub(crate) fn set_sent(&self, submission: u64) {
        let _ = self
            .sent_in
            .compare_exchange(0, submission, Relaxed, Relaxed);
        self.drained_flag.store(true, Relaxed);
    }

    /// Whether every list that runs after a slot write now is ordered after
    /// its first copy: the copy is queued, and every submission sent before
    /// it has finished (the one host queue runs them in order).
    pub(super) fn copied_before_any_reader(&self) -> bool {
        match self.sent_in.load(Relaxed) {
            0 => false,
            number => crate::host::finished_through() + 1 >= number,
        }
    }
}

impl Drop for RegistryTexture {
    fn drop(&mut self) {
        // One that left before anyone needed it was never created.
        let Some(Some((card_texture, bytes))) = self.created.take() else {
            return;
        };
        CENSUS.alive_change(bytes, false);
        CENSUS.retired[self.origin].fetch_add(1, Relaxed);
        // Submissions still running may read it: retired behind them.
        crate::host::retire(card_texture);
    }
}

/// Report data: the host textures alive, created and retired, as a clause.
#[cfg(feature = "diagnostics")]
pub(super) fn hosted_summary() -> String {
    let joined = |counts: &[AtomicU64]| {
        counts
            .iter()
            .map(|n| n.load(Relaxed).to_string())
            .collect::<Vec<_>>()
            .join("/")
    };
    let mut by_size = String::new();
    for (i, [n, bytes]) in CENSUS.by_size.iter().enumerate() {
        let sep = if i == 0 { "" } else { ", " };
        let mb = bytes.load(Relaxed) as f64 / 1e6;
        by_size += &format!("{sep}{} ({mb:.0} MB)", n.load(Relaxed));
    }
    format!(
        "{} host textures alive ({:.1} MB; by heap footprint up to 16/32/64/128/256 KiB/1/4 MiB/more: {by_size}); \
         since the start made for a new address/other levels/another texture/a mip handle {}, retired {}; made first \
         by the texture thread/a drain/a slot {}, refused for memory {}, made unlike their footprints {} (expected 0)",
        CENSUS.alive[0].load(Relaxed),
        CENSUS.alive[1].load(Relaxed) as f64 / 1e6,
        joined(&CENSUS.created),
        joined(&CENSUS.retired),
        joined(&CENSUS.first_need),
        CENSUS.refused.load(Relaxed),
        CENSUS.mismatched.load(Relaxed),
    )
}
