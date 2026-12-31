//! The host's plain buffers, by where their memory is and who touches it:
//!
//! - shared: PC memory the CPU maps write-back (fast to read back too) and
//!   shaders read and write; for host copies of title memory that shaders
//!   write, which an upload heap's memory cannot take;
//! - card-mapped: the card's memory, mapped write-combined over the bus for
//!   the CPU to write (never to read), where the host has GPU upload heaps;
//! - unordered access: the card's own memory, for shaders to write and for
//!   indirect execution to read; committed, or placed in a heap of its own
//!   so that more buffers can show the same bytes from other offsets.
//!
//! All start in the common state, which buffers leave implicitly, and every
//! one is counted in its `crate::hostmem` pool and given a residency
//! priority. Committed memory comes zeroed.

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{Error, Interface};

use super::device::ask_feature;
use super::{Host, MADE, note_buffer};
use crate::heaps::HeapKind;
use crate::hostmem::{self, HostPool};
use crate::residency::Rank;

/// A buffer and where the CPU sees its first byte.
type Mapped = (ID3D12Resource, *mut u8);

/// [`MADE`]'s pair (count, bytes) for shared buffers.
const MADE_SHARED: usize = 2;
/// [`MADE`]'s pair for buffers in the card's own memory.
const MADE_CARD: usize = 4;

/// Counts a buffer of `bytes` bytes in [`MADE`] from index `pair` on.
fn tally(pair: usize, bytes: u64) {
    MADE[pair].fetch_add(1, Ordering::Relaxed);
    MADE[pair + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// A linear buffer of `bytes` bytes (at least one) with `flags`.
fn linear(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Width: bytes.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    }
}

/// [`linear`]'s buffer in the description the enhanced-barrier creation
/// calls take (no sampler feedback).
fn linear_enhanced(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC1 {
    let plain = linear(bytes, flags);
    // Alignment and format stay at their defaults, as in the plain one.
    D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SampleDesc: plain.SampleDesc,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        ..Default::default()
    }
}

/// Maps the whole of `buffer` for the CPU.
fn map_whole(buffer: &ID3D12Resource) -> windows::core::Result<*mut u8> {
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: a live buffer in memory the CPU may map; no range is read.
    unsafe { buffer.Map(0, None, Some(&mut mapped)) }?;
    Ok(mapped.cast())
}

impl Host {
    /// A committed buffer of `layout` in a heap of `kind`, in the common state,
    /// with explicit `heap_flags`.
    fn commit_with_flags(
        &self,
        kind: &D3D12_HEAP_PROPERTIES,
        heap_flags: D3D12_HEAP_FLAGS,
        layout: &D3D12_RESOURCE_DESC,
    ) -> windows::core::Result<ID3D12Resource> {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation from filled descriptions.
        unsafe {
            self.device.CreateCommittedResource(
                kind,
                heap_flags,
                layout,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        }?;
        made.ok_or_else(Error::empty)
    }

    /// A committed buffer of `layout` in a heap of `kind`, in the common state.
    fn commit(
        &self,
        kind: &D3D12_HEAP_PROPERTIES,
        layout: &D3D12_RESOURCE_DESC,
    ) -> windows::core::Result<ID3D12Resource> {
        self.commit_with_flags(kind, D3D12_HEAP_FLAG_NONE, layout)
    }

    /// A committed buffer as [`Self::commit`] makes, mapped whole.
    fn commit_mapped(
        &self,
        kind: &D3D12_HEAP_PROPERTIES,
        layout: &D3D12_RESOURCE_DESC,
    ) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        self.commit_mapped_with_flags(kind, D3D12_HEAP_FLAG_NONE, layout)
    }

    /// A committed buffer with explicit `heap_flags`, mapped whole.
    fn commit_mapped_with_flags(
        &self,
        kind: &D3D12_HEAP_PROPERTIES,
        heap_flags: D3D12_HEAP_FLAGS,
        layout: &D3D12_RESOURCE_DESC,
    ) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        let buffer = self.commit_with_flags(kind, heap_flags, layout)?;
        let at = map_whole(&buffer)?;
        Ok((buffer, at))
    }

    /// Books a new committed buffer: its pool, its residency, its note.
    fn book(
        &self,
        ledger: HostPool,
        kind: &D3D12_HEAP_PROPERTIES,
        buffer: &ID3D12Resource,
        (priority, what, bytes): (Rank, &'static str, u64),
    ) {
        hostmem::committed(ledger, kind, buffer);
        crate::residency::set_resource(&self.device, buffer, priority);
        note_buffer(what, buffer, bytes);
    }

    /// A shared buffer of `bytes` bytes, counted in `ledger`; zeroed.
    #[track_caller]
    pub(crate) fn shared_buffer(&self, ledger: HostPool, bytes: u64) -> Option<Mapped> {
        crate::made::at("shared buffer", bytes);
        tally(MADE_SHARED, bytes);
        let write_back = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            ..Default::default()
        };
        let layout = linear(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        match self.commit_mapped(&write_back, &layout) {
            Ok((buffer, at)) => {
                self.book(ledger, &write_back, &buffer, (Rank::Low, "shared", bytes));
                Some((buffer, at))
            }
            Err(error) => {
                tracing::warn!(%error, bytes, "host buffers: could not make a shared buffer");
                None
            }
        }
    }

    /// A card-mapped buffer of `bytes` bytes that shaders only read, counted
    /// in `ledger`; `None` where the host has no GPU upload heaps.
    pub(crate) fn card_mapped_buffer(&self, ledger: HostPool, bytes: u64) -> Option<Mapped> {
        self.mapped_card_buffer(ledger, bytes, false)
    }

    /// Returns whether the live adapter supports ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD`
    /// heaps (probed once via `OPTIONS16`, respecting `AnvilSim` non-ReBAR clamping).
    pub(crate) fn rebar_supported(&self) -> bool {
        static UPLOAD_HEAPS: OnceLock<bool> = OnceLock::new();
        *UPLOAD_HEAPS.get_or_init(|| {
            if pegasus_core::sim::no_rebar() {
                tracing::info!(
                    target: "anvilsim",
                    "AnvilSim: forcing host mapped_card_buffer GPUUploadHeapSupported=false (ReBAR disabled)"
                );
                return false;
            }
            let mut sixteen = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            ask_feature(&self.device, D3D12_FEATURE_D3D12_OPTIONS16, &mut sixteen)
                && sixteen.GPUUploadHeapSupported.as_bool()
        })
    }

    /// [`Host::card_mapped_buffer`]; with `writable`, shaders may write it too.
    /// Whether the host has GPU upload heaps (`GPUUploadHeapSupported`,
    /// which takes a large BAR) is asked once.
    pub(crate) fn mapped_card_buffer(
        &self,
        ledger: HostPool,
        bytes: u64,
        writable: bool,
    ) -> Option<Mapped> {
        if !self.rebar_supported() {
            return None;
        }
        let _stall = crate::stall_prof::scope(crate::stall_prof::StallBucket::ResidentBarUpload);
        // Strictly write-only BAR uploads (`!writable`) sub-allocate from pooled `HeapKind::BarUpload`
        // (`64 MiB` `GPU_UPLOAD` heaps with `CREATE_NOT_ZEROED` + Agility 1.621 tight alignment) so
        // per-frame `HostList::upload` and `texevents` slabs never trigger kernel `CreateCommittedResource`
        // WDDM VidMm paging stalls.
        if !writable
            && let Some(buffer) = crate::heaps::placed_buffer(
                &self.device,
                crate::heaps::HeapKind::BarUpload,
                ledger,
                bytes,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_NONE,
            )
        {
            match map_whole(&buffer) {
                Ok(at) => {
                    note_buffer("placed BAR upload", &buffer, bytes);
                    return Some((buffer, at));
                }
                Err(_) => drop(buffer),
            }
        }
        let card_upload = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let access = match writable {
            true => D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            false => D3D12_RESOURCE_FLAG_NONE,
        };
        // Write-only staging/upload BAR buffers are fully overwritten before GPU read, so skip
        // WDDM kernel zero-fill; writable shadow/window BAR buffers stay zeroed.
        let heap_flags = if writable {
            D3D12_HEAP_FLAG_NONE
        } else {
            crate::agility12::heap_flags_not_zeroed(D3D12_HEAP_FLAG_NONE, false)
        };
        match self.commit_mapped_with_flags(&card_upload, heap_flags, &linear(bytes, access)) {
            Ok((buffer, at)) => {
                let note = (Rank::Elevated, "mapped in the card's memory", bytes);
                self.book(ledger, &card_upload, &buffer, note);
                Some((buffer, at))
            }
            Err(error) => {
                tracing::warn!(%error, bytes, "host buffers: could not make a card-mapped buffer");
                None
            }
        }
    }

    /// An unordered-access buffer of `bytes` bytes in the card's own memory,
    /// committed, counted in `ledger`.
    #[track_caller]
    pub(crate) fn uav_buffer(&self, ledger: HostPool, bytes: u64) -> Option<ID3D12Resource> {
        crate::made::at("card buffer", bytes);
        tally(MADE_CARD, bytes);
        let card_own = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let layout = linear(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        match self.commit(&card_own, &layout) {
            Ok(buffer) => {
                self.book(
                    ledger,
                    &card_own,
                    &buffer,
                    (Rank::Elevated, "unordered access", bytes),
                );
                Some(buffer)
            }
            Err(error) => {
                tracing::warn!(%error, bytes, "host buffers: could not make an unordered-access buffer");
                None
            }
        }
    }

    /// An unordered-access buffer of `bytes` bytes (a multiple of 64 KiB)
    /// over the whole of a new heap of its own in the card's memory, and the
    /// heap. Another buffer placed in the heap ([`Host::uav_buffer_from`])
    /// shows the same bytes from another start. The heap is new, so zeroed,
    /// and is counted in `ledger`.
    pub(crate) fn uav_buffer_in_heap(
        &self,
        ledger: HostPool,
        bytes: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap)> {
        crate::made::at("card buffer", bytes);
        tally(MADE_CARD, bytes);
        let wanted = D3D12_HEAP_DESC {
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            SizeInBytes: bytes.max(1),
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            Alignment: 0,
        };
        let mut made: Option<ID3D12Heap> = None;
        // SAFETY: plain creation from a filled description.
        let created = unsafe { self.device.CreateHeap(&wanted, &mut made) };
        let Some(own_heap) = made.filter(|_| created.is_ok()) else {
            tracing::warn!(
                bytes,
                "host buffers: could not make a heap in the card's memory for an unordered-access buffer"
            );
            return None;
        };
        hostmem::heap(ledger, &own_heap);
        crate::residency::set_heap(&self.device, &own_heap, Rank::Elevated);
        let whole = self.uav_buffer_from(&own_heap, 0, bytes)?;
        note_buffer("unordered access, over a heap of its own", &whole, bytes);
        Some((whole, own_heap))
    }

    /// An unordered-access buffer of `bytes` bytes placed at byte `start` (a
    /// multiple of 64 KiB) of `heap`, one of [`Host::uav_buffer_in_heap`]'s:
    /// no memory of its own, the heap's bytes from `start` on.
    pub(crate) fn uav_buffer_from(
        &self,
        heap: &ID3D12Heap,
        start: u64,
        bytes: u64,
    ) -> Option<ID3D12Resource> {
        let layout = linear(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut placed: Option<ID3D12Resource> = None;
        // SAFETY: plain creation inside a live heap.
        let created = unsafe {
            self.device.CreatePlacedResource(
                heap,
                start,
                &layout,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut placed,
            )
        };
        if let Err(error) = created {
            tracing::warn!(%error, start, bytes, "host buffers: could not place an unordered-access buffer in its heap");
            return None;
        }
        placed
    }

    /// A shared buffer for a taker that writes every byte before it reads
    /// any: a piece of one of our heaps (`crate::heaps`), so not zeroed, in
    /// the common state and counted in `ledger`. Where no piece can be
    /// placed and mapped, [`Host::shared_buffer`]'s committed one.
    #[track_caller]
    pub(crate) fn shared_scratch(&self, ledger: HostPool, bytes: u64) -> Option<Mapped> {
        let (starts, access) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let device = &self.device;
        let piece =
            crate::heaps::placed_buffer(device, HeapKind::Shared, ledger, bytes, starts, access);
        // A piece that will not map is let go before the fallback is made.
        let mapped = piece.and_then(|buffer| Some((map_whole(&buffer).ok()?, buffer)));
        match mapped {
            Some((at, buffer)) => Some((buffer, at)),
            None => self.shared_buffer(ledger, bytes),
        }
    }

    /// A buffer in the card's own memory for title memory that enhanced
    /// barriers synchronize. It is made with a first layout (undefined), so
    /// copies and shader accesses stay in one barrier model, even where a
    /// copy's destination becomes a source inside one `ExecuteCommandLists`.
    /// With `place_at` (heap, offset) it is placed there and the heap's
    /// owner books it; else it is committed and booked in the copies' pool.
    /// `None` on a device without `ID3D12Device10`, before anything is
    /// counted.
    pub(crate) fn title_buffer_of_ours(
        &self,
        bytes: u64,
        place_at: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        let newer = self.device.cast::<ID3D12Device10>().ok()?;
        let layout = linear_enhanced(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let first = D3D12_BARRIER_LAYOUT_UNDEFINED;
        let mut made: Option<ID3D12Resource> = None;
        let created = if let Some((heap, offset)) = place_at {
            // SAFETY: plain creation inside a live heap.
            unsafe {
                newer.CreatePlacedResource2(heap, offset, &layout, first, None, None, &mut made)
            }
        } else {
            crate::made::at("card buffer", bytes);
            tally(MADE_CARD, bytes);
            let card_own = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            // SAFETY: plain creation from filled descriptions.
            let committed = unsafe {
                newer.CreateCommittedResource3(
                    &card_own,
                    D3D12_HEAP_FLAG_NONE,
                    &layout,
                    first,
                    None,
                    None,
                    None,
                    &mut made,
                )
            };
            if let (Ok(()), Some(buffer)) = (&committed, &made) {
                let note = (Rank::Elevated, "unordered access", bytes);
                self.book(HostPool::Copies, &card_own, buffer, note);
            }
            committed
        };
        if let Err(error) = created {
            let placed = place_at.is_some();
            tracing::warn!(%error, bytes, placed, "host buffers: could not make a title buffer the card owns");
            return None;
        }
        made
    }

    /// [`Host::uav_buffer_in_heap`] over a GPU upload heap of its own
    /// (`crate::bar_memory`, the card's memory behind a large BAR), counted
    /// in `ledger`. The heap is new, so the buffer starts zeroed. Shaders
    /// use it; the CPU never maps or reads it back. `None`, with nothing
    /// counted, where no such heap can be made.
    #[track_caller]
    pub(crate) fn uav_bar_buffer_in_heap(
        &self,
        ledger: HostPool,
        bytes: u64,
    ) -> Option<crate::bar_memory::BarUavHeap> {
        let over_bar = crate::bar_memory::alloc_uav_bar_heap(&self.device, ledger, bytes)?;
        crate::made::at("card BAR buffer", bytes);
        tally(MADE_CARD, bytes);
        let what = "unordered access, over a GPU_UPLOAD BAR heap of its own";
        note_buffer(what, &over_bar.buffer, bytes);
        Some(over_bar)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_are_linear_and_never_empty() {
        for (size, width) in [(0, 1), (1, 1), (65_536, 65_536), (3 << 30, 3 << 30)] {
            let layout = linear(size, D3D12_RESOURCE_FLAG_NONE);
            assert_eq!(layout.Width, width);
            assert_eq!(layout.Dimension, D3D12_RESOURCE_DIMENSION_BUFFER);
            assert_eq!(layout.Layout, D3D12_TEXTURE_LAYOUT_ROW_MAJOR);
            assert_eq!(
                (layout.Height, layout.DepthOrArraySize, layout.MipLevels),
                (1, 1, 1)
            );
            assert_eq!((layout.SampleDesc.Count, layout.SampleDesc.Quality), (1, 0));
            assert_eq!((layout.Alignment, layout.Format), (0, Default::default()));
        }
        let writable = linear(16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert_eq!(writable.Flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }

    #[test]
    fn enhanced_buffers_describe_the_same_linear_buffer() {
        for size in [0, 1, 65_536, 3 << 30] {
            let plain = linear(size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let enhanced = linear_enhanced(size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            assert_eq!(enhanced.Width, size.max(1));
            assert_eq!(enhanced.Dimension, D3D12_RESOURCE_DIMENSION_BUFFER);
            assert_eq!(enhanced.Layout, D3D12_TEXTURE_LAYOUT_ROW_MAJOR);
            assert_eq!(enhanced.Flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            assert_eq!(
                (
                    enhanced.Height,
                    enhanced.DepthOrArraySize,
                    enhanced.MipLevels
                ),
                (1, 1, 1)
            );
            assert_eq!(
                (enhanced.SampleDesc.Count, enhanced.SampleDesc.Quality),
                (1, 0)
            );
            assert_eq!(
                (enhanced.Alignment, enhanced.Format),
                (0, Default::default())
            );
            assert_eq!(enhanced.SamplerFeedbackMipRegion, Default::default());
            assert_eq!((enhanced.Width, enhanced.Flags), (plain.Width, plain.Flags));
        }
    }

    #[test]
    fn made_pairs_are_shared_then_card() {
        assert_eq!((MADE_SHARED, MADE_CARD), (2, 4));
        assert!(MADE_CARD + 1 < MADE.len());
    }
}
