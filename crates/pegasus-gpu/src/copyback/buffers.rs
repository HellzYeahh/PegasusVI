//! Textures the card writes and the title's CPU then reads.
//!
//! The layer keeps what the card writes into a texture on the host, so the
//! texture's own guest memory never sees it. For each texture the title
//! reads on the CPU, the layer therefore keeps a mirror: a readback-heap
//! buffer, mapped for its whole life, that a copy behind every submission
//! writing the texture fills. The title is pointed at the mirror instead
//! of the texture's memory, in three ways.
//!
//! - **By address.** The water code reads several textures through their
//!   memory on the console: the ocean region maps (`tex_rtgt_cpu_view_init_q`
//!   and the query setup's fallbacks), the water query targets
//!   (`tex_water_query_readback_step_q`, state 3) and the targets of water
//!   sets A and B (`tex_water_uav_target_create_cpu_view_q`). Each is one
//!   level in the console's linear layout, whose rows sit 256 bytes apart
//!   just like the rows of a texture copied into a buffer, so a reader
//!   finds every texel in the mirror where it would have looked in the
//!   texture. The front end replaces those functions (and retargets the one
//!   call in the query step) and asks here for the mirror by the texture's
//!   resource object ([`texture_buffer`]).
//! - **By a read Map** ([`ReadbackCase::ReadMap`], `super::map_target`). The exposure
//!   targets, the trail map's two byte grids and the 1k block are Mapped
//!   with a read lock and read on the CPU. The Map answers with the mirror.
//!   `tex_lock` adds the subresource's offset in its layout, which is 0
//!   for these (one level, one slice), and the readers walk rows at a
//!   256-byte pitch. Most read between Map and Unmap; the trail map's
//!   readers keep the pointer until the same target is locked again two
//!   calls later, which is fine because a mirror lasts as long as its
//!   texture and an Unmap does nothing to it.
//! - **As an item's copy destination** ([`item_block`]). Readback items
//!   the title makes over a card-written texture (the RGBA8 capture target,
//!   the studio shot's target and others) read the texture in place two or
//!   three frames after asking, through the item's source (+0x18) and
//!   getter (+0x38). Such an item is given a shelf of its own size, rows at
//!   the item's pitch (+0x58), as destination (+0x50) and source. Its copy
//!   is recorded in the title's own list where the title calls
//!   `gctx_copy_from_texture_memory_q` ([`item_copy`],
//!   `crate::list::copy_to_block`), so it captures the texture at that
//!   point in the list, as the console's in-place read did.
//!
//! A mirror starts zeroed and its rows are whole (a reader of the last row
//! at the row pitch stays inside). It is refilled behind each submission
//! whose lists moved the texture into a write state, and once behind the
//! next submission when the texture's host copy already existed before the
//! mirror was asked for (`super::copy_list_behind` records these copies). Nothing
//! happens when a copy finishes: no landing, no retiling, no guest write,
//! and no read ever waits. What keeps a reader off a mirror whose copy has
//! not run is the title's own timing (a ring slot is read two update ticks
//! after its write was recorded, a query target two calls after its
//! dispatch, a Mapped target a frame or more after its write, all without
//! a fence, as on the console), together with `crate::host` showing the
//! title that a submission ran only once all of it, the copies behind
//! included, has run.
//!
//! A mirror goes with its texture ([`forget`], when the title releases the
//! resource object) and an item's shelf with the item ([`item_free`], at
//! `tex_readback_item_free_copy_dest_q`), each through the host's
//! fence-gated retirement. No mapping is kept around for a pointer the
//! title might still hold: a stale reader faults at once, which names it.

use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::tally::Tally;
use crate::{host::FastMap, host::HostList, resource::HostTexture};

#[cfg(test)]
mod pins;

/// Logs a warning the first time this call site is reached for each
/// [`ReadbackCase`].
macro_rules! warn_first_time_for {
    ($case:expr, $($what:tt)*) => {{
        static FIRST: [std::sync::Once; CASE_COUNT] = [const { std::sync::Once::new() }; CASE_COUNT];
        FIRST[$case as usize].call_once(|| tracing::warn!($($what)*));
    }};
}

/// Who reads a mirror. Only the counts tell them apart; the mechanism is
/// the same for all. The order fixes each one's counter slot, 0 to 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ReadbackCase {
    /// The CPU view of an ocean region map, made by
    /// `tex_rtgt_cpu_view_init_q` or a fallback in the query setup.
    RegionMap,
    /// A target the water query step (`tex_water_query_readback_step_q`)
    /// reads.
    QueryTarget,
    /// A target of water set A or B, viewed through
    /// `tex_water_uav_target_create_cpu_view_q`.
    WaterTarget,
    /// A readback item's shelf.
    Item,
    /// A texture Mapped with a read lock (`super::map_target`).
    ReadMap,
}

/// Why a texture or an item gets no buffer; the text is what callers see.
#[derive(Clone, Copy)]
enum NoMirror {
    NotOurs,
    NoTexture,
    DepthOrMultisampled,
    NoHostCopy,
    NoHost,
    NoFootprint,
    NoItemFootprint,
    NoBuffer,
}

impl NoMirror {
    fn text(self) -> &'static str {
        match self {
            NoMirror::NotOurs => "the texture's resource object is not one of the layer's",
            NoMirror::NoTexture => "the resource object is no texture, or one at a handle",
            NoMirror::DepthOrMultisampled => "a depth or multisampled texture",
            NoMirror::NoHostCopy => "no host copy of the texture",
            NoMirror::NoHost => "no host",
            NoMirror::NoFootprint => "no copyable footprint",
            NoMirror::NoItemFootprint => "no copyable footprint of the item's level",
            NoMirror::NoBuffer => "no read-back buffer",
        }
    }
}

const CASE_COUNT: usize = 5;

fn locked_or_poisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// ----- Shelves: readback-heap buffers mapped for life -----

/// A committed readback-heap buffer of the layer's own and where it is
/// mapped. Its own resource rather than a slice of a shared heap, so that
/// once retired its address holds no memory at all.
struct Shelf {
    gpu: Arc<crate::native_book::book::Binding<ID3D12Resource>>,
    cpu: usize,
    bytes: u64,
}

impl Shelf {
    /// Allocate on the readback heap. Mapping and accounting follow only on success.
    fn allocate(
        device: &ID3D12Device,
        heap: &D3D12_HEAP_PROPERTIES,
        bytes: u64,
    ) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let mut buffer = None;
        // SAFETY: a committed copy destination described by the local buffer and heap descriptors.
        unsafe {
            device.CreateCommittedResource(
                heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        }.inspect_err(|why| {
            warn_first_time!(
                error = %why,
                size = bytes,
                "readback buffers: none could be made for a texture the card writes and the CPU reads (said once)"
            );
        }).ok()?;
        buffer
    }

    /// A zeroed shelf of `bytes` bytes (one at least on the card), mapped.
    fn open(bytes: u64) -> Option<Shelf> {
        let host = crate::host::host()?;
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let resource = Self::allocate(&host.device, &readback_heap, bytes)?;
        let mut cpu = std::ptr::null_mut();
        // SAFETY: our readback buffer, mapped once for its whole life so any
        // part of it may be read at any time; zeroed before anyone sees it.
        unsafe {
            if resource.Map(0, None, Some(&mut cpu)).is_err() || cpu.is_null() {
                return None;
            }
            cpu.cast::<u8>().write_bytes(0, bytes as usize);
        }
        // Only a shelf that mapped is counted.
        crate::hostmem::committed(
            crate::hostmem::HostPool::ReadBack,
            &readback_heap,
            &resource,
        );
        TALLY.bump(SHELVES_MADE);
        TALLY.bump_by(SHELF_BYTES, bytes);
        // Publish the exact mapped resource before exposing its address.
        // Sharing a shelf holds the same allocation, never an extra COM ref.
        let handle = crate::native_book::register_texture_readback(
            cpu as u64,
            bytes,
            "copyback::buffers::Shelf",
        );
        // SAFETY: this mapped allocation is a live linear D3D12 buffer.
        let gpu_va = unsafe { resource.GetGPUVirtualAddress() };
        Some(Shelf {
            gpu: Arc::new(crate::native_book::book::Binding::new(
                crate::native_book::book::Kind::Shelf,
                gpu_va,
                resource,
                handle,
            )),
            cpu: cpu as usize,
            bytes,
        })
    }

    /// A second handle on the same buffer.
    fn share(&self) -> Shelf {
        Shelf {
            gpu: self.gpu.clone(),
            cpu: self.cpu,
            bytes: self.bytes,
        }
    }

    /// The only way a shelf goes: to the host, which drops it once every
    /// submission that may copy into it has finished (`crate::host::retire`).
    /// Its mapping goes with it.
    fn retire(self) {
        TALLY.bump(SHELVES_RETIRED);
        TALLY.bump_by(SHELF_BYTES_RETIRED, self.bytes);
        crate::native_book::global_book().release_shelf(self.gpu.handle());
        crate::host::retire(self.gpu);
    }
}

// ----- Mirrors and item shelves -----

/// A texture's mirror.
pub(crate) struct Mirror {
    reader: ReadbackCase,
    shelf: Shelf,
    /// Where subresource 0 of the host texture goes: offset 0.
    layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// Send frames of the copies still running, oldest first.
    flying: Mutex<VecDeque<u64>>,
    /// One more than the send frame of the last copy that ran; zero until
    /// one has.
    ran_after: AtomicU64,
    /// One more than the frame of the last read the check judged.
    #[cfg(feature = "diagnostics")]
    judged_in: AtomicU64,
}

/// A readback item's shelf and what its copy reads.
struct ItemShelf {
    shelf: Shelf,
    source_texture: usize,
    subresource: u32,
    layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// Rows of the layout (block rows for a block format).
    row_count: u32,
}

/// A mirror to fill and the host texture it is filled from.
type Fill = (Arc<Mirror>, Arc<HostTexture>);

#[derive(Default)]
struct Books {
    by_texture: FastMap<usize, Arc<Mirror>>,
    /// By mapped address, which is what the check gets from a reader.
    #[cfg(feature = "diagnostics")]
    by_address: FastMap<usize, Arc<Mirror>>,
    /// Mirrors owed one copy behind the next submission: made after their
    /// host copy (which may hold a write sent earlier), or left over when no
    /// list could carry their copy.
    owed: Vec<Fill>,
    /// Shelves of live items, by address.
    items: FastMap<usize, ItemShelf>,
}

static BOOKS: LazyLock<RwLock<Books>> = LazyLock::new(RwLock::default);
/// Live mirror count in `BOOKS.by_texture` (maintained under `books_mut()`);
/// zero guarantees both `by_texture` and `owed` are empty.
static MIRROR_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Live item shelf count in `BOOKS.items` (maintained under `books_mut()`).
static ITEM_COUNT: AtomicUsize = AtomicUsize::new(0);

fn books() -> RwLockReadGuard<'static, Books> {
    BOOKS.read().unwrap_or_else(|e| e.into_inner())
}

fn books_mut() -> RwLockWriteGuard<'static, Books> {
    BOOKS.write().unwrap_or_else(|e| e.into_inner())
}

// ----- Counters -----

/// Blocks of one counter per [`ReadbackCase`]: asks; mirrors made and their bytes;
/// mirrors whose console layout is not linear at the copy's row pitch;
/// textures with more than one subresource (only the first is copied);
/// copies and their bytes.
const ASKS: usize = 0;
const MADE_FOR: usize = ASKS + CASE_COUNT;
const MADE_BYTES_FOR: usize = MADE_FOR + CASE_COUNT;
const PITCH_MISMATCH_FOR: usize = MADE_BYTES_FOR + CASE_COUNT;
const SEVERAL_PARTS_FOR: usize = PITCH_MISMATCH_FOR + CASE_COUNT;
const COPIES_FOR: usize = SEVERAL_PARTS_FOR + CASE_COUNT;
const COPY_BYTES_FOR: usize = COPIES_FOR + CASE_COUNT;
/// Single counters.
const ASKED_AGAIN: usize = COPY_BYTES_FOR + CASE_COUNT;
const SHELVES_MADE: usize = ASKED_AGAIN + 1;
const SHELF_BYTES: usize = ASKED_AGAIN + 2;
const SHELVES_RETIRED: usize = ASKED_AGAIN + 3;
const SHELF_BYTES_RETIRED: usize = ASKED_AGAIN + 4;
const REFUSALS: usize = ASKED_AGAIN + 5;
/// An item's row pitch the host's copy cannot write (its rows then use the
/// host's pitch).
const ITEM_PITCH_REFUSED: usize = ASKED_AGAIN + 6;
const OWED_COPIES: usize = ASKED_AGAIN + 7;
const COPIES_RAN: usize = ASKED_AGAIN + 8;
const RUN_WAIT_FRAMES: usize = ASKED_AGAIN + 9;
const RUN_WAIT_MOST: usize = ASKED_AGAIN + 10;
const COPIES_UNRECORDED: usize = ASKED_AGAIN + 11;
const ITEM_SHELVES: usize = ASKED_AGAIN + 12;
const ITEM_COPIES: usize = ASKED_AGAIN + 13;
const ITEM_COPIES_MISSED: usize = ASKED_AGAIN + 14;
const ITEM_SHELVES_FREED: usize = ASKED_AGAIN + 15;
/// The check (diagnostics), per [`ReadbackCase`]: reads judged (once a frame per
/// mirror); of them before any copy had run; with a copy sent two frames
/// ago or more still running. And reads at an address that is no mirror.
#[cfg(feature = "diagnostics")]
const READS_FOR: usize = ASKED_AGAIN + 16;
#[cfg(feature = "diagnostics")]
const READS_EARLY_FOR: usize = READS_FOR + CASE_COUNT;
#[cfg(feature = "diagnostics")]
const READS_LATE_FOR: usize = READS_EARLY_FOR + CASE_COUNT;
#[cfg(feature = "diagnostics")]
const READS_ELSEWHERE: usize = READS_LATE_FOR + CASE_COUNT;
#[cfg(feature = "diagnostics")]
const CELLS: usize = READS_ELSEWHERE + 1;
#[cfg(not(feature = "diagnostics"))]
const CELLS: usize = ASKED_AGAIN + 16;

static TALLY: Tally<CELLS> = Tally::new();

/// Depth textures and multisampled ones are never mirrored.
fn depth_or_multisampled(about: &crate::resource::ResourceDesc) -> bool {
    const DEPTH_FLAG: u32 = 0x2;
    about.bind_flags() & DEPTH_FLAG != 0 || about.sample_count() > 1
}

// ----- A texture's mirror -----

/// The title's CPU reads `texture` (the resource object of one of our
/// textures) for `reader`: the address of its mirror, made on the first ask
/// with the row pitch and rows of the host texture's level in a copy. `Err`
/// says why there is none: not our resource, depth or multisampled, at a
/// handle, no host copy, or no buffer.
pub fn texture_buffer(texture: usize, reader: ReadbackCase) -> Result<usize, &'static str> {
    TALLY.bump(ASKS + reader as usize);
    if MIRROR_COUNT.load(Acquire) != 0
        && let Some(mirror) = books().by_texture.get(&texture)
    {
        TALLY.bump(ASKED_AGAIN);
        return Ok(mirror.shelf.cpu);
    }
    mirror_for(texture, reader).map_err(|why_not| {
        TALLY.bump(REFUSALS);
        why_not.text()
    })
}

/// Query exactly one subresource. Only mirrors request the unpadded byte count.
fn copy_rows(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    subresource: u32,
    total: Option<&mut u64>,
) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32) {
    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0;
    // SAFETY: one output for each requested field, starting at offset zero.
    unsafe {
        device.GetCopyableFootprints(
            desc,
            subresource,
            1,
            0,
            Some(&raw mut layout),
            Some(&raw mut rows),
            None,
            total.map(std::ptr::from_mut),
        );
    }
    (layout, rows)
}

fn padded_bytes(layout: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, rows: u32) -> u64 {
    let footprint = &layout.Footprint;
    u64::from(footprint.RowPitch) * u64::from(rows) * u64::from(footprint.Depth.max(1))
}

#[test]
fn padded_bytes_includes_the_last_row_of_each_slice() {
    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    layout.Footprint.RowPitch = 256;
    assert_eq!(padded_bytes(&layout, 0), 0);
    assert_eq!(padded_bytes(&layout, 3), 768);
    layout.Footprint.Depth = 4;
    assert_eq!(padded_bytes(&layout, 3), 3072);
}

/// Makes and files the mirror of `texture` for `reader`.
fn mirror_for(texture: usize, reader: ReadbackCase) -> Result<usize, NoMirror> {
    let resource_object = texture as crate::object::This;
    if !crate::resource::is_resource(resource_object) {
        return Err(NoMirror::NotOurs);
    }
    let (_, about) = crate::resource::texture_memory(resource_object).ok_or(NoMirror::NoTexture)?;
    if depth_or_multisampled(&about) {
        return Err(NoMirror::DepthOrMultisampled);
    }
    // Ask whether the host copy already exists before asking for it (that
    // ask makes it): one made earlier may hold a write sent before now.
    let existed = crate::resource::host_copy_made(resource_object);
    let host_side = match existed.clone() {
        Some(copy) => copy,
        None => crate::resource::host_copy(resource_object).ok_or(NoMirror::NoHostCopy)?,
    };
    let host = crate::host::host().ok_or(NoMirror::NoHost)?;
    // SAFETY: the host copy is alive.
    let texture_desc = unsafe { host_side.texture.GetDesc() };
    let slices = match texture_desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 1,
        _ => u32::from(texture_desc.DepthOrArraySize).max(1),
    };
    let parts = slices * u32::from(texture_desc.MipLevels).max(1);
    if parts >= 2 {
        TALLY.bump(SEVERAL_PARTS_FOR + reader as usize);
        warn_first_time_for!(
            reader,
            case = ?reader,
            desc = ?about,
            parts,
            "copyback: card-written, CPU-read texture with several subresources; only subresource 0 is copied back"
        );
    }
    let mut needed = 0;
    let (layout, row_count) = copy_rows(&host.device, &texture_desc, 0, Some(&mut needed));
    if needed == 0 || needed == u64::MAX {
        return Err(NoMirror::NoFootprint);
    }
    let pitch = layout.Footprint.RowPitch;
    // Every row whole, the padding of the last included: a reader may read
    // the last row at the full pitch.
    let bytes = needed.max(padded_bytes(&layout, row_count));
    // The readers look for texels in the console's linear layout, rows at
    // level 0's pitch, so the mirror's rows must sit at the same pitch.
    let console = crate::resource::texture_layout(&about).and_then(|shape| {
        let plane = shape.planes.first()?;
        let level0 = plane.layout.mips.first()?;
        let linear = plane.layout.desc.swizzle.0 == 0;
        Some((
            linear,
            u64::from(level0.pitch) * u64::from(plane.layout.desc.element_bytes),
        ))
    });
    if console != Some((true, u64::from(pitch))) {
        TALLY.bump(PITCH_MISMATCH_FOR + reader as usize);
        warn_first_time_for!(
            reader,
            case = ?reader,
            desc = ?about,
            console = ?console,
            buffer = pitch,
            "copyback: card-written, CPU-read texture whose layout differs from the console's plain rows at the buffer pitch; readers see texels at other offsets than on the console"
        );
    }
    let shelf = Shelf::open(bytes).ok_or(NoMirror::NoBuffer)?;
    let address = shelf.cpu;
    let mirror = Arc::new(Mirror {
        reader,
        shelf,
        layout,
        flying: Mutex::default(),
        ran_after: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        judged_in: AtomicU64::new(0),
    });
    let mut book = books_mut();
    if let Some(first) = book.by_texture.get(&texture) {
        // Two threads asked at once; the one filed first wins.
        let winner = first.shelf.cpu;
        drop(book);
        mirror.shelf.share().retire();
        return Ok(winner);
    }
    book.by_texture.insert(texture, mirror.clone());
    #[cfg(feature = "diagnostics")]
    book.by_address.insert(address, mirror.clone());
    if existed.is_some() {
        book.owed.push((mirror, host_side));
    }
    MIRROR_COUNT.store(book.by_texture.len(), Release);
    drop(book);
    TALLY.bump(MADE_FOR + reader as usize);
    TALLY.bump_by(MADE_BYTES_FOR + reader as usize, bytes);
    tracing::debug!(
        resource = texture,
        case = ?reader,
        desc = ?about,
        bytes,
        row_pitch = pitch,
        "copyback: readback buffer created for a card-written, CPU-read texture"
    );
    Ok(address)
}

/// The title released the resource object `texture`: its mirror is
/// retired.
pub(crate) fn forget(texture: usize) {
    if MIRROR_COUNT.load(Acquire) == 0 {
        return;
    }
    if !books().by_texture.contains_key(&texture) {
        return;
    }
    let mut book = books_mut();
    let Some(mirror) = book.by_texture.remove(&texture) else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    book.by_address.remove(&mirror.shelf.cpu);
    book.owed
        .retain(|(waiting, _)| !Arc::ptr_eq(waiting, &mirror));
    MIRROR_COUNT.store(book.by_texture.len(), Release);
    drop(book);
    mirror.shelf.share().retire();
}

/// Whether `fills` already holds `mirror`.
fn holds(fills: &[Fill], mirror: &Arc<Mirror>) -> bool {
    fills.iter().any(|(other, _)| Arc::ptr_eq(other, mirror))
}

/// The mirrors to fill behind a submission of `runs`: those of every
/// texture the runs' lists moved into a write state, then every one owed a
/// copy (which this takes).
pub(super) fn written(runs: &[&HostList]) -> Vec<Fill> {
    if MIRROR_COUNT.load(Acquire) == 0 {
        return Vec::new();
    }
    let mut fills: Vec<Fill> = Vec::new();
    let owed_any = {
        let book = books();
        if book.by_texture.is_empty() {
            return fills;
        }
        for list in runs {
            for (texture, host_side) in list.wrote() {
                let Some(mirror) = book.by_texture.get(&texture) else {
                    continue;
                };
                if !holds(&fills, mirror) {
                    fills.push((mirror.clone(), host_side));
                }
            }
        }
        !book.owed.is_empty()
    };
    if owed_any {
        let mut owed = std::mem::take(&mut books_mut().owed);
        owed.retain(|(mirror, _)| !holds(&fills, mirror));
        TALLY.bump_by(OWED_COPIES, owed.len() as u64);
        fills.append(&mut owed);
    }
    fills
}

/// A copy location naming `resource` without taking a reference on it.
///
/// # Safety
/// `resource` must outlive every use of the location.
unsafe fn borrowed(resource: &ID3D12Resource) -> ManuallyDrop<Option<ID3D12Resource>> {
    // SAFETY: an interface pointer copied bit for bit; the `ManuallyDrop`
    // keeps it from being released.
    unsafe { std::mem::transmute_copy(resource) }
}

/// Records the copies of `fills` ([`written`]) on `list`: subresource 0 of
/// each host texture into its mirror. The textures are already readable by
/// a copy (`super::copy_list_behind` placed the barriers).
pub(super) fn record(list: &ID3D12GraphicsCommandList, fills: &[Fill]) {
    for (mirror, host_side) in fills {
        // SAFETY: `list` is open; the mirror's buffer and the host texture
        // live through the submission (the books and `fills` hold them, and a
        // retired shelf is dropped only after this submission finishes).
        unsafe {
            let into = D3D12_TEXTURE_COPY_LOCATION {
                pResource: borrowed(mirror.shelf.gpu.get(true)),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: mirror.layout,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: borrowed(&host_side.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.CopyTextureRegion(&into, 0, 0, 0, &from, None);
        }
    }
}

/// The copies of `fills` were recorded behind a submission sent in `frame`.
pub(super) fn sent(fills: &[Fill], frame: u64) {
    for (mirror, _) in fills {
        let reader = mirror.reader as usize;
        TALLY.bump(COPIES_FOR + reader);
        TALLY.bump_by(COPY_BYTES_FOR + reader, mirror.shelf.bytes);
        locked_or_poisoned(&mirror.flying).push_back(frame);
    }
}

/// No list could carry the copies of `fills`: each mirror whose texture
/// still lives is owed one behind the next submission.
pub(super) fn not_recorded(fills: &[Fill]) {
    TALLY.bump_by(COPIES_UNRECORDED, fills.len() as u64);
    let mut book = books_mut();
    for (mirror, host_side) in fills {
        let filed = book
            .by_texture
            .values()
            .any(|live| Arc::ptr_eq(live, mirror));
        if filed && !holds(&book.owed, mirror) {
            book.owed.push((mirror.clone(), host_side.clone()));
        }
    }
}

/// A copy sent in frame `sent_in` ran (its submission's lists finished): only
/// counted.
pub(super) fn ran(mirror: &Mirror, sent_in: u64) {
    locked_or_poisoned(&mirror.flying).pop_front();
    mirror.ran_after.store(sent_in + 1, Relaxed);
    let waited = crate::frame::frame_index().saturating_sub(sent_in);
    TALLY.bump(COPIES_RAN);
    TALLY.bump_by(RUN_WAIT_FRAMES, waited);
    TALLY.keep_most(RUN_WAIT_MOST, waited);
}

// ----- Item shelves -----

/// Whether `texture` is one the card writes, as an item's shelf
/// requires: our resource object with guest memory (not at a handle),
/// neither depth nor multisampled, which the host renders to or writes (a
/// target or unordered-access flag, or a past copy or resolve into it),
/// and which has a host copy. Anything else is the title's own: loaded and
/// mip textures at handles, which the layer's replacements of rows 32 and
/// 35 fill, and the title's fallback textures.
pub fn card_written(texture: usize) -> bool {
    let resource_object = texture as crate::object::This;
    if !crate::resource::is_resource(resource_object) {
        return false;
    }
    match crate::resource::texture_memory(resource_object) {
        Some((_, about)) if !depth_or_multisampled(&about) => {}
        _ => return false,
    }
    let host_fills = !crate::resource::title_fills(resource_object)
        || crate::resource::host_wrote(resource_object);
    // Asked last: asking makes the host copy.
    host_fills && crate::resource::host_copy(resource_object).is_some()
}

/// A shelf for an item over card-written `texture` ([`card_written`]): the
/// title's `mip` and `slice`, rows at the item's pitch `item_pitch`,
/// `at_least` bytes or more. Its address, or why there is none.
pub fn item_block(
    texture: usize,
    mip: u32,
    slice: u32,
    item_pitch: u32,
    at_least: u32,
) -> Result<usize, &'static str> {
    item_shelf(texture, mip, slice, item_pitch, at_least).map_err(NoMirror::text)
}

fn item_shelf(
    texture: usize,
    mip: u32,
    slice: u32,
    item_pitch: u32,
    at_least: u32,
) -> Result<usize, NoMirror> {
    let resource_object = texture as crate::object::This;
    let host_side = crate::resource::host_copy(resource_object).ok_or(NoMirror::NoHostCopy)?;
    let host = crate::host::host().ok_or(NoMirror::NoHost)?;
    // SAFETY: the host copy is alive.
    let texture_desc = unsafe { host_side.texture.GetDesc() };
    let subresource = match texture_desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => mip,
        _ => mip + slice * u32::from(texture_desc.MipLevels).max(1),
    };
    let (mut layout, row_count) = copy_rows(&host.device, &texture_desc, subresource, None);
    if layout.Footprint.RowPitch == 0 || row_count == 0 {
        return Err(NoMirror::NoItemFootprint);
    }
    // Rows in order at the item's pitch, which its getter reads with. A
    // pitch the copy cannot write is reported and the host's is used.
    let host_pitch = layout.Footprint.RowPitch;
    let pitch_ok =
        item_pitch >= host_pitch && item_pitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    if pitch_ok {
        layout.Footprint.RowPitch = item_pitch;
    } else {
        TALLY.bump(ITEM_PITCH_REFUSED);
        warn_first_time!(
            pitch = item_pitch,
            host = host_pitch,
            "a readback item's row pitch is not one the host's copy can write: its block's rows are at the host's"
        );
    }
    let rows_bytes = padded_bytes(&layout, row_count);
    let shelf = Shelf::open(rows_bytes.max(u64::from(at_least))).ok_or(NoMirror::NoBuffer)?;
    let address = shelf.cpu;
    let shelf_bytes = shelf.bytes;
    TALLY.bump(MADE_FOR + ReadbackCase::Item as usize);
    TALLY.bump_by(MADE_BYTES_FOR + ReadbackCase::Item as usize, shelf_bytes);
    TALLY.bump(ITEM_SHELVES);
    {
        let mut book = books_mut();
        book.items.insert(
            address,
            ItemShelf {
                shelf,
                source_texture: texture,
                subresource,
                layout,
                row_count,
            },
        );
        ITEM_COUNT.store(book.items.len(), Release);
    }
    Ok(address)
}

/// The title records its copy of an item's level into `destination` in its
/// list `title_list`: recorded there as a copy of the texture's level into
/// the shelf (`crate::list::copy_to_block`). False if `destination` is not
/// one of our shelves.
pub fn item_copy(title_list: usize, destination: usize) -> bool {
    if ITEM_COUNT.load(Acquire) == 0 {
        return false;
    }
    // Taken out of the books so the list is recorded with no lock held.
    let found = books().items.get(&destination).map(|item| ItemCopy {
        into: item.shelf.gpu.clone(),
        texture: item.source_texture,
        subresource: item.subresource,
        layout: item.layout,
        row_count: item.row_count,
    });
    let Some(copy) = found else {
        return false;
    };
    let list_object = title_list as crate::object::This;
    let texture_object = copy.texture as crate::object::This;
    if crate::list::copy_to_block(
        list_object,
        texture_object,
        copy.subresource,
        copy.into.get(false),
        copy.layout,
    ) {
        copy.into.get(true);
        TALLY.bump(ITEM_COPIES);
        TALLY.bump(COPIES_FOR + ReadbackCase::Item as usize);
        let moved = u64::from(copy.layout.Footprint.RowPitch) * u64::from(copy.row_count);
        TALLY.bump_by(COPY_BYTES_FOR + ReadbackCase::Item as usize, moved);
    } else {
        TALLY.bump(ITEM_COPIES_MISSED);
        warn_first_time!(
            resource = copy.texture,
            "a readback item's copy into its block was not recorded"
        );
    }
    true
}

/// What an item's copy needs, copied out of its [`ItemShelf`].
struct ItemCopy {
    into: Arc<crate::native_book::book::Binding<ID3D12Resource>>,
    texture: usize,
    subresource: u32,
    layout: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    row_count: u32,
}

/// The title frees the item copy destination `destination`: its shelf is
/// retired. False if it is not one of our shelves.
pub fn item_free(destination: usize) -> bool {
    if ITEM_COUNT.load(Acquire) == 0 {
        return false;
    }
    let removed = {
        let mut book = books_mut();
        let removed = book.items.remove(&destination);
        if removed.is_some() {
            ITEM_COUNT.store(book.items.len(), Release);
        }
        removed
    };
    match removed {
        Some(item) => {
            TALLY.bump(ITEM_SHELVES_FREED);
            item.shelf.retire();
            true
        }
        None => false,
    }
}

// ----- The read check (diagnostics) -----

/// The title reads the mirror at `reader_pointer` (which points at the
/// mirror's start). Judged at most once a frame per mirror: read before any
/// copy into it had run, or while a copy sent two frames ago or more is
/// still running (the title's own timing reads two frames or more after
/// the write).
#[cfg(feature = "diagnostics")]
pub(super) fn judge_read(reader_pointer: usize) {
    if reader_pointer == 0 {
        return;
    }
    if MIRROR_COUNT.load(Acquire) == 0 {
        TALLY.bump(READS_ELSEWHERE);
        return;
    }
    let found = books().by_address.get(&reader_pointer).cloned();
    let Some(mirror) = found else {
        TALLY.bump(READS_ELSEWHERE);
        return;
    };
    let this_frame = crate::frame::frame_index();
    if mirror.judged_in.swap(this_frame + 1, Relaxed) == this_frame + 1 {
        return;
    }
    let reader = mirror.reader as usize;
    TALLY.bump(READS_FOR + reader);
    if mirror.ran_after.load(Relaxed) == 0 {
        TALLY.bump(READS_EARLY_FOR + reader);
    }
    let oldest = locked_or_poisoned(&mirror.flying).front().copied();
    if let Some(sent_in) = oldest
        && this_frame >= sent_in + 2
    {
        TALLY.bump(READS_LATE_FOR + reader);
    }
}

// ----- Frame report (diagnostics) -----

/// Logs this module's lines of the periodic report (called from
/// `super::report` with the frames since the last one).
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames_since: f64) {
    use super::tally::Line;
    let w = TALLY.window();
    let rate = |cell: usize| w.per_frame(cell, frames_since);
    let mb = |cell: usize| w.mb_per_frame(cell, frames_since);
    let total = |cell: usize| w.totals[cell];
    let all_cases = |block: usize| (0..CASE_COUNT).map(|case| total(block + case)).sum::<u64>();
    let read_map = ReadbackCase::ReadMap as usize;
    let item = ReadbackCase::Item as usize;

    // Mirrors and item shelves alive now, by case, and their bytes.
    let (alive, alive_bytes) = {
        let book = books();
        let mut alive = [0u64; CASE_COUNT];
        let mut bytes = 0u64;
        for mirror in book.by_texture.values() {
            alive[mirror.reader as usize] += 1;
            bytes += mirror.shelf.bytes;
        }
        alive[item] = book.items.len() as u64;
        bytes += book
            .items
            .values()
            .map(|shelf| shelf.shelf.bytes)
            .sum::<u64>();
        (alive, bytes)
    };
    tracing::debug!(
        "{}",
        Line::new("  readback buffers of textures the card writes and the CPU reads: now ")
            .count(alive.iter().sum())
            .say(" (")
            .real(alive_bytes as f64 / 1e6, 2)
            .say(" MB): region maps ")
            .count(alive[0])
            .say(", query targets ")
            .count(alive[1])
            .say(", water set targets ")
            .count(alive[2])
            .say(", item blocks ")
            .count(alive[3])
            .say(", read-Mapped textures ")
            .count(alive[4])
            .say("; made since the start ")
            .count(total(SHELVES_MADE))
            .say(" (")
            .real(total(SHELF_BYTES) as f64 / 1e6, 2)
            .say(" MB): region maps ")
            .count(total(MADE_FOR))
            .say(", query targets ")
            .count(total(MADE_FOR + 1))
            .say(", water set targets ")
            .count(total(MADE_FOR + 2))
            .say(", item blocks ")
            .count(total(MADE_FOR + 3))
            .say(", read-Mapped textures ")
            .count(total(MADE_FOR + 4))
            .say("; released ")
            .count(total(SHELVES_RETIRED))
            .say(" (")
            .real(total(SHELF_BYTES_RETIRED) as f64 / 1e6, 2)
            .say(" MB); asked again ")
            .count(total(ASKED_AGAIN))
            .say(", refused ")
            .count(total(REFUSALS))
            .say("; asked by region views ")
            .count(total(ASKS))
            .say(", the query step ")
            .count(total(ASKS + 1))
            .say(", water targets ")
            .count(total(ASKS + 2))
            .say(", read Maps ")
            .count(total(ASKS + 4))
            .say("; premises: rows at another pitch than the console's ")
            .count(all_cases(PITCH_MISMATCH_FOR))
            .say(" (of read-Mapped textures ")
            .count(total(PITCH_MISMATCH_FOR + read_map))
            .say("), more than one subresource ")
            .count(all_cases(SEVERAL_PARTS_FOR))
            .say(" (of read-Mapped textures ")
            .count(total(SEVERAL_PARTS_FOR + read_map))
            .say("), an item's pitch the host cannot write ")
            .count(total(ITEM_PITCH_REFUSED))
            .finish()
    );

    let ran = w.grown[COPIES_RAN];
    let mean_wait = if ran > 0 {
        w.grown[RUN_WAIT_FRAMES] as f64 / ran as f64
    } else {
        0.0
    };
    tracing::debug!(
        "{}",
        Line::new("  readback buffers' copies per frame: region maps ")
            .real(rate(COPIES_FOR), 1)
            .say(" (")
            .real(mb(COPY_BYTES_FOR), 2)
            .say(" MB), query targets ")
            .real(rate(COPIES_FOR + 1), 1)
            .say(" (")
            .real(mb(COPY_BYTES_FOR + 1), 2)
            .say(" MB), water set targets ")
            .real(rate(COPIES_FOR + 2), 1)
            .say(" (")
            .real(mb(COPY_BYTES_FOR + 2), 2)
            .say(" MB), read-Mapped textures ")
            .real(rate(COPIES_FOR + read_map), 1)
            .say(" (")
            .real(mb(COPY_BYTES_FOR + read_map), 3)
            .say(" MB), item blocks in the title's lists ")
            .real(rate(COPIES_FOR + item), 2)
            .say(" (")
            .real(mb(COPY_BYTES_FOR + item), 2)
            .say(" MB); of them first copies at an ask ")
            .real(rate(OWED_COPIES), 2)
            .say("; not recorded (no list behind) ")
            .real(rate(COPIES_UNRECORDED), 2)
            .say("; run ")
            .real(rate(COPIES_RAN), 1)
            .say(", frames from send to run mean ")
            .real(mean_wait, 2)
            .say(" (most since the start ")
            .count(total(RUN_WAIT_MOST))
            .say("); items given a block since the start ")
            .count(total(ITEM_SHELVES))
            .say(", their copies ")
            .count(total(ITEM_COPIES))
            .say(", not recorded ")
            .count(total(ITEM_COPIES_MISSED))
            .say(", freed ")
            .count(total(ITEM_SHELVES_FREED))
            .finish()
    );

    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    // The check's per-case figures in the order region maps, water set
    // targets, query targets, read-Mapped textures, joined by " / ".
    const ORDER: [usize; 4] = [0, 2, 1, 4];
    let rates = |line: Line, block: usize| {
        ORDER.iter().enumerate().fold(line, |line, (i, case)| {
            let line = if i == 0 { line } else { line.say(" / ") };
            line.real(rate(block + case), 2)
        })
    };
    let totals = |line: Line, block: usize| {
        ORDER.iter().enumerate().fold(line, |line, (i, case)| {
            let line = if i == 0 { line } else { line.say(" / ") };
            line.count(total(block + case))
        })
    };
    let line = Line::new(
        "  readback buffers' reads checked per frame (the water samplers, the query step and the ",
    )
    .say("read Maps; once a frame per buffer): region maps ")
    .real(rate(READS_FOR), 1)
    .say(", water set targets ")
    .real(rate(READS_FOR + 2), 1)
    .say(", query targets ")
    .real(rate(READS_FOR + 1), 1)
    .say(", read-Mapped textures ")
    .real(rate(READS_FOR + read_map), 1)
    .say("; of them before any copy had run ");
    let line =
        rates(line, READS_EARLY_FOR).say(", with a copy sent two frames ago or more not yet run ");
    let line = rates(line, READS_LATE_FOR)
        .say("; reads at no buffer ")
        .real(rate(READS_ELSEWHERE), 2)
        .say("; since the start before any copy ");
    let line = totals(line, READS_EARLY_FOR).say(", with a late copy ");
    tracing::debug!("{}", totals(line, READS_LATE_FOR).finish());
}
