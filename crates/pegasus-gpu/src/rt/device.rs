//! The host side made once: the device's ray tracing interface, the layer's passes, the empty
//! top level, the counters buffer and the positions' pool.
//!
//! It is made at the first builder call (a hook, the prebuild or the structure memory detour),
//! where no lock of this module is held, and only when the builder is hooked and the device has
//! ray tracing tier 1.1 (inline queries and the tier 1.1 vertex formats). Without it every hook
//! falls back to the title's own path.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use pegasus_shader::emit::sites;

use super::compute::{
    COPY, COPY_LAYOUT, ComputePass, DECODE, DECODE_LAYOUT, INSTANCES, INSTANCES_HASH_DXIL,
    INSTANCES_HASH_LAYOUT, INSTANCES_LAYOUT, POSITIONS, TRIANGLES, TRIANGLES_LAYOUT, make_pass,
    make_pass_bytecode,
};
use super::inputs::host_inputs;
use super::pool::{Pool, pool_book};
use super::tallies::{Counted, TIER};
use crate::host::Host;
use crate::sparse::{self, Purpose, Reserved};

/// The pool's size when `PEGASUS_RT_POSITIONS_MB` does not set one.
const DEFAULT_POOL_MB: u64 = 512;
/// Expanded sparse-reserved virtual positions pool under High-VRAM Resident Mode (mapped in
/// 1 MiB tiles on demand so unused virtual space costs zero physical VRAM) to accommodate
/// parked static BLASes in `BlasVault`.
const RESIDENT_POOL_MB: u64 = 1536;

/// The pool's size: `PEGASUS_RT_POSITIONS_MB` (1 to 4095, since a pool offset is a dword),
/// `RESIDENT_POOL_MB` when High-VRAM Resident Mode is requested on `>= 20 GiB` GPUs, or
/// [`DEFAULT_POOL_MB`].
fn pool_size() -> u64 {
    let asked = pegasus_core::env::var("PEGASUS_RT_POSITIONS_MB")
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok());
    let megabytes = match asked {
        Some(mb @ 1..=4095) => mb,
        _ => {
            let high_vram = crate::resident::is_requested()
                && crate::host::host_if_made()
                    .is_some_and(|h| h.card_memory_bytes() >= crate::resident::MIN_DEDICATED_BYTES);
            if high_vram {
                RESIDENT_POOL_MB
            } else {
                DEFAULT_POOL_MB
            }
        }
    };
    megabytes << 20
}

/// Mapping step of a reserved pool: ranges are taken lowest first, so a chunk of several
/// tiles mostly serves neighbours and is mapped in one go.
const POOL_CHUNK: u64 = 1024 * 1024;

/// Mapping step of a reserved block of the title's structure memory: one 64 KiB tile.
pub(super) const BLOCK_CHUNK: u64 = 64 << 10;

/// Root UAV `u<SLOT_POOL> space1` of a replacement that declares positions: the pool, read only.
pub(crate) const SLOT_POOL: u8 = u8::MAX - 1;
/// Root UAV `u<SLOT_INSTANCES + k> space1`: the instance array of the top level bound at
/// `t<SLOT_RTAS + k>`, read only.
pub(crate) const SLOT_INSTANCES: u8 = sites::SLOT_RTAS;

/// Which structure view `k` root UAV `slot` carries the instance array of.
pub(crate) fn instances_view(uav_slot: u8) -> Option<usize> {
    let k = uav_slot
        .checked_sub(SLOT_INSTANCES)
        .filter(|&k| k < sites::RTAS_VIEWS)?;
    Some(usize::from(k))
}

/// Whether root UAV `slot` carries positions: the pool or an instance array.
pub(crate) fn is_positions_slot(root_slot: u8) -> bool {
    match root_slot {
        SLOT_POOL => true,
        other => instances_view(other).is_some(),
    }
}

/// Dwords the translated sites use at the start of the counters buffer: their counters, the
/// instance misses, then the committed hits' samples.
const SITE_DWORDS: u32 = sites::SAMPLES_AT + sites::SAMPLES;

/// Where a replacement that reads positions writes its 16 counters (`RT_COUNTS_AT` in its
/// sources, byte 34000): per block b (0..4) at 3b the lanes at the position test, lanes with
/// positions, normals of length zero; at 12 the lanes at the facing test, 13 those passing it.
/// The dwords between the sites' and these are unused.
pub(crate) const POSITION_COUNTS_AT: u32 = 8500;
const POSITION_COUNTERS: u32 = 16;
const _: () = assert!(SITE_DWORDS <= POSITION_COUNTS_AT);

/// Size of the counters buffer in dwords.
pub(super) const COUNTS_DWORDS: u32 = POSITION_COUNTS_AT + POSITION_COUNTERS;

/// A buffer and its card address.
pub(super) struct Placed {
    pub(super) resource: ID3D12Resource,
    pub(super) gpu: u64,
}

impl Placed {
    fn of(resource: ID3D12Resource) -> Placed {
        // SAFETY: a live buffer.
        Placed {
            gpu: unsafe { resource.GetGPUVirtualAddress() },
            resource,
        }
    }
}

/// The positions' pool and the passes that write it.
pub(super) struct Copies {
    /// Unordered access for good: lists on both queues write and read it and none knows what
    /// state another left it in. Held for the process.
    pub(super) pool: Placed,
    pub(super) triangles: ComputePass,
    pub(super) copy: ComputePass,
    /// The instance pass (FXC `cs_5_1` binary-search fallback), which writes the instance arrays too.
    pub(super) instances: ComputePass,
    /// Wave-size-agnostic SM 6.6 open-addressed L2 hash-table instance pass (`None` if driver < SM 6.6).
    pub(super) instances_hash: Option<ComputePass>,
}

/// Everything made once for host ray tracing.
pub(super) struct Setup {
    pub(super) device: ID3D12Device5,
    pub(super) decode: ComputePass,
    pub(super) positions: ComputePass,
    /// A top level with no instances, built and run at start-up: fallback ONLY for null
    /// or unmapped structure views (never substituted for a live title TLAS block).
    pub(super) empty: Placed,
    /// Scratch buffer kept alive for on-demand 0-instance TLAS initialization when a
    /// command list executes against a live title TLAS block before its first GPU build.
    pub(super) empty_scratch: Placed,
    /// The counters buffer ([`COUNTS_DWORDS`]), shared memory written by shaders.
    pub(super) counts: Placed,
    /// The counters buffer's persistent mapping, read by the report.
    #[cfg(feature = "diagnostics")]
    pub(super) counts_map: usize,
    pub(super) copies: Copies,
    /// Dual-heap SM 6.6 DXR 1.2 Opacity Micromap & Tier-0 `FORCE_OPAQUE` compute baker
    /// (`None` on drivers below SM 6.6).
    pub(super) omm_baker: Option<super::omm::OmmBaker>,
    /// Persistent 16 MiB lock-free UAV scratch ring for OMM BLAS builds/refits (`0` per-frame
    /// `CreatePlacedResource` allocations on the recording thread).
    pub(super) omm_scratch_ring: Option<super::omm::ScratchRing>,
}

// SAFETY: D3D12 interfaces are free-threaded; the mapping is only read.
unsafe impl Send for Setup {}
// SAFETY: as above.
unsafe impl Sync for Setup {}

static SETUP: OnceLock<Option<Setup>> = OnceLock::new();
static USER_DISABLED: AtomicBool = AtomicBool::new(false);

fn parse_bool_token(raw: &str) -> Option<bool> {
    let t = raw.trim();
    if t == "1"
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("yes")
    {
        Some(true)
    } else if t == "0"
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        None
    }
}

/// Pure env evaluation for opt-in ray-tracing disable (`PEGASUS_DISABLE_RT` / `PEGASUS_RAY_TRACING`).
/// Returns `Some(true)` to disable RT, `Some(false)` to keep RT enabled, or `None` to defer to `settings.ini`.
pub(super) fn parse_disable_rt_env(
    disable_rt_raw: Option<&str>,
    ray_tracing_raw: Option<&str>,
) -> Option<bool> {
    if let Some(val) = disable_rt_raw.and_then(parse_bool_token) {
        return Some(val);
    }
    if let Some(val) = ray_tracing_raw.and_then(parse_bool_token) {
        return Some(!val);
    }
    None
}

/// Records the user's `ray_tracing = off` preference from `settings.ini` / F1 Settings Menu.
/// Takes effect before the first BVH/RT device setup (relaunch required once initialized).
pub fn set_user_disabled(disabled: bool) {
    USER_DISABLED.store(disabled, Ordering::Relaxed);
}

/// Returns `true` when host ray tracing has been explicitly disabled by `PEGASUS_DISABLE_RT=1`,
/// `PEGASUS_RAY_TRACING=off`, or `settings.ini` (`ray_tracing = off`). Defaults to `false`.
pub fn is_user_disabled() -> bool {
    let disable_env = pegasus_core::env::var("PEGASUS_DISABLE_RT").ok();
    let enable_env = pegasus_core::env::var("PEGASUS_RAY_TRACING").ok();
    if let Some(override_disabled) =
        parse_disable_rt_env(disable_env.as_deref(), enable_env.as_deref())
    {
        return override_disabled;
    }
    USER_DISABLED.load(Ordering::Relaxed)
}

/// Human-readable status summary for the F1 Settings Menu `ray_tracing` toggle.
pub fn user_status_text() -> String {
    let (active, tier) = status_info();
    let user_off = is_user_disabled();
    if active {
        let tier_label = if tier >= 10 {
            format!("DXR {}.{}", tier / 10, tier % 10)
        } else {
            "DXR".to_owned()
        };
        if user_off {
            format!("Active ({tier_label}); relaunch to disable.")
        } else {
            format!("Active ({tier_label}).")
        }
    } else if user_off {
        "Disabled by user (relaunch to re-enable).".to_owned()
    } else if SETUP.get().is_some() {
        if tier < D3D12_RAYTRACING_TIER_1_1.0 as u64 {
            "Unavailable (GPU below DXR Tier 1.1).".to_owned()
        } else {
            "Off for this session (relaunch to enable).".to_owned()
        }
    } else {
        "Armed (console default: on).".to_owned()
    }
}

/// [`Setup`], making it on the first call; `None` without the builder hooks or below tier 1.1.
pub(super) fn ready() -> Option<&'static Setup> {
    let once = || {
        let attempt = set_up();
        if attempt.is_none() {
            tracing::warn!(
                "host ray tracing: off; the title's build, rehydrate and copy calls make no structures and \
                 dispatches of programs translated with ray queries are dropped"
            );
        }
        attempt
    };
    crate::bvh::hooked()
        .then(|| SETUP.get_or_init(once).as_ref())
        .flatten()
}

/// [`Setup`] if it was made already; never makes it.
pub(super) fn made() -> Option<&'static Setup> {
    SETUP.get()?.as_ref()
}

/// Whether host ray tracing runs, and the device's tier (`12` for 1.2).
pub(crate) fn status_info() -> (bool, u64) {
    (
        made().is_some(),
        TIER.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Full RT readiness snapshot for downstream feature gates (e.g. `rt::solarius`):
/// `(rt_live, user_disabled, setup_attempted, tier)`.
pub(super) fn status_probe() -> (bool, bool, bool, u64) {
    (
        made().is_some(),
        is_user_disabled(),
        SETUP.get().is_some(),
        TIER.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// The pool's card address ([`SLOT_POOL`]); `None` before [`Setup`].
#[rustfmt::skip]
pub(crate) fn pool() -> Option<u64> { made().map(|setup| setup.copies.pool.gpu) }

/// The card address of the sites' counters (`sites::SLOT_RT_COUNTS`).
#[rustfmt::skip]
pub(crate) fn counters() -> Option<u64> { made().map(|setup| setup.counts.gpu) }

/// The device's ray tracing tier, as D3D12 numbers it (0 if the query fails).
fn raytracing_tier(host: &Host) -> i32 {
    const FEATURE_OPTIONS5: D3D12_FEATURE = D3D12_FEATURE_D3D12_OPTIONS5;
    let mut options5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a feature query into a structure of exactly the size given.
    let answered = unsafe {
        host.device.CheckFeatureSupport(
            FEATURE_OPTIONS5,
            (&raw mut options5).cast(),
            size_of_val(&options5) as u32,
        )
    };
    answered.map_or(0, |()| options5.RaytracingTier.0)
}

fn set_up() -> Option<Setup> {
    const NEEDED_TIER: i32 = D3D12_RAYTRACING_TIER_1_1.0;
    let _zone = pegasus_tracy::zone!("ray tracing: one-time set-up");
    let host = crate::host::host()?;
    let tier = raytracing_tier(host);
    TIER.store(tier as u64, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        tier = format_args!("{}.{}", tier / 10, tier % 10),
        "host ray tracing: device ray tracing tier"
    );
    if tier < NEEDED_TIER {
        tracing::warn!(
            "host ray tracing: needs tier 1.1 (inline ray queries and the tier 1.1 vertex formats)"
        );
        return None;
    }
    if is_user_disabled() {
        tracing::info!(
            "host ray tracing: disabled by user setting (ray_tracing=off / PEGASUS_DISABLE_RT=1); \
             skipping DXR structure builds and ray-query dispatches"
        );
        return None;
    }
    let device: ID3D12Device5 = host.device.cast().ok()?;
    let decode_pass = make_pass(&host.device, "packed indices", DECODE, DECODE_LAYOUT)?;
    let device_base = &host.device;
    let positions_pass = make_pass(device_base, "quantised positions", POSITIONS, DECODE_LAYOUT)?;
    let pool_bytes = pool_size();
    let Some(copies) = make_copies(&host.device, pool_bytes) else {
        tracing::warn!(
            mb = pool_bytes >> 20,
            "host ray tracing: no positions' pool or its passes (size: PEGASUS_RT_POSITIONS_MB)"
        );
        return None;
    };
    tracing::info!(
        mb = pool_bytes >> 20,
        "host ray tracing: on; triangle positions are copied into a pool"
    );
    let counts_bytes = u64::from(COUNTS_DWORDS) * 4;
    let (counts, mapping) =
        host.shared_buffer(crate::hostmem::HostPool::RayTracing, counts_bytes)?;
    crate::host::name(&counts, || "host ray tracing: site counters".into());
    // SAFETY: the mapping covers the whole buffer.
    unsafe { mapping.write_bytes(0, counts_bytes as usize) };
    #[cfg(not(feature = "diagnostics"))]
    let _ = mapping;
    let (empty, empty_scratch) = empty_top_level(host, &device)?;
    let omm_pol = super::omm::active_policy();
    let omm_baker = (omm_pol.omm_enabled || omm_pol.force_opaque_enabled)
        .then(|| super::omm::OmmBaker::create(&host.device))
        .flatten();
    // Always allocate the lock-free scratch ring on Tier 1.1+ devices so both DXR 1.2 OMM
    // refits and Phase 3D RT BLAS super-batches get disjoint zero-allocation GPU scratch.
    let omm_scratch_ring = super::omm::ScratchRing::new_for_vram(host.card_memory_bytes());
    tracing::info!(
        omm_baker = omm_baker.is_some(),
        omm_enabled = omm_pol.omm_enabled && omm_baker.is_some(),
        force_opaque = omm_pol.force_opaque_enabled && omm_baker.is_some(),
        subdiv = omm_pol.subdiv_level,
        budget_mb = omm_pol.budget_bytes >> 20,
        scratch_ring_mb = omm_scratch_ring.as_ref().map_or(0, |r| r.size >> 20),
        scratch_max_slice_mb = omm_scratch_ring
            .as_ref()
            .map_or(0, |r| r.max_single_alloc >> 20),
        "host ray tracing: DXR 1.2 OMM & Tier-0 FORCE_OPAQUE capabilities"
    );
    Some(Setup {
        device,
        decode: decode_pass,
        positions: positions_pass,
        empty,
        empty_scratch,
        counts: Placed::of(counts),
        #[cfg(feature = "diagnostics")]
        counts_map: mapping as usize,
        copies,
        omm_baker,
        omm_scratch_ring,
    })
}

/// The pool, a reserved buffer mapped where its ranges lie (a run then pays only for what its
/// triangles use, and offsets never move), or one made whole where a reserved buffer cannot be
/// made; and the passes that write it.
fn make_copies(device: &ID3D12Device, bytes: u64) -> Option<Copies> {
    const NAME: &str = "ray tracing positions' pool";
    let triangles_pass = make_pass(device, "triangle positions", TRIANGLES, TRIANGLES_LAYOUT)?;
    let copy = make_pass(device, "copies of positions", COPY, COPY_LAYOUT)?;
    let instances = make_pass(
        device,
        "instances with their copies",
        INSTANCES,
        INSTANCES_LAYOUT,
    )?;
    let instances_hash = if crate::agility12::max_shader_model() >= 0x66 {
        make_pass_bytecode(
            device,
            "instances hash sm66",
            INSTANCES_HASH_DXIL,
            INSTANCES_HASH_LAYOUT,
        )
    } else {
        None
    };
    tracing::info!(
        sm66_hash_instances =
            instances_hash.is_some() && crate::perf_flags::opt_rt_hash_instances(),
        sm610_tri_pos = crate::agility12::supports_sm_6_10_triangle_positions(),
        blas_vault = crate::perf_flags::opt_rt_blas_vault(),
        refit_stride = crate::perf_flags::rt_refit_stride(),
        "host ray tracing: Pipeline 3.0 capabilities"
    );
    let reserved = Reserved::make(
        bytes,
        POOL_CHUNK,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        Purpose::Positions,
    );
    let resource = if let Some(buffer) = &reserved {
        crate::host::note_buffer(NAME, buffer.buffer(), bytes);
        buffer.buffer().clone()
    } else {
        sparse::whole(Purpose::Positions);
        buffer(bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NAME)?
    };
    crate::host::name(&resource, || "host ray tracing: the positions' pool".into());
    *pool_book() = Some(Pool::new(bytes, reserved));
    Some(Copies {
        pool: Placed::of(resource),
        triangles: triangles_pass,
        copy,
        instances,
        instances_hash,
    })
}

/// A top level of no instances, built on a list of ours that is submitted at once.
const AS_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;

fn empty_top_level(host: &'static Host, device: &ID3D12Device5) -> Option<(Placed, Placed)> {
    let no_instances = host_inputs(true, 0, 0, &[], 0);
    let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: inputs with no descriptions to read.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&no_instances, &mut sizes) };
    let result_bytes = sizes.ResultDataMaxSizeInBytes.max(256);
    let top_level = buffer(result_bytes, AS_STATE, "ray tracing empty top level")?;
    let scratch = buffer(
        sizes.ScratchDataSizeInBytes.max(256),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "ray tracing scratch",
    )?;
    crate::host::name(&top_level, || {
        "host ray tracing: the empty top level".into()
    });
    crate::host::name(&scratch, || {
        "host ray tracing: empty top level scratch".into()
    });
    let recording = host.new_list().ok()?;
    let builder: ID3D12GraphicsCommandList4 = recording.d3d_list().cast().ok()?;
    // SAFETY: an open list of ours; both buffers outlive its execution (the scratch is kept by
    // the list and by `Setup`, the structure by the caller).
    unsafe {
        let (into, scratch_at) = (
            top_level.GetGPUVirtualAddress(),
            scratch.GetGPUVirtualAddress(),
        );
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: into,
            ScratchAccelerationStructureData: scratch_at,
            Inputs: no_instances,
            ..Default::default()
        };
        builder.BuildRaytracingAccelerationStructure(&build, None);
    }
    recording.keep(&scratch);
    recording.close();
    host.execute(&[&recording]);
    Some((Placed::of(top_level), Placed::of(scratch)))
}

/// A card buffer shaders may write, of at least `size` bytes, starting in `state`; `what` names
/// it in `crate::host::note_buffer`'s log. Counted as ray tracing memory (`crate::hostmem`).
///
/// It is a piece of one of the layer's heaps (`crate::heaps`) where one is free, else a
/// committed buffer of its own.
#[track_caller]
pub(super) fn buffer(
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
    what: &'static str,
) -> Option<ID3D12Resource> {
    use crate::heaps::HeapKind;
    use crate::hostmem::HostPool as Memory;
    let host = crate::host::host()?;
    let device = &host.device;
    let width = bytes.max(256).next_multiple_of(256);
    match crate::heaps::placed_buffer(
        device,
        HeapKind::CardMemory,
        Memory::RayTracing,
        width,
        state,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        Some(from_heap) => {
            crate::host::note_buffer(what, &from_heap, bytes);
            return Some(from_heap);
        }
        None => crate::made::at(what, bytes),
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Width: width,
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut committed: Option<ID3D12Resource> = None;
    // SAFETY: a plain buffer description; the out pointer is ours.
    let result = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut committed,
        )
    };
    if let Err(error) = result {
        Counted::OutOfMemory.note();
        tracing::warn!(%error, size = bytes, "host ray tracing: no buffer could be made");
        return None;
    }
    let committed = committed?;
    crate::hostmem::committed(Memory::RayTracing, &heap, &committed);
    crate::host::note_buffer(what, &committed, bytes);
    Some(committed)
}
