//! Host D3D12 pipeline construction combining translated shaders, root
//! signatures (`root`), subobject streams (`stream`), disk PSO blob caching
//! (`blobs`), SEH driver-compiler guarding (`seh_guard`), `space2` promoted
//! descriptor plans + precompiled baseline fallbacks, and Phase 4
//! `MegaIndirect` opaque draw metadata classification.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated, blobs};
use crate::host::{Host, host};
use crate::native_desc::telemetry::ShardedCounters;

mod root;
mod stream;

/// Reference-counted COM pipeline object shared across host pipeline wrappers that
/// map to the same `(device, blob_key)` (for example, 4 dynamic depth-bias cascade
/// variants sharing one compiled `ID3D12PipelineState`), paired with a one-shot atomic
/// latch for the NVIDIA first-bind serialization guard.
pub(crate) struct SharedPso {
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) bound_once: AtomicBool,
}

impl SharedPso {
    pub(crate) fn new(pso: ID3D12PipelineState) -> Arc<Self> {
        Arc::new(Self {
            pso,
            bound_once: AtomicBool::new(false),
        })
    }
}

type SharedCacheKey = (usize, String);
type SharedCacheWaiter<T> = Arc<(Mutex<Option<Option<Arc<T>>>>, Condvar)>;

struct SharedObjectCache<T> {
    live: HashMap<SharedCacheKey, Weak<T>>,
    inflight: HashMap<SharedCacheKey, SharedCacheWaiter<T>>,
}

impl<T> Default for SharedObjectCache<T> {
    fn default() -> Self {
        Self {
            live: HashMap::new(),
            inflight: HashMap::new(),
        }
    }
}

enum CacheSlot<T> {
    Hit(Arc<T>),
    Wait(SharedCacheWaiter<T>),
    Build(SharedCacheWaiter<T>),
}

impl<T> SharedObjectCache<T> {
    fn probe_or_claim(&mut self, key: SharedCacheKey) -> CacheSlot<T> {
        if let Some(weak) = self.live.get(&key) {
            if let Some(strong) = weak.upgrade() {
                return CacheSlot::Hit(strong);
            }
            self.live.remove(&key);
        }
        if let Some(waiter) = self.inflight.get(&key) {
            return CacheSlot::Wait(Arc::clone(waiter));
        }
        let waiter = Arc::new((Mutex::new(None), Condvar::new()));
        self.inflight.insert(key, Arc::clone(&waiter));
        CacheSlot::Build(waiter)
    }

    fn finish_build(&mut self, key: SharedCacheKey, built: Option<Arc<T>>) {
        let waiter = self.inflight.remove(&key);
        if let Some(ref strong) = built {
            if self.live.len() >= 16_384 {
                self.live.retain(|_, w| w.strong_count() > 0);
            }
            self.live.insert(key, Arc::downgrade(strong));
        }
        if let Some(w) = waiter {
            let mut guard = w.0.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(built);
            w.1.notify_all();
        }
    }
}

fn cache_get_or_create<T, E>(
    table: &Mutex<Option<SharedObjectCache<T>>>,
    device_raw: usize,
    blob_key: &str,
    on_shared_hit: impl Fn(),
    mut create: impl FnMut() -> Result<T, E>,
) -> Result<Arc<T>, E> {
    loop {
        let key = (device_raw, blob_key.to_owned());
        let slot = {
            let mut guard = table.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .get_or_insert_with(SharedObjectCache::default)
                .probe_or_claim(key.clone())
        };
        match slot {
            CacheSlot::Hit(shared) => {
                on_shared_hit();
                return Ok(shared);
            }
            CacheSlot::Wait(waiter) => {
                let mut guard = waiter.0.lock().unwrap_or_else(|e| e.into_inner());
                while guard.is_none() {
                    guard = waiter.1.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                if let Some(Some(shared)) = guard.as_ref() {
                    on_shared_hit();
                    return Ok(Arc::clone(shared));
                }
                // Peer failed or warm-skipped; loop and attempt creation on our own thread.
            }
            CacheSlot::Build(_waiter) => {
                struct PanicCleanup<'a, T> {
                    table: &'a Mutex<Option<SharedObjectCache<T>>>,
                    key: Option<SharedCacheKey>,
                }
                impl<T> Drop for PanicCleanup<'_, T> {
                    fn drop(&mut self) {
                        if let Some(key) = self.key.take() {
                            let mut guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(cache) = guard.as_mut() {
                                cache.finish_build(key, None);
                            }
                        }
                    }
                }
                let mut cleanup = PanicCleanup {
                    table,
                    key: Some(key.clone()),
                };
                let outcome = create();
                cleanup.key = None;
                match outcome {
                    Ok(val) => {
                        let shared = Arc::new(val);
                        let mut guard = table.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(cache) = guard.as_mut() {
                            cache.finish_build(key, Some(Arc::clone(&shared)));
                        }
                        return Ok(shared);
                    }
                    Err(err) => {
                        let mut guard = table.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(cache) = guard.as_mut() {
                            cache.finish_build(key, None);
                        }
                        return Err(err);
                    }
                }
            }
        }
    }
}

static SHARED_PSOS: Mutex<Option<SharedObjectCache<SharedPso>>> = Mutex::new(None);
static SHARED_PSO_HITS: AtomicU64 = AtomicU64::new(0);

fn get_or_create_shared_pso(
    device: &ID3D12Device,
    blob_key: &str,
    mut create: impl FnMut() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<Arc<SharedPso>> {
    cache_get_or_create(
        &SHARED_PSOS,
        device.as_raw() as usize,
        blob_key,
        || {
            SHARED_PSO_HITS.fetch_add(1, Ordering::Relaxed);
            blobs::note_shared_pso_hit(blob_key);
        },
        || {
            create().map(|pso| SharedPso {
                pso,
                bound_once: AtomicBool::new(false),
            })
        },
    )
}

/// Number of COM PSO constructions avoided via [`SHARED_PSOS`] deduplication.
#[inline]
pub(crate) fn shared_pso_hits() -> u64 {
    SHARED_PSO_HITS.load(Ordering::Relaxed)
}

const FIRST_BIND_SHARDS: usize = 64;
static FIRST_BIND_LOCKS: [Mutex<()>; FIRST_BIND_SHARDS] =
    [const { Mutex::new(()) }; FIRST_BIND_SHARDS];
static FIRST_BIND_GUARDED_TOTAL: AtomicU64 = AtomicU64::new(0);

#[inline]
fn is_nvidia_first_bind_host() -> bool {
    static IS_NV: OnceLock<bool> = OnceLock::new();
    if let Some(&cached) = IS_NV.get() {
        return cached;
    }
    if let Some(h) = crate::host::host_if_made() {
        return *IS_NV.get_or_init(|| h.is_nvidia());
    }
    false
}

/// Maps a COM `ID3D12PipelineState` pointer into one of 64 first-bind serialization shards.
#[inline]
pub(crate) fn first_bind_shard_index(pso_raw: usize) -> usize {
    ((pso_raw >> 4) ^ (pso_raw >> 12)) & (FIRST_BIND_SHARDS - 1)
}

/// Serializes the very first `SetPipelineState` on each COM PSO on NVIDIA adapters so
/// concurrent recording workers cannot race driver-internal lazy pipeline finalization.
/// Every subsequent bind takes a single lock-free `Acquire` load (plain `mov` on x86-64).
#[inline]
pub(crate) fn run_first_bind_guarded<R>(
    enabled: bool,
    pso_raw: usize,
    bound_once: Option<&AtomicBool>,
    bind: impl FnOnce() -> R,
) -> R {
    if !enabled {
        return bind();
    }
    let Some(flag) = bound_once else {
        return bind();
    };
    if flag.load(Ordering::Acquire) {
        return bind();
    }
    let guard = FIRST_BIND_LOCKS[first_bind_shard_index(pso_raw)]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if flag.load(Ordering::Acquire) {
        drop(guard);
        return bind();
    }
    let out = bind();
    flag.store(true, Ordering::Release);
    FIRST_BIND_GUARDED_TOTAL.fetch_add(1, Ordering::Relaxed);
    drop(guard);
    out
}

/// Host-aware wrapper around [`run_first_bind_guarded`], active strictly on NVIDIA adapters.
#[inline]
pub(crate) fn guard_first_bind<R>(
    pso: &ID3D12PipelineState,
    bound_once: Option<&AtomicBool>,
    bind: impl FnOnce() -> R,
) -> R {
    run_first_bind_guarded(
        is_nvidia_first_bind_host(),
        pso.as_raw() as usize,
        bound_once,
        bind,
    )
}

/// Owned snapshot of graphics subobjects decoded from a console pipeline stream.
/// Omitted subobjects inherit canonical D3D12 defaults.
pub(crate) struct TitleGraphics {
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    sample_mask: u32,
    depth_bounds: bool,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    blend: D3D12_BLEND_DESC,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    /// Input element descriptors whose `SemanticName` pointers borrow `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
}

// SAFETY: `inputs` borrows immutable heap buffers owned by `names`; read-only after creation.
unsafe impl Send for TitleGraphics {}
// SAFETY: Shared read-only after creation.
unsafe impl Sync for TitleGraphics {}

impl Default for TitleGraphics {
    fn default() -> Self {
        let rt_blend = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };

        let stencil_nop = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };

        let depth = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS,
            StencilReadMask: u8::MAX,
            StencilWriteMask: u8::MAX,
            FrontFace: stencil_nop,
            BackFace: stencil_nop,
            ..Default::default()
        };

        let rasterizer = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_BACK,
            DepthClipEnable: true.into(),
            ..Default::default()
        };

        let blend = D3D12_BLEND_DESC {
            RenderTarget: [rt_blend; 8],
            ..Default::default()
        };

        let mut g = Self {
            blend,
            rasterizer,
            depth,
            sample_mask: u32::MAX,
            depth_bounds: false,
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            inputs: Vec::new(),
            names: Vec::new(),
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC::default(),
        };
        g.samples.Count = 1;
        g
    }
}

/// Returns `true` for integer render target DXGI formats that forbid D3D12 blending.
fn integer_format(fmt: DXGI_FORMAT) -> bool {
    // Unsigned integer formats (8, 16, 32, 10-10-10-2 bpc) and signed integer formats (8, 16, 32 bpc).
    const UINT_RT_FORMATS: [DXGI_FORMAT; 11] = [
        DXGI_FORMAT_R8_UINT,
        DXGI_FORMAT_R8G8_UINT,
        DXGI_FORMAT_R8G8B8A8_UINT,
        DXGI_FORMAT_R10G10B10A2_UINT,
        DXGI_FORMAT_R16_UINT,
        DXGI_FORMAT_R16G16_UINT,
        DXGI_FORMAT_R16G16B16A16_UINT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R32G32_UINT,
        DXGI_FORMAT_R32G32B32_UINT,
        DXGI_FORMAT_R32G32B32A32_UINT,
    ];
    const SINT_RT_FORMATS: [DXGI_FORMAT; 10] = [
        DXGI_FORMAT_R8_SINT,
        DXGI_FORMAT_R8G8_SINT,
        DXGI_FORMAT_R8G8B8A8_SINT,
        DXGI_FORMAT_R16_SINT,
        DXGI_FORMAT_R16G16_SINT,
        DXGI_FORMAT_R16G16B16A16_SINT,
        DXGI_FORMAT_R32_SINT,
        DXGI_FORMAT_R32G32_SINT,
        DXGI_FORMAT_R32G32B32_SINT,
        DXGI_FORMAT_R32G32B32A32_SINT,
    ];
    UINT_RT_FORMATS.contains(&fmt) || SINT_RT_FORMATS.contains(&fmt)
}

/// Strips color blending from integer render target slots (ignored on console,
/// rejected with `E_INVALIDARG` on host D3D12 / vkd3d-proton).
fn host_blend(src: &D3D12_BLEND_DESC, formats: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let rt_count = (formats.NumRenderTargets as usize).min(8);
    let uniform = !src.IndependentBlendEnable.as_bool();
    let needs_patch = (0..rt_count).any(|i| {
        let slot = if uniform { 0 } else { i };
        integer_format(formats.RTFormats[i]) && src.RenderTarget[slot].BlendEnable.as_bool()
    });
    let mut out = *src;
    if needs_patch {
        if uniform {
            out.IndependentBlendEnable = true.into();
            out.RenderTarget = [src.RenderTarget[0]; 8];
        }
        for i in 0..rt_count {
            if integer_format(formats.RTFormats[i]) {
                out.RenderTarget[i].BlendEnable = false.into();
            }
        }
    }
    out
}

#[inline]
fn map_host_format(console_fmt: u32) -> DXGI_FORMAT {
    DXGI_FORMAT(crate::resource::pc_format(console_fmt) as i32)
}

const SUB_BLEND: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32;
const SUB_SAMPLE_MASK: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK.0 as u32;
const SUB_RASTERIZER: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0 as u32;
const SUB_DEPTH: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32;
const SUB_INPUT_LAYOUT: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32;
const SUB_STRIP_CUT: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE.0 as u32;
const SUB_TOPOLOGY: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0 as u32;
const SUB_TARGETS: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0 as u32;
const SUB_DEPTH_FMT: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0 as u32;
const SUB_SAMPLES: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0 as u32;
const SUB_DEPTH1: u32 = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32;

impl TitleGraphics {
    /// Decodes one graphics subobject from a title pipeline state stream.
    ///
    /// # Safety
    /// `raw_sub` must point to a complete subobject matching `sub_type`.
    pub(crate) unsafe fn read(&mut self, sub_type: u32, raw_sub: *const u8) -> bool {
        // SAFETY: Caller verified full subobject footprint for `sub_type`.
        unsafe {
            let body = raw_sub.add(4);
            match sub_type {
                SUB_BLEND => self.blend = body.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                SUB_SAMPLE_MASK => self.sample_mask = body.cast::<u32>().read_unaligned(),
                SUB_RASTERIZER => {
                    self.rasterizer = body.cast::<D3D12_RASTERIZER_DESC>().read_unaligned()
                }
                SUB_DEPTH => {
                    self.depth = body.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                SUB_DEPTH1 => {
                    let ext = body.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = ext.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: ext.DepthEnable,
                        DepthWriteMask: ext.DepthWriteMask,
                        DepthFunc: ext.DepthFunc,
                        StencilEnable: ext.StencilEnable,
                        StencilReadMask: ext.StencilReadMask,
                        StencilWriteMask: ext.StencilWriteMask,
                        FrontFace: ext.FrontFace,
                        BackFace: ext.BackFace,
                    };
                }
                SUB_INPUT_LAYOUT => {
                    let il_ptr = raw_sub.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>();
                    let il = il_ptr.read_unaligned();
                    if il.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elems =
                        std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize);
                    let mut names = Vec::with_capacity(elems.len());
                    let mut rows = Vec::with_capacity(elems.len());
                    for el in elems {
                        names.push(CStr::from_ptr(el.SemanticName.0.cast()).to_owned());
                        rows.push([
                            el.SemanticIndex,
                            el.Format.0 as u32,
                            el.InputSlot,
                            el.AlignedByteOffset,
                            el.InputSlotClass.0 as u32,
                            el.InstanceDataStepRate,
                        ]);
                    }
                    self.lay_out_inputs(names, rows);
                }
                SUB_STRIP_CUT => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(body.cast::<i32>().read_unaligned());
                }
                SUB_TOPOLOGY => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(body.cast::<i32>().read_unaligned());
                }
                SUB_TARGETS => {
                    let mut arr = body.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for rt in &mut arr.RTFormats {
                        let mapped =
                            crate::resource::target_format(crate::resource::pc_format(rt.0 as u32));
                        *rt = DXGI_FORMAT(mapped as i32);
                    }
                    self.targets = arr;
                }
                SUB_DEPTH_FMT => {
                    self.depth_format = map_host_format(body.cast::<u32>().read_unaligned());
                }
                SUB_SAMPLES => self.samples = body.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Populates `inputs` and owns `semantics` so `SemanticName` pointers stay valid.
    pub(crate) fn lay_out_inputs(
        &mut self,
        semantics: Vec<CString>,
        rows: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.inputs = semantics
            .iter()
            .zip(rows)
            .map(
                |(name, [sem_idx, fmt, slot, off, cls, step])| D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(name.as_ptr().cast()),
                    SemanticIndex: sem_idx,
                    Format: map_host_format(fmt),
                    InputSlot: slot,
                    AlignedByteOffset: off,
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION(cls as i32),
                    InstanceDataStepRate: step,
                },
            )
            .collect();
        self.names = semantics;
    }

    /// Canonical textual serialization of graphics state used in PSO disk keys.
    /// Format is pinned across runs by `creation_pins` and `pinned_tests`.
    pub(crate) fn describe(&self) -> String {
        self.describe_with_rasterizer(&self.rasterizer, false)
    }

    /// Returns the non-zero depth-bias triple `(DepthBias as f32, DepthBiasClamp, SlopeScaledDepthBias)`
    /// requested by the title rasterizer state, or `None` when all three are zero.
    #[inline]
    pub(crate) fn depth_bias_tuple(&self) -> Option<(f32, f32, f32)> {
        let bias = self.rasterizer.DepthBias;
        let clamp = self.rasterizer.DepthBiasClamp;
        let slope = self.rasterizer.SlopeScaledDepthBias;
        if bias != 0 || clamp != 0.0 || slope != 0.0 {
            Some((bias as f32, clamp, slope))
        } else {
            None
        }
    }

    /// Returns the rasterizer state to compile into the host PSO: zeroes the three depth-bias
    /// fields when `dynamic_bias` is active so bias is supplied at bind time via `RSSetDepthBias`.
    #[inline]
    pub(crate) fn rasterizer_for_host(&self, dynamic_bias: bool) -> D3D12_RASTERIZER_DESC {
        let mut rast = self.rasterizer;
        if dynamic_bias {
            rast.DepthBias = 0;
            rast.DepthBiasClamp = 0.0;
            rast.SlopeScaledDepthBias = 0.0;
        }
        rast
    }

    /// Host blob-key description of graphics state: identical to [`Self::describe`] unless
    /// `dynamic_bias && self.depth_bias_tuple().is_some()`, in which case the three bias
    /// fields are zeroed and `" dynamic-depth-bias"` is appended so all bias variants
    /// collapse onto one COM PSO, one `D3DSCache` entry, and one disk blob.
    pub(crate) fn describe_for_host(&self, dynamic_bias: bool) -> String {
        if dynamic_bias && self.depth_bias_tuple().is_some() {
            let rast = self.rasterizer_for_host(true);
            self.describe_with_rasterizer(&rast, true)
        } else {
            self.describe()
        }
    }

    fn describe_with_rasterizer(
        &self,
        rasterizer: &D3D12_RASTERIZER_DESC,
        dynamic_bias_tag: bool,
    ) -> String {
        let elem_strs: Vec<String> = self
            .names
            .iter()
            .zip(&self.inputs)
            .map(|(sem, el)| {
                format!(
                    "{sem:?} {} {} {} {} {} {}",
                    el.SemanticIndex,
                    el.Format.0,
                    el.InputSlot,
                    el.AlignedByteOffset,
                    el.InputSlotClass.0,
                    el.InstanceDataStepRate,
                )
            })
            .collect();
        let mut out = format!(
            "{:?} {} {:?} {:?}",
            self.blend, self.sample_mask, rasterizer, self.depth
        );
        if self.depth_bounds {
            out.push_str(" depth-bounds");
        }
        let _ = write!(
            out,
            " {elem_strs:?} {} {} {:?} {} {:?}",
            self.strip_cut.0, self.topology.0, self.targets, self.depth_format.0, self.samples
        );
        if dynamic_bias_tag {
            out.push_str(" dynamic-depth-bias");
        }
        out
    }

    #[inline]
    pub(crate) fn depth_format(&self) -> DXGI_FORMAT {
        self.depth_format
    }

    #[inline]
    pub(crate) fn samples(&self) -> DXGI_SAMPLE_DESC {
        self.samples
    }

    #[inline]
    pub(crate) fn rasterizer(&self) -> &D3D12_RASTERIZER_DESC {
        &self.rasterizer
    }

    #[inline]
    pub(crate) fn depth_stencil(&self) -> &D3D12_DEPTH_STENCIL_DESC {
        &self.depth
    }

    #[inline]
    pub(crate) fn depth_bounds(&self) -> bool {
        self.depth_bounds
    }

    #[inline]
    pub(crate) fn blend(&self) -> &D3D12_BLEND_DESC {
        &self.blend
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthBoundsTestEnable: self.depth_bounds.into(),
            DepthEnable: self.depth.DepthEnable,
            DepthWriteMask: self.depth.DepthWriteMask,
            DepthFunc: self.depth.DepthFunc,
            StencilEnable: self.depth.StencilEnable,
            StencilReadMask: self.depth.StencilReadMask,
            StencilWriteMask: self.depth.StencilWriteMask,
            FrontFace: self.depth.FrontFace,
            BackFace: self.depth.BackFace,
        }
    }

    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0u32, |mask, el| mask | (1u32 << el.InputSlot.min(31)))
    }

    fn elements(&self) -> Vec<Input> {
        let mut cursor = [0u32; 32];
        let mut out = Vec::with_capacity(self.inputs.len());
        for el in &self.inputs {
            let slot = el.InputSlot.min(31);
            let fmt = el.Format.0 as u32;
            let offset = if el.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                cursor[slot as usize]
            } else {
                el.AlignedByteOffset
            };
            let stride = crate::resource::element(fmt).map_or(0, |(b, _)| b as u32);
            cursor[slot as usize] = offset + stride;
            out.push(Input {
                per_instance: el.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                format: fmt,
                offset,
                slot,
            });
        }
        out
    }
}

/// Decoded vertex input attribute binding for draw-time vertex buffer sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Input {
    pub(crate) per_instance: bool,
    pub(crate) format: u32,
    pub(crate) offset: u32,
    pub(crate) slot: u32,
}

const CONSOLE_TOPO_RECTS: i32 = 19;
const CONSOLE_TOPO_QUADS: i32 = 32;

/// Per-stage compact Tier-2 promoted `space2` descriptor table plan.
pub(crate) struct PromotedTablePlan {
    pub(crate) param: u32,
    pub(crate) entries: Vec<pegasus_shader::emit::PromotedBinding>,
    /// Static source offsets only. Addresses, layouts and epochs are resolved at bind time.
    pub(crate) source_range: Option<crate::native_desc::PromotedTableRange>,
    pub(crate) sig_hash: u64,
}

/// One bound shader stage inside a host pipeline.
pub(crate) struct Stage {
    pub(crate) bind_plan: BindPlan,
    pub(crate) shader: Arc<Shader>,
    pub(crate) masked: bool,
    pub(crate) baseline: bool,
    pub(crate) mesh_paired: bool,
    pub(crate) walks_by_sites: bool,
    pub(crate) heap_holds_structures: bool,
    pub(crate) user_data: Option<(u32, u32)>,
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    pub(crate) root_uavs: Vec<(u8, u32)>,
    pub(crate) promoted_cbvs: Vec<(pegasus_shader::emit::PromotedBinding, u32)>,
    pub(crate) promoted_table: Option<PromotedTablePlan>,
}

/// Successful ordinary binds are counted after the entire lineup succeeds.
/// An indirect bucket is a separate unit, never an estimate of its draw count.
#[derive(Clone, Copy)]
pub(crate) enum PromotionEvent {
    Ready,
    PairFailed,
    Bound,
    FallbackBound,
    BindFailed,
    MegaBucket,
    MegaFallbackQueued,
}

const STAGE_NAMES: [&str; 4] = ["vertex", "mesh", "pixel", "compute"];

/// Indexed by shader identity at PSO creation, independent of lineup order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PromotionArgs {
    roots: u8,
    table: bool,
}

impl PromotionArgs {
    fn by_stage(stages: &[Stage]) -> [Self; STAGE_NAMES.len()] {
        let mut args = [Self::default(); STAGE_NAMES.len()];
        for stage in stages {
            if let Some(i) = STAGE_NAMES
                .iter()
                .position(|&name| name == stage.shader.stage)
            {
                args[i] = Self {
                    // A finalized root signature has at most 64 DWORDs.
                    roots: stage.promoted_cbvs.len() as u8,
                    table: stage.promoted_table.is_some(),
                };
            }
        }
        args
    }
}

struct PromotionCounts {
    totals: ShardedCounters<9>,
    announced: AtomicU64,
}

impl PromotionCounts {
    const fn new() -> Self {
        Self {
            totals: ShardedCounters::new(),
            announced: AtomicU64::new(0),
        }
    }

    /// Only the first writer to see this stage/event should log it.
    #[inline]
    fn record(&self, args: PromotionArgs, event: PromotionEvent) -> bool {
        if args.roots == 0 && !args.table {
            return false;
        }
        let old = self.totals.add(event as usize, 1);
        if matches!(event, PromotionEvent::Bound) {
            if args.roots != 0 {
                self.totals.add(7, u64::from(args.roots));
            }
            if args.table {
                self.totals.add(8, 1);
            }
        }
        if old != 0 {
            return false;
        }
        let bit = 1u64 << event as usize;
        self.announced.fetch_or(bit, Ordering::Relaxed) & bit == 0
    }

    fn snapshot(&self) -> [u64; 9] {
        self.totals.snapshot()
    }
}

impl PromotionEvent {
    fn key(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::PairFailed => "pair_failed",
            Self::Bound => "binds",
            Self::FallbackBound => "fallback_binds",
            Self::BindFailed => "bind_failed",
            Self::MegaBucket => "mega_buckets",
            Self::MegaFallbackQueued => "mega_fallback_queued",
        }
    }
}

static PROMOTION: [PromotionCounts; 4] = [const { PromotionCounts::new() }; 4];

// Once per promoted stage on retained publication. Mixed stages count as compact.
static COST: [[AtomicU64; 4]; STAGE_NAMES.len()] =
    [const { [const { AtomicU64::new(0) }; 4] }; STAGE_NAMES.len()];

static COST_DISPATCHES: ShardedCounters<2> = ShardedCounters::new();

static EARLY_SECONDARY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn record_cost(promotion_args: [PromotionArgs; STAGE_NAMES.len()], discard: bool) {
    for (counts, args) in COST.iter().zip(promotion_args) {
        if args.table || args.roots != 0 {
            let family = if args.table { 2 } else { 0 };
            counts[family + usize::from(discard)].fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(crate) fn report_promotion_counts() {
    let shared_hits = shared_pso_hits();
    let first_bind_guarded = FIRST_BIND_GUARDED_TOTAL.load(Ordering::Relaxed);
    if shared_hits != 0 || first_bind_guarded != 0 {
        tracing::info!(
            shared_pso_hits = shared_hits,
            first_bind_guarded,
            "pso wall: COM PSO sharing and NVIDIA first-bind guard totals"
        );
    }
    let [early_graphics, early_compute] = EARLY_SECONDARY
        .each_ref()
        .map(|c| c.load(Ordering::Relaxed));
    if early_graphics != 0 || early_compute != 0 {
        tracing::info!(
            "space2 secondary only early_graphics={early_graphics} early_compute={early_compute}"
        );
    }
    let [direct, indirect] = COST_DISPATCHES.snapshot();
    if direct != 0 || indirect != 0 {
        tracing::info!("space2 compute baseline dispatches direct={direct} indirect={indirect}");
    }
    for (stage, counts) in STAGE_NAMES.into_iter().zip(&COST) {
        let [roots_kept, roots_discarded, compact_kept, compact_discarded] =
            counts.each_ref().map(|c| c.load(Ordering::Relaxed));
        if roots_kept | roots_discarded | compact_kept | compact_discarded != 0 {
            tracing::info!(
                "space2 cost stage={stage} roots_kept={roots_kept} roots_discarded={roots_discarded} \
                 compact_kept={compact_kept} compact_discarded={compact_discarded}"
            );
        }
    }
    for (stage, counts) in STAGE_NAMES.into_iter().zip(&PROMOTION) {
        let [
            ready,
            pair_failed,
            binds,
            fallback_binds,
            bind_failed,
            mega_buckets,
            mega_fallback_queued,
            root_args,
            table_args,
        ] = counts.snapshot();
        if ready != 0 || pair_failed != 0 {
            tracing::info!(
                "space2 totals stage={stage} ready={ready} pair_failed={pair_failed} binds={binds} \
                 fallback_binds={fallback_binds} bind_failed={bind_failed} mega_buckets={mega_buckets} \
                 mega_fallback_queued={mega_fallback_queued} root_args={root_args} table_args={table_args}"
            );
        }
    }
}

/// Precomputed per-stage binding plan used on hot draw/dispatch paths.
pub(crate) struct BindPlan {
    pub(crate) tables_by_list: bool,
    pub(crate) reads_memory: bool,
    pub(crate) traces_structures: bool,
    pub(crate) bias_bits: [u64; 4],
    pub(crate) structure_user:
        [Option<(u8, u32)>; pegasus_shader::emit::sites::RTAS_VIEWS as usize],
    pub(crate) table_entries: Vec<pegasus_shader::UsedResource>,
    pub(crate) table_plans: Vec<TableBinds>,
}

/// Precomputed binding metadata for one title descriptor table root parameter.
pub(crate) struct TableBinds {
    pub(crate) table_slot: u8,
    pub(crate) used: Vec<pegasus_shader::UsedResource>,
    pub(crate) entry_kinds: Vec<Option<pegasus_shader::ResourceType>>,
    pub(crate) named_mask: Vec<u64>,
    pub(crate) root_picked: Vec<pegasus_shader::resource::RootIndexedView>,
    pub(crate) half_entries: Vec<u32>,
    pub(crate) half_entry_dwords: Vec<u32>,
    pub(crate) slot_only_mask: Vec<u64>,
    pub(crate) all_slot_only: bool,
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_view_reads: Vec<(u32, u32, u32)>,
}

fn mark_bit(words: &mut Vec<u64>, idx: usize) {
    let w = idx / 64;
    if words.len() <= w {
        words.resize(w + 1, 0);
    }
    words[w] |= 1u64 << (idx % 64);
}

impl TableBinds {
    fn of(
        slot: u8,
        program: &pegasus_shader::emit::HostShader,
        table_used: &[pegasus_shader::UsedResource],
    ) -> Self {
        use pegasus_shader::ResourceType;
        use pegasus_shader::emit::{EVERY_ENTRY, PromotedKind};

        let used: Vec<_> = table_used
            .iter()
            .filter(|e| e.slot == slot)
            .copied()
            .collect();

        let mut entry_kinds: Vec<Option<ResourceType>> = Vec::new();
        for u in &used {
            let idx = (u.table_offset_dwords / 8) as usize;
            if idx >= entry_kinds.len() {
                entry_kinds.resize(idx + 1, None);
            }
            entry_kinds[idx].get_or_insert(u.kind);
        }
        // Keep promoted `space2` bindings visible in `table_lists` for transitions & staleness checks.
        for b in &program.promoted {
            if b.table_slot != slot {
                continue;
            }
            let idx = (b.table_dword / 8) as usize;
            if idx >= entry_kinds.len() {
                entry_kinds.resize(idx + 1, None);
            }
            let kind = match b.kind {
                PromotedKind::Cbv | PromotedKind::RawCbvSrv => ResourceType::Cbv,
                PromotedKind::Srv => ResourceType::Srv,
                PromotedKind::Uav => ResourceType::Uav,
            };
            entry_kinds[idx].get_or_insert(kind);
        }

        let mut named_mask = vec![0u64; entry_kinds.len().div_ceil(64)];
        for (idx, kind) in entry_kinds.iter().enumerate() {
            if kind.is_some() {
                mark_bit(&mut named_mask, idx);
            }
        }

        let half_entry_dwords: Vec<u32> = program
            .half_views
            .iter()
            .filter_map(|&(tbl, dw)| (tbl == slot).then_some(dw))
            .collect();
        let half_entries: Vec<u32> = half_entry_dwords
            .iter()
            .map(|&dw| dw / 8)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut slot_only_mask = Vec::new();
        let mut all_slot_only = false;
        for &(tbl, entry) in &program.slot_views {
            if tbl == slot {
                if entry == EVERY_ENTRY {
                    all_slot_only = true;
                } else {
                    mark_bit(&mut slot_only_mask, entry as usize);
                }
            }
        }

        let root_picked = program
            .root_indexed_views
            .iter()
            .filter(|v| v.table_slot == slot)
            .copied()
            .collect();

        #[cfg(feature = "diagnostics")]
        let constant_view_reads = program
            .constant_reads
            .iter()
            .filter_map(|&(tbl, view, end, comp)| (tbl == slot).then_some((view, end, comp)))
            .collect();

        Self {
            table_slot: slot,
            used,
            entry_kinds,
            named_mask,
            root_picked,
            half_entries,
            half_entry_dwords,
            slot_only_mask,
            all_slot_only,
            #[cfg(feature = "diagnostics")]
            constant_view_reads,
        }
    }
}

impl BindPlan {
    fn of(tr: &Translated) -> Self {
        use pegasus_shader::RootType;
        use pegasus_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};

        let prog = &tr.host;
        let mut bias_bits = [0u64; 4];
        let mut structure_user: [Option<(u8, u32)>; sites::RTAS_VIEWS as usize] =
            Default::default();

        for ud in &prog.user_data {
            let RootType::Other(tag) = ud.root else {
                continue;
            };
            if tag == USER_VIEW_BIAS {
                bias_bits[usize::from(ud.slot / 64)] |= 1u64 << (ud.slot % 64);
            }
            let rtas_idx = tag.wrapping_sub(sites::USER_RTAS) as usize;
            if let Some(slot_ref) = structure_user.get_mut(rtas_idx)
                && slot_ref.is_none()
            {
                *slot_ref = Some((ud.slot, ud.dword));
            }
        }

        let table_entries: Vec<_> = tr
            .used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .copied()
            .collect();

        let mut slots: Vec<u8> = prog
            .user_data
            .iter()
            .filter(|ud| ud.root == RootType::Table)
            .map(|ud| ud.slot)
            .chain(table_entries.iter().map(|u| u.slot))
            .chain(prog.promoted.iter().map(|p| p.table_slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();

        let table_plans = slots
            .into_iter()
            .map(|s| TableBinds::of(s, prog, &table_entries))
            .collect();

        Self {
            tables_by_list: prog.root_srvs.contains(&SLOT_TABLES) || !prog.promoted.is_empty(),
            reads_memory: prog.root_srvs.contains(&SLOT_MEMORY),
            traces_structures: prog.root_srvs.iter().copied().any(sites::is_rtas_slot),
            bias_bits,
            structure_user,
            table_entries,
            table_plans,
        }
    }

    #[inline]
    pub(crate) fn slot_biased(&self, slot: u8) -> bool {
        ((self.bias_bits[usize::from(slot / 64)] >> (slot % 64)) & 1) != 0
    }
}

impl Stage {
    #[inline(always)]
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated_for(self.masked, self.baseline, self.mesh_paired)
            .expect("host pipelines are built exclusively from translated shaders")
    }
}

/// Opaque / write-hazard metadata derived once at PSO creation for Phase 4 `MegaIndirect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PipelineDrawMeta {
    pub(crate) any_blend_enable: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_func_monotonic: bool,
    pub(crate) stencil_enable: bool,
    pub(crate) stencil_write: bool,
    pub(crate) depth_biased: bool,
    pub(crate) has_uav_write: bool,
}

impl PipelineDrawMeta {
    #[inline]
    pub(crate) const fn is_strictly_opaque_reorderable(self) -> bool {
        !self.any_blend_enable
            && self.depth_write
            && self.depth_func_monotonic
            && !self.stencil_write
            && !self.depth_biased
            && !self.has_uav_write
    }
}

/// Classifies effective blend, depth/stencil, raster bias, and UAV write hazards.
pub(crate) fn classify_title_graphics(g: &TitleGraphics, has_uav_write: bool) -> PipelineDrawMeta {
    let eff = host_blend(&g.blend, &g.targets);
    let rt_n = (g.targets.NumRenderTargets as usize).min(8);
    let any_blend_enable = if rt_n == 0 {
        false
    } else if eff.IndependentBlendEnable.as_bool() {
        (0..rt_n).any(|i| {
            eff.RenderTarget[i].BlendEnable.as_bool() || eff.RenderTarget[i].LogicOpEnable.as_bool()
        })
    } else {
        eff.RenderTarget[0].BlendEnable.as_bool() || eff.RenderTarget[0].LogicOpEnable.as_bool()
    };

    let has_dsv = g.depth_format != DXGI_FORMAT_UNKNOWN;
    let depth_write = has_dsv
        && g.depth.DepthEnable.as_bool()
        && g.depth.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
    let depth_func_monotonic = matches!(
        g.depth.DepthFunc,
        D3D12_COMPARISON_FUNC_LESS
            | D3D12_COMPARISON_FUNC_LESS_EQUAL
            | D3D12_COMPARISON_FUNC_GREATER
            | D3D12_COMPARISON_FUNC_GREATER_EQUAL
    );
    let stencil_enable = has_dsv && g.depth.StencilEnable.as_bool();
    let stencil_write = stencil_enable && g.depth.StencilWriteMask != 0;
    let depth_biased = g.rasterizer.DepthBias != 0 || g.rasterizer.SlopeScaledDepthBias != 0.0;

    PipelineDrawMeta {
        any_blend_enable,
        depth_write,
        depth_func_monotonic,
        stencil_enable,
        stencil_write,
        depth_biased,
        has_uav_write,
    }
}

/// Pure per-stage Phase 3 DAG hazard classification separating true opaque writes
/// (`SLOT_MEMORY` write-by-address, `ResourceHeap` dynamic UAV writes, unresolved/override writes)
/// from statically-enumerated UAV writes and pure read-only `SLOT_STRIDES` (`t255`) SRV reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StageFgHazardClass {
    pub(crate) hard_opaque_write: bool,
    pub(crate) dag_opaque_write: bool,
    pub(crate) has_writes: bool,
    pub(crate) reads_opaque: bool,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_stage_fg_hazards(
    reads_memory: bool,
    traces_structures: bool,
    walks_by_sites: bool,
    heap_holds_structures: bool,
    uses_slot_strides: bool,
    writes_buffers: bool,
    writes_by_address: bool,
    writes_images: bool,
    writes_resource_heap: bool,
    from_override: bool,
    has_enumerated_uav: bool,
) -> StageFgHazardClass {
    let has_writes = writes_buffers || writes_images;
    let raw_addr_write = reads_memory && writes_buffers && writes_by_address;
    let heap_pick_write = writes_resource_heap && has_writes;
    let hard_opaque_write = raw_addr_write || heap_pick_write;
    let unresolved_write = has_writes && (from_override || !has_enumerated_uav);
    let dag_opaque_write = hard_opaque_write || unresolved_write;
    let reads_opaque = reads_memory
        || traces_structures
        || walks_by_sites
        || heap_holds_structures
        || uses_slot_strides
        || from_override;
    StageFgHazardClass {
        hard_opaque_write,
        dag_opaque_write,
        has_writes,
        reads_opaque,
    }
}

/// Static Phase 3/3C framegraph hazard summary precomputed once per [`HostPipeline`],
/// eliminating per-draw/per-dispatch stage iteration, shader hash matching, and table scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FgPipelineStaticHazards {
    pub(crate) tag: pegasus_framegraph::tags::FgPassTag,
    pub(crate) hard_opaque_write: bool,
    pub(crate) dag_opaque_write: bool,
    pub(crate) has_writes: bool,
    pub(crate) reads_opaque: bool,
}

impl FgPipelineStaticHazards {
    fn permits_cost_selection(self, baseline: Self, compute: bool) -> bool {
        self == baseline
            && (!compute || !(self.hard_opaque_write || self.dag_opaque_write || self.reads_opaque))
    }

    pub(crate) fn from_stages(stages: &[Stage]) -> Self {
        let mut tag = pegasus_framegraph::tags::FgPassTag::Unknown;
        let mut hard_opaque_write = false;
        let mut dag_opaque_write = false;
        let mut has_writes = false;
        let mut reads_opaque = false;
        for stage in stages {
            let code = stage.translated();
            if tag == pegasus_framegraph::tags::FgPassTag::Unknown {
                tag = pegasus_framegraph::tags::classify_shader_hash(&stage.shader.hash);
            }
            let has_enumerated_uav = !stage.root_uavs.is_empty()
                || stage
                    .bind_plan
                    .table_entries
                    .iter()
                    .any(|u| u.kind == pegasus_shader::ResourceType::Uav);
            let cls = classify_stage_fg_hazards(
                stage.bind_plan.reads_memory,
                stage.bind_plan.traces_structures,
                stage.walks_by_sites,
                stage.heap_holds_structures,
                code.host
                    .root_srvs
                    .contains(&pegasus_shader::emit::SLOT_STRIDES),
                code.writes,
                code.writes_by_address,
                code.writes_images,
                code.host.writes_resource_heap,
                code.from_override,
                has_enumerated_uav,
            );
            hard_opaque_write |= cls.hard_opaque_write;
            dag_opaque_write |= cls.dag_opaque_write;
            has_writes |= cls.has_writes;
            reads_opaque |= cls.reads_opaque;
        }
        Self {
            tag,
            hard_opaque_write,
            dag_opaque_write,
            has_writes,
            reads_opaque,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CostMode {
    Off,
    Auto,
    Control,
    ControlCompute,
}

impl CostMode {
    fn parse(raw: Option<&str>, explicit_promotion: bool) -> Self {
        match raw.map(str::trim) {
            None | Some("") if !explicit_promotion => Self::Auto,
            Some(s)
                if ["1", "auto", "on", "true"]
                    .iter()
                    .any(|v| s.eq_ignore_ascii_case(v)) =>
            {
                Self::Auto
            }
            Some(s) if s.eq_ignore_ascii_case("control") => Self::Control,
            Some(s) if s.eq_ignore_ascii_case("control-compute") => Self::ControlCompute,
            _ => Self::Off,
        }
    }

    fn current() -> Self {
        static MODE: OnceLock<CostMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            use pegasus_core::env::var;
            let explicit = var("PEGASUS_SPACE2").is_ok() || var("PEGASUS_C6_TABLES").is_ok();
            Self::parse(var("PEGASUS_SPACE2_COST").ok().as_deref(), explicit)
        })
    }

    fn discard(self, compute: bool, cost: PairCost) -> bool {
        if cost.protected {
            return false;
        }
        match self {
            Self::Off => false,
            Self::Auto => cost.costly && (!compute || cost.compact),
            Self::Control => !compute,
            Self::ControlCompute => !compute || cost.compact,
        }
    }
}

// Identical shader-derived inputs before driver creation and at publication.
struct CostChecks {
    fg_static_hazards: FgPipelineStaticHazards,
    compute_group_base: Option<(u32, u32)>,
    indirect_count_bound: Option<crate::indirect::CountBound>,
    has_rr_hook: bool,
    has_shadow_atlas_hook: bool,
    has_rt_plugin_hook: bool,
    has_solarius_hook: bool,
}

impl CostChecks {
    fn from_stages(stages: &[Stage], is_compute: bool) -> Self {
        let fg_static_hazards = FgPipelineStaticHazards::from_stages(stages);
        let compute_group_base = if is_compute {
            stages.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let wanted = pegasus_shader::RootType::Other(pegasus_shader::emit::USER_GROUP_BASE);
                let slot = stage
                    .translated()
                    .host
                    .user_data
                    .iter()
                    .find(|word| word.root == wanted)?;
                Some((param, slot.index))
            })
        } else {
            None
        };
        let compute_hash = if is_compute {
            stages.first().map(|stage| stage.shader.hash.as_str())
        } else {
            None
        };
        let indirect_count_bound = compute_hash.and_then(crate::indirect::bounded);
        let has_rr_hook = compute_hash.is_some_and(crate::rr::any_compute_hook);
        let has_shadow_atlas_hook = compute_hash.is_some_and(crate::shadow_atlas::any_compute_hook);
        let has_rt_plugin_hook =
            compute_hash.is_some_and(crate::omnissiah_rt_plugins::touches_shader);
        let has_solarius_hook =
            compute_hash.is_some_and(crate::rt::solarius_abi::is_solarius_hooked_hash);
        Self {
            fg_static_hazards,
            compute_group_base,
            indirect_count_bound,
            has_rr_hook,
            has_shadow_atlas_hook,
            has_rt_plugin_hook,
            has_solarius_hook,
        }
    }

    fn permits_selection(&self) -> bool {
        !self.has_rr_hook
            && !self.has_shadow_atlas_hook
            && !self.has_rt_plugin_hook
            && !self.has_solarius_hook
            // A group base without a bound can require splitting on a narrow host.
            // Ordinary hashes have Some(Unchecked) and execute as submitted.
            && (self.compute_group_base.is_none() || self.indirect_count_bound.is_some())
    }

    fn published(p: &HostPipeline) -> Self {
        Self {
            fg_static_hazards: p.fg_static_hazards,
            compute_group_base: p.compute_group_base,
            indirect_count_bound: p.indirect_count_bound,
            has_rr_hook: p.has_rr_hook,
            has_shadow_atlas_hook: p.has_shadow_atlas_hook,
            has_rt_plugin_hook: p.has_rt_plugin_hook,
            has_solarius_hook: p.has_solarius_hook,
        }
    }
}

impl CostMode {
    fn select(self, compute: bool, cost: PairCost, p: CostChecks, b: CostChecks) -> bool {
        self.discard(compute, cost)
            && (compute || !p.fg_static_hazards.has_writes)
            && p.fg_static_hazards
                .permits_cost_selection(b.fg_static_hazards, compute)
            && p.compute_group_base == b.compute_group_base
            && p.indirect_count_bound == b.indirect_count_bound
            && p.permits_selection()
            && b.permits_selection()
    }

    fn early_discard(self, compute: bool, primary: &[Stage], baseline: &[Stage]) -> bool {
        PairCost::classify(primary, baseline).is_some_and(|cost| {
            self.select(
                compute,
                cost,
                CostChecks::from_stages(primary, compute),
                CostChecks::from_stages(baseline, compute),
            )
        })
    }
}

#[derive(Default, Clone, Copy)]
struct PairCost {
    compact: bool,
    costly: bool,
    protected: bool,
}

/// Require an independent baseline table list and identical, enumerable writes.
fn compact_compute_matches(p: &Stage, b: &Stage, code: &Translated, base: &Translated) -> bool {
    use pegasus_shader::emit::{EVERY_ENTRY, PromotedKind, SLOT_FAULTS, sites};
    use pegasus_shader::{ResourceType as R, RootType};

    if p.promoted_table.is_none()
        || !b.bind_plan.tables_by_list
        || code.group_size.is_none_or(|size| size.contains(&0))
        || code.writes != base.writes
        || code.writes_images != base.writes_images
        || code.host.root_uavs != base.host.root_uavs
        || code.host.half_views != base.host.half_views
        || [code, base].iter().any(|tr| {
            tr.writes_by_address
                || tr.host.writes_resource_heap
                || !tr.host.root_indexed_views.is_empty()
                || tr
                    .host
                    .slot_views
                    .iter()
                    .any(|&(_, entry)| entry == EVERY_ENTRY)
        })
    {
        return false;
    }

    // Require an exact declaration. A first-match lookup would hide aliases.
    let declares = |slot, root, dword, kind| {
        let mut found = false;
        for r in code.used.iter().filter(|r| r.slot == slot) {
            if r.root != root {
                return false;
            }
            if root == RootType::Table && r.table_offset_dwords / 8 != dword / 8 {
                continue;
            }
            if r.kind != kind || (root == RootType::Table && r.table_offset_dwords != dword) {
                return false;
            }
            found = true;
        }
        found
    };
    let title_uavs = &code.host.root_uavs;
    if title_uavs.iter().any(|&slot| {
        crate::rt::is_positions_slot(slot)
            || slot == sites::SLOT_RT_COUNTS
            || slot == SLOT_FAULTS
            || !declares(slot, RootType::Descriptor, 0, R::Uav)
    }) {
        return false;
    }
    code.used.iter().all(|r| match (r.kind, r.root) {
        (_, RootType::ResourceHeap) => false,
        (R::Uav, RootType::Descriptor) => title_uavs.contains(&r.slot),
        (R::Uav, RootType::Table) => {
            r.table_offset_dwords.is_multiple_of(8)
                && declares(r.slot, r.root, r.table_offset_dwords, R::Uav)
        }
        (R::Uav, _) => false,
        _ => true,
    }) && code.host.promoted.iter().all(|entry| {
        let kind = match entry.kind {
            PromotedKind::Cbv => R::Cbv,
            PromotedKind::Srv => R::Srv,
            PromotedKind::Uav => R::Uav,
            PromotedKind::RawCbvSrv => return false,
        };
        declares(entry.table_slot, RootType::Table, entry.table_dword, kind)
    })
}

impl PairCost {
    // Even an efficient dense table can require a replay during direct capture.
    fn direct_mega(self) -> bool {
        self.compact || self.costly
    }

    fn classify(primary: &[Stage], baseline: &[Stage]) -> Option<Self> {
        use pegasus_shader::emit::{PromotedKind, SLOT_TABLES};

        if primary.is_empty() || primary.len() != baseline.len() {
            return None;
        }
        let mut cost = Self::default();
        let mut scalars = 0;
        for (p, b) in primary.iter().zip(baseline) {
            if !Arc::ptr_eq(&p.shader, &b.shader)
                || !b.baseline
                || p.mesh_paired != b.mesh_paired
                || [p, b].iter().any(|s| {
                    s.masked
                        || s.bind_plan.traces_structures
                        || s.walks_by_sites
                        || s.heap_holds_structures
                })
            {
                return None;
            }
            // Match title resources, not host parameter indices. Each PSO owns
            // its own independently validated signature and argument layout.
            let (code, base) = (p.translated(), b.translated());
            cost.protected |= code.from_override
                || base.from_override
                || code.used != base.used
                || code.group_size != base.group_size;
            let compute = p.shader.stage == "compute";
            cost.protected |= if compute {
                primary.len() != 1 || !compact_compute_matches(p, b, code, base)
            } else {
                !p.root_uavs.is_empty()
                    || !b.root_uavs.is_empty()
                    || code
                        .used
                        .iter()
                        .any(|u| u.kind == pegasus_shader::ResourceType::Uav)
            };
            let listed = p.root_srvs.iter().any(|&(slot, _)| slot == SLOT_TABLES);
            let roots = p
                .promoted_cbvs
                .iter()
                .filter(|(v, _)| v.kind == PromotedKind::Cbv)
                .count();
            scalars += roots;
            cost.costly |= listed && roots != 0;
            if let Some(table) = &p.promoted_table {
                if !compute && table.entries.iter().any(|e| e.kind == PromotedKind::Uav) {
                    return None;
                }
                cost.compact = true;
                // Keep a single dense texture range without a duplicate list.
                // Sparse/multi-root gathers and demoted CBVs need separate work.
                cost.costly |= listed
                    || roots != 0
                    || !table.source_range.is_some_and(|r| r.strictly_contiguous)
                    || table.entries.iter().any(|e| e.kind == PromotedKind::Cbv);
            }
        }
        cost.costly |= scalars >= 2;
        Some(cost)
    }
}

/// Compiled host D3D12 PSO, root signature, stage plans, and metadata.
pub(crate) struct HostPipeline {
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) shared_pso: Arc<SharedPso>,
    pub(crate) dynamic_depth_bias: Option<(f32, f32, f32)>,
    pub(crate) root: ID3D12RootSignature,
    pub(crate) name: Arc<str>,
    pub(crate) stages: Vec<Stage>,
    pub(crate) inputs: Vec<Input>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    pub(crate) zone_name: OnceLock<&'static str>,
    pub(crate) slots: u32,
    pub(crate) title_samples: u32,
    pub(crate) title_sample_mask: u32,
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    pub(crate) rects: bool,
    pub(crate) pixel_stage_added: bool,
    pub(crate) has_promoted: bool,
    promotion_args: [PromotionArgs; STAGE_NAMES.len()],
    pub(crate) any_blend_enable: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_func_monotonic: bool,
    pub(crate) stencil_enable: bool,
    pub(crate) stencil_write: bool,
    pub(crate) depth_biased: bool,
    pub(crate) has_uav_write: bool,
    /// Precomputed static Phase 3/3C framegraph hazards (computed once at PSO creation).
    pub(crate) fg_static_hazards: FgPipelineStaticHazards,
    /// Precomputed `(root_param, dword_index)` for compute `USER_GROUP_BASE` (avoids per-dispatch scan).
    pub(crate) compute_group_base: Option<(u32, u32)>,
    /// Precomputed `crate::indirect::bounded` match for compute stage 0 hash.
    pub(crate) indirect_count_bound: Option<crate::indirect::CountBound>,
    /// Precomputed per-PSO compute-hook presence flags (single bool test skips string matching on ~99% of dispatches).
    pub(crate) has_rr_hook: bool,
    pub(crate) has_shadow_atlas_hook: bool,
    pub(crate) has_rt_plugin_hook: bool,
    pub(crate) has_solarius_hook: bool,
    /// Precomputed `inputs.iter().any(|i| !i.per_instance)` (avoids per-indirect-draw scan).
    pub(crate) has_per_vertex_inputs: bool,
    pub(crate) prefer_direct_mega_baseline: bool,
    /// A complete baseline that took the place of a promoted compute PSO.
    /// Indirect execution must still rebind on every call.
    pub(crate) cost_compute_baseline: bool,
    baseline_fallback: OnceLock<Option<Box<HostPipeline>>>,
}

/// Pure policy predicate deciding whether a promoted pipeline requires an eager
/// baseline companion PSO at publication time (`true` for graphics or compact-table
/// `PEGASUS_C6_TABLES` pipelines; `false` for compute root-only `space2` pipelines,
/// which defer baseline fallback creation lazily via `OnceLock` so ~2,177 unused
/// baseline compute PSOs / ~1.2 GiB RAM are never compiled eagerly at startup).
#[inline]
pub(crate) const fn needs_eager_baseline_pair(
    compute: bool,
    has_promoted: bool,
    has_promoted_table: bool,
) -> bool {
    has_promoted && (!compute || has_promoted_table)
}

fn reject_once(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static REPORTED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut guard = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains(&reason) {
        guard.push(reason);
        tracing::warn!(shaders = ?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

#[inline]
fn is_mesh_paired_stage(lineup: &[Lined<'_>], vis: D3D12_SHADER_VISIBILITY) -> bool {
    vis == D3D12_SHADER_VISIBILITY_PIXEL
        && lineup
            .iter()
            .any(|&(_, v, _)| v == D3D12_SHADER_VISIBILITY_MESH)
}

fn translation(
    shader: &Shader,
    quad: bool,
    force_baseline: bool,
    mesh_paired: bool,
) -> Option<&Translated> {
    shader.translated_for(quad, force_baseline, mesh_paired)
}

fn depth_only_quad_mask(front: &Shader, force_baseline: bool) -> Option<Arc<Shader>> {
    let selected = translation(front, false, force_baseline, false)?;
    super::quad_mask_stage(front, selected)
}

type Lined<'a> = (&'a Arc<Shader>, D3D12_SHADER_VISIBILITY, bool);

fn dxil_slice(tr: Option<&Translated>) -> &[u8] {
    tr.map_or(&[], |t| t.host.dxil.as_slice())
}

fn make_bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

/// Only a retained worker build can substitute a verified primary probe.
/// The companion still owns the resident byte count and all native state.
pub(super) enum BuildMode<'a> {
    Primary,
    Baseline,
    Retained(&'a mut Option<String>),
}

impl BuildMode<'_> {
    fn try_secondary<T>(
        self,
        primary: &str,
        verified: impl FnOnce(&str) -> bool,
        build: impl FnOnce() -> Option<T>,
    ) -> Option<T> {
        let Self::Retained(probe) = self else {
            return None;
        };
        if !verified(primary) {
            return None;
        }
        let ready = build()?;
        *probe = Some(primary.to_owned());
        Some(ready)
    }
}

// The registry keys floats by bits. Reuse the primary's suffix and
// ephemeral flag only when every sampler matches, including signed zero.
fn same_static_samplers(primary: &[Stage], baseline: &[Stage]) -> bool {
    primary.len() == baseline.len()
        && primary.iter().zip(baseline).all(|(p, b)| {
            let a = &p.translated().host.static_samplers;
            let other = &b.translated().host.static_samplers;
            a == other
                && a.iter().zip(other).all(|(x, y)| {
                    x.mip_lod_bias.to_bits() == y.mip_lod_bias.to_bits()
                        && x.min_lod.to_bits() == y.min_lod.to_bits()
                        && x.max_lod.to_bits() == y.max_lod.to_bits()
                })
        })
}

struct PipelineBuilder<'a> {
    shaders: &'a [Arc<Shader>],
    label: String,
    host: &'static Host,
    lineup: Vec<Lined<'a>>,
    force_baseline: bool,
    root: ID3D12RootSignature,
    root_key: Vec<u8>,
    stages: Vec<Stage>,
    synthesized_pixel: bool,
}

impl PipelineBuilder<'_> {
    // Both builds share the exact title state and unmasked lineup. Rectangles
    // can change geometry stages on a driver refusal, so never predict them.
    fn early_secondary(
        &self,
        mode: BuildMode<'_>,
        state_key: &str,
        sampler_meta: &[u8],
        create: impl FnOnce(PipelineBuilder<'_>) -> Option<HostPipeline>,
    ) -> Option<HostPipeline> {
        if !matches!(mode, BuildMode::Retained(_))
            || self.force_baseline
            || self.synthesized_pixel
            || !self
                .stages
                .iter()
                .any(|s| !s.promoted_cbvs.is_empty() || s.promoted_table.is_some())
            || CostMode::current() == CostMode::Off
        {
            return None;
        }
        let compute = self.lineup[0].1 == D3D12_SHADER_VISIBILITY_ALL;
        // Skip the extra layout for direct roots, graphics-only control and
        // compute pipelines that cannot pass the shared publication guard.
        if compute
            && (CostMode::current() == CostMode::Control
                || self
                    .stages
                    .first()
                    .is_none_or(|s| s.promoted_table.is_none())
                || !CostChecks::from_stages(&self.stages, true).permits_selection())
        {
            return None;
        }
        let dir = blobs::blob_folder()?;
        let (layout, stages) = root::Layout::of_mode(&self.lineup, true)?;
        if !CostMode::current().early_discard(compute, &self.stages, &stages)
            || !same_static_samplers(&self.stages, &stages)
            || layout.total_dwords() > root::MAX_ROOT_DWORDS
            || !layout.verify_disjoint_registers()
        {
            return None;
        }
        let key = self.blob_key(state_key, None);
        let mut ready = mode.try_secondary(
            &key,
            |k| blobs::persisted(dir, k),
            || {
                let (root, mut root_key) = layout.make(&self.host.device, compute).ok()?;
                root_key.extend_from_slice(sampler_meta);
                let built = create(PipelineBuilder {
                    shaders: self.shaders,
                    label: self.label.clone(),
                    host: self.host,
                    lineup: self.lineup.clone(),
                    force_baseline: true,
                    root,
                    root_key,
                    stages,
                    synthesized_pixel: false,
                })?;
                (!built.has_promoted && CostChecks::published(&built).permits_selection())
                    .then_some(built)
            },
        )?;
        ready.cost_compute_baseline = compute;
        record_cost(PromotionArgs::by_stage(&self.stages), true);
        EARLY_SECONDARY[usize::from(compute)].fetch_add(1, Ordering::Relaxed);
        Some(ready)
    }

    fn blob_key(&self, state_key: &str, gs: Option<&[u8]>) -> String {
        let first = self.stage_dxil(0);
        if self.lineup[0].1 == D3D12_SHADER_VISIBILITY_ALL {
            return blobs::name("compute", &self.root_key, &[first], "");
        }
        let second = self.stage_dxil(1);
        if let Some(gs) = gs {
            return blobs::name(
                "graphics rectangles",
                &self.root_key,
                &[first, second, gs],
                state_key,
            );
        }
        let kind = if self.lineup[0].1 == D3D12_SHADER_VISIBILITY_MESH {
            "mesh triangles"
        } else {
            "graphics"
        };
        blobs::name(kind, &self.root_key, &[first, second], state_key)
    }

    fn stage_dxil(&self, idx: usize) -> &[u8] {
        let tr = self.lineup.get(idx).and_then(|&(sh, vis, quad)| {
            let mesh_paired = is_mesh_paired_stage(&self.lineup, vis);
            translation(sh, quad, self.force_baseline, mesh_paired)
        });
        dxil_slice(tr)
    }

    fn stage_bytecode(&self, idx: usize) -> D3D12_SHADER_BYTECODE {
        match self.lineup.get(idx).and_then(|&(sh, vis, quad)| {
            let mesh_paired = is_mesh_paired_stage(&self.lineup, vis);
            translation(sh, quad, self.force_baseline, mesh_paired)
        }) {
            Some(tr) => make_bytecode(&tr.host.dxil),
            None => D3D12_SHADER_BYTECODE::default(),
        }
    }

    fn log_refusal(&self, label: &str, err: &windows::core::Error) {
        tracing::warn!(error = %err, shaders = ?self.shaders, "{label}: refused");
        self.host.log_messages();
    }

    fn log_creating(&self) {
        tracing::trace!(shaders = ?self.shaders, "host pipeline: creating");
    }

    fn kind_tag(&self) -> &'static str {
        match self.lineup.first() {
            Some(&(_, D3D12_SHADER_VISIBILITY_MESH, _)) => "host mesh pipeline",
            _ => "host pipeline",
        }
    }

    fn finalize(
        self,
        shared_pso: Arc<SharedPso>,
        gfx: Option<&TitleGraphics>,
        dynamic_depth_bias: Option<(f32, f32, f32)>,
    ) -> HostPipeline {
        let pso = shared_pso.pso.clone();
        tracing::trace!(shaders = ?self.shaders, "{}: made", self.kind_tag());
        crate::host::name(&pso, || self.label.clone());

        let (title_samples, title_sample_mask) = match gfx {
            Some(g) => (g.samples.Count.max(1), g.sample_mask),
            None => (1, u32::MAX),
        };
        let has_promoted = self
            .stages
            .iter()
            .any(|st| !st.promoted_cbvs.is_empty() || st.promoted_table.is_some());
        let uav_writes = self.stages.iter().any(|st| {
            let tr = st.translated();
            tr.writes || tr.writes_images
        });
        let meta = match gfx {
            Some(g) => classify_title_graphics(g, uav_writes),
            None => PipelineDrawMeta {
                any_blend_enable: false,
                depth_write: false,
                depth_func_monotonic: false,
                stencil_enable: false,
                stencil_write: false,
                depth_biased: false,
                has_uav_write: uav_writes,
            },
        };

        let is_compute = gfx.is_none();
        let CostChecks {
            fg_static_hazards,
            compute_group_base,
            indirect_count_bound,
            has_rr_hook,
            has_shadow_atlas_hook,
            has_rt_plugin_hook,
            has_solarius_hook,
        } = CostChecks::from_stages(&self.stages, is_compute);

        HostPipeline {
            pso,
            shared_pso,
            dynamic_depth_bias,
            root: self.root,
            name: Arc::from(self.label.as_str()),
            promotion_args: PromotionArgs::by_stage(&self.stages),
            stages: self.stages,
            inputs: Vec::new(),
            state: String::new(),
            zone_name: OnceLock::new(),
            slots: 0,
            title_samples,
            title_sample_mask,
            compute: is_compute,
            mesh: false,
            rects: false,
            pixel_stage_added: self.synthesized_pixel,
            has_promoted,
            any_blend_enable: meta.any_blend_enable,
            depth_write: meta.depth_write,
            depth_func_monotonic: meta.depth_func_monotonic,
            stencil_enable: meta.stencil_enable,
            stencil_write: meta.stencil_write,
            depth_biased: meta.depth_biased,
            has_uav_write: meta.has_uav_write,
            fg_static_hazards,
            compute_group_base,
            indirect_count_bound,
            has_rr_hook,
            has_shadow_atlas_hook,
            has_rt_plugin_hook,
            has_solarius_hook,
            has_per_vertex_inputs: false,
            prefer_direct_mega_baseline: false,
            cost_compute_baseline: false,
            baseline_fallback: OnceLock::new(),
        }
    }

    fn build_compute(self) -> Option<HostPipeline> {
        let desc = compute_desc(&self.root, self.stage_bytecode(0));
        let key = self.blob_key("", None);
        self.log_creating();
        let outcome = {
            let hash = &self.lineup[0].0.hash;
            let _ctx = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
                "compiling compute pipeline {hash}"
            ));
            let dev = &self.host.device;
            let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
            get_or_create_shared_pso(dev, &key, || {
                blobs::pipeline(&key, "compute", |blob| {
                    super::seh_guard::create_pso_guarded_with_quarantine(
                        &key,
                        "compute",
                        seh_on,
                        blob.is_none(),
                        || {
                            // SAFETY: Descriptor and cached blob stay live through creation.
                            unsafe { dev.CreateComputePipelineState(&*desc.holding(blob)) }
                        },
                    )
                })
            })
        };
        match outcome {
            Ok(shared_pso) => Some(self.finalize(shared_pso, None, None)),
            Err(err) => {
                self.log_refusal("host pipeline", &err);
                None
            }
        }
    }

    fn build_mesh(
        self,
        g: &TitleGraphics,
        sample_mask: u32,
        depth_bounds: bool,
        state_key: &str,
        dynamic_depth_bias: Option<(f32, f32, f32)>,
    ) -> Option<HostPipeline> {
        let key = self.blob_key(state_key, None);
        self.log_creating();
        let outcome = {
            let label = &self.label;
            let _ctx = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
                "compiling mesh pipeline {label}"
            ));
            let stream_obj = stream::mesh_with_bias(
                &self.root,
                self.stage_bytecode(0),
                self.stage_bytecode(1),
                g,
                sample_mask,
                depth_bounds,
                dynamic_depth_bias.is_some(),
            );
            let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
            let dev = &self.host.device;
            get_or_create_shared_pso(dev, &key, || stream_obj.make(dev, &key, "mesh", seh_on))
        };
        match outcome {
            Ok(shared_pso) => {
                let mut built = self.finalize(shared_pso, Some(g), dynamic_depth_bias);
                built.mesh = true;
                Some(built)
            }
            Err(err) => {
                if !blobs::warm_skipped() {
                    self.log_refusal("host mesh pipeline", &err);
                }
                None
            }
        }
    }

    fn build_graphics(
        self,
        g: &TitleGraphics,
        sample_mask: u32,
        depth_bounds: bool,
        state_key: &str,
        dynamic_depth_bias: Option<(f32, f32, f32)>,
    ) -> Option<HostPipeline> {
        let shaders = self.shaders;
        let mut rect_gs: Option<Vec<u8>> = None;
        if g.topology.0 == CONSOLE_TOPO_RECTS {
            let vs_dxil = &translation(self.lineup[0].0, false, self.force_baseline, false)?
                .host
                .dxil;
            let ps_dxil = self
                .lineup
                .get(1)
                .and_then(|&(sh, vis, quad)| {
                    let mesh_paired = is_mesh_paired_stage(&self.lineup, vis);
                    translation(sh, quad, self.force_baseline, mesh_paired)
                })
                .map(|tr| tr.host.dxil.as_slice());
            match pegasus_shader::emit::rect_list_gs(vs_dxil, ps_dxil) {
                Ok(gs) => rect_gs = Some(gs),
                Err(err) => tracing::warn!(
                    error = %err,
                    ?shaders,
                    "rectangle geometry stage: not made, the draws fall back"
                ),
            }
        }

        let mut desc = graphics_desc_with_bias(
            &self.root,
            self.stage_bytecode(0),
            self.stage_bytecode(1),
            rect_gs.as_ref(),
            g,
            sample_mask,
            dynamic_depth_bias.is_some(),
        );

        let key_for = |gs: Option<&[u8]>| self.blob_key(state_key, gs);

        let dev = &self.host.device;
        let seh_on = super::seh_guard::is_guard_enabled_for(self.host.is_nvidia());
        let create_once = |d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, key: &str| {
            get_or_create_shared_pso(dev, key, || {
                if depth_bounds {
                    return stream::depth_bounds(&self.root, d, g.depth1())
                        .make(dev, key, "graphics", seh_on);
                }
                blobs::pipeline(key, "graphics", |blob| {
                    super::seh_guard::create_pso_guarded_with_quarantine(
                        key,
                        "graphics",
                        seh_on,
                        blob.is_none(),
                        || {
                            // SAFETY: Descriptor and cached blob stay live through creation.
                            unsafe { dev.CreateGraphicsPipelineState(&*d.holding(blob)) }
                        },
                    )
                })
            })
        };

        self.log_creating();
        let label = &self.label;
        let ctx_guard = pegasus_core::crash_context::ContextGuard::enter_fmt(format_args!(
            "compiling graphics pipeline {label}"
        ));
        let outcome = match create_once(&desc, &key_for(rect_gs.as_deref())) {
            Err(_) if blobs::warm_skipped() => return None,
            Err(_) if rect_gs.is_some() => {
                tracing::warn!(
                    ?shaders,
                    "host pipeline: refused with the rectangle geometry stage, made again without it"
                );
                self.host.log_messages();
                rect_gs = None;
                desc.GS = D3D12_SHADER_BYTECODE::default();
                create_once(&desc, &key_for(None))
            }
            res => res,
        };
        drop(ctx_guard);

        let shared_pso = match outcome {
            Ok(p) => p,
            Err(err) => {
                self.log_refusal("host pipeline", &err);
                return None;
            }
        };

        let mut built = self.finalize(shared_pso, Some(g), dynamic_depth_bias);
        let rtv_slice = &g.targets.RTFormats[..(g.targets.NumRenderTargets as usize).min(8)];
        let dsv_fmt = g.depth_format.0;
        let cull_mode = g.rasterizer.CullMode.0;
        tracing::trace!(
            ?shaders,
            dsv = dsv_fmt,
            cull = cull_mode,
            depth_bounds,
            targets = ?rtv_slice,
            blend0 = ?g.blend.RenderTarget[0],
            depth_state = ?g.depth,
            "host pipeline: title graphics state taken"
        );
        built.slots = g.slots();
        built.inputs = g.elements();
        built.has_per_vertex_inputs = built.inputs.iter().any(|input| !input.per_instance);
        built.rects = rect_gs.is_some();
        built.state = listing(g, depth_bounds);
        Some(built)
    }
}

fn enable_depth_bounds(requested: bool, host_ref: &Host) -> bool {
    if !requested {
        return false;
    }
    if host_ref.depth_bounds() {
        return true;
    }
    static WARNED_COUNT: AtomicU64 = AtomicU64::new(0);
    if WARNED_COUNT.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::warn!(
            "depth bounds test: a pipeline enables it and the host GPU does not support it, \
             its draws pass at every depth"
        );
    }
    false
}

impl HostPipeline {
    #[inline]
    pub(crate) fn is_strictly_opaque_reorderable(&self) -> bool {
        !self.compute
            && PipelineDrawMeta {
                any_blend_enable: self.any_blend_enable,
                depth_write: self.depth_write,
                depth_func_monotonic: self.depth_func_monotonic,
                stencil_enable: self.stencil_enable,
                stencil_write: self.stencil_write,
                depth_biased: self.depth_biased,
                has_uav_write: self.has_uav_write,
            }
            .is_strictly_opaque_reorderable()
    }

    #[inline]
    pub(crate) fn note_cost_dispatch(&self, indirect: bool) {
        if self.cost_compute_baseline {
            COST_DISPATCHES.add(usize::from(indirect), 1);
        }
    }

    pub(crate) fn note_promotion(&self, event: PromotionEvent) {
        for (i, &args) in self.promotion_args.iter().enumerate() {
            if PROMOTION[i].record(args, event) {
                tracing::info!(
                    stage = STAGE_NAMES[i],
                    event = event.key(),
                    roots = args.roots,
                    table = args.table,
                    "space2 first stage event"
                );
            }
        }
    }

    /// Pair only retained PSOs, on the compile worker, before Pending publishes them.
    /// No bind may race a lazy compiler or depend on spawning a fallback thread.
    pub(super) fn pair_for_publication(&mut self, baseline: Option<Self>) -> bool {
        let Some(baseline) = baseline.filter(|p| !p.has_promoted) else {
            self.note_promotion(PromotionEvent::PairFailed);
            return false;
        };
        let cost = (self.has_promoted
            && self.compute == baseline.compute
            && self.has_uav_write == baseline.has_uav_write
            && (self.compute || !self.has_uav_write)
            && self.mesh == baseline.mesh
            && self.rects == baseline.rects
            && self.slots == baseline.slots
            && self.has_per_vertex_inputs == baseline.has_per_vertex_inputs
            && self.title_samples == baseline.title_samples
            && self.title_sample_mask == baseline.title_sample_mask)
            .then(|| PairCost::classify(&self.stages, &baseline.stages))
            .flatten();
        let discard = cost.is_some_and(|c| {
            self.inputs == baseline.inputs
                && self.pixel_stage_added == baseline.pixel_stage_added
                && CostMode::current().select(
                    self.compute,
                    c,
                    CostChecks::published(self),
                    CostChecks::published(&baseline),
                )
        });
        record_cost(self.promotion_args, discard);
        if discard {
            // Drop the entire promoted object before publication. Never transplant
            // a root signature, stage plan or indirect layout between the two.
            *self = baseline;
            self.cost_compute_baseline = self.compute;
            return true;
        }
        self.prefer_direct_mega_baseline = !self.compute && cost.is_some_and(PairCost::direct_mega);
        let _ = self.baseline_fallback.set(Some(Box::new(baseline)));
        self.note_promotion(PromotionEvent::Ready);
        true
    }

    /// Returns `true` when this promoted compute pipeline uses ONLY root CBV/SRV
    /// promotions (no compact descriptor table) and defers baseline fallback creation
    /// lazily until a fallback bind ever actually occurs.
    #[inline]
    pub(crate) fn uses_lazy_compute_baseline(&self) -> bool {
        let has_table = self.stages.iter().any(|s| s.promoted_table.is_some());
        self.has_promoted && !needs_eager_baseline_pair(self.compute, self.has_promoted, has_table)
    }

    /// Marks a compute root-only promoted pipeline ready for publication without
    /// eagerly compiling an unused baseline companion PSO.
    pub(super) fn mark_lazy_compute_ready(&self) {
        self.note_promotion(PromotionEvent::Ready);
    }

    /// Returns the already-materialized baseline fallback PSO, if any (never compiles).
    #[inline]
    pub(crate) fn baseline_fallback(&self) -> Option<&HostPipeline> {
        self.baseline_fallback.get()?.as_deref()
    }

    /// Returns the baseline fallback PSO, lazily compiling the compute baseline once on
    /// demand if this is a compute root-only promoted pipeline whose first fallback bind
    /// actually fired at runtime.
    pub(crate) fn resolve_baseline_fallback(&self) -> Option<&HostPipeline> {
        if let Some(existing) = self.baseline_fallback.get() {
            return existing.as_deref();
        }
        if !self.uses_lazy_compute_baseline() {
            return None;
        }
        self.baseline_fallback
            .get_or_init(|| {
                let shaders: Vec<Arc<Shader>> = self
                    .stages
                    .iter()
                    .map(|st| Arc::clone(&st.shader))
                    .collect();
                tracing::debug!(
                    pipeline = %self.name,
                    "space2: lazily compiling baseline fallback for compute root-only pipeline"
                );
                Self::build_with_mode(&shaders, None, false, BuildMode::Baseline)
                    .filter(|p| !p.has_promoted)
                    .map(Box::new)
            })
            .as_deref()
    }

    /// Builds an ephemeral compute `HostPipeline` in memory without touching
    /// `blobs`, `created`, or `warm-manifest`.
    pub(crate) fn build_ephemeral_compute(
        shader: Arc<Shader>,
        label: &str,
    ) -> Option<HostPipeline> {
        let host_ref = host()?;
        let device = &host_ref.device;
        let shaders = [shader];
        let lineup: Vec<Lined> = vec![(&shaders[0], D3D12_SHADER_VISIBILITY_ALL, false)];
        let tr = translation(&shaders[0], false, false, false)?;
        // Synthetic plugins have no source to build a matching fallback from.
        // Decline the override so its caller can use the original dispatch.
        if !tr.host.promoted.is_empty() {
            return None;
        }
        let (layout, stages) = root::Layout::of_mode(&lineup, false)?;
        let (root_sig, root_key) = match layout.make(device, true) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(error = %err, label, "omnissiah ephemeral compute root signature refused");
                return None;
            }
        };
        let desc = compute_desc(&root_sig, make_bytecode(&tr.host.dxil));
        let seh_on = super::seh_guard::is_guard_enabled_for(host_ref.is_nvidia());
        let pso_t0 = pegasus_core::inquisitor::is_enabled().then(std::time::Instant::now);
        let _inq_pso = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::PsoCompile,
            "build_ephemeral_compute",
            0,
        );
        let pso =
            match super::seh_guard::create_pso_guarded(label, "compute-plugin", seh_on, || {
                // SAFETY: Borrowed root signature and DXIL slice stay valid during PSO creation.
                unsafe { device.CreateComputePipelineState(&desc) }
            }) {
                Ok(p) => p,
                Err(err) => {
                    tracing::warn!(error = %err, label, "omnissiah ephemeral compute PSO refused");
                    host_ref.log_messages();
                    return None;
                }
            };
        if let Some(start) = pso_t0 {
            crate::inquisitor_bridge::record_pso_miss_runtime(
                &shaders[0].hash,
                label,
                "compute-plugin",
                "dynamic_rt_variant",
                start.elapsed().as_secs_f32() * 1000.0,
                false,
            );
        }

        let builder = PipelineBuilder {
            shaders: &shaders,
            label: label.to_owned(),
            host: host_ref,
            lineup,
            force_baseline: false,
            root: root_sig,
            root_key,
            stages,
            synthesized_pixel: false,
        };
        Some(builder.finalize(SharedPso::new(pso), None, None))
    }

    /// Builds a host compute, mesh, or graphics pipeline for `shaders` and optional `gfx`.
    pub(super) fn build(
        shaders: &[Arc<Shader>],
        gfx: Option<&TitleGraphics>,
        mode: BuildMode<'_>,
    ) -> Option<HostPipeline> {
        if let Some(built) = Self::build_with_mode(shaders, gfx, false, mode) {
            return Some(built);
        }
        if blobs::warm_skipped() {
            return None;
        }
        let has_mesh = shaders.iter().any(|sh| sh.stage == "mesh");
        let had_promoted = shaders.iter().any(|sh| {
            sh.translated_for(false, false, has_mesh && sh.stage == "pixel")
                .map_or_else(
                    || sh.primary_promoted(&sh.hash, false),
                    |tr| !tr.host.promoted.is_empty(),
                )
        });
        if had_promoted {
            tracing::debug!(
                ?shaders,
                "space2: promoted pipeline layout or compilation fell back to baseline"
            );
            return Self::build_with_mode(shaders, gfx, false, BuildMode::Baseline);
        }
        None
    }

    pub(super) fn build_with_mode(
        shaders: &[Arc<Shader>],
        gfx: Option<&TitleGraphics>,
        quad: bool,
        mode: BuildMode<'_>,
    ) -> Option<HostPipeline> {
        let force_baseline = matches!(mode, BuildMode::Baseline);
        let _zone = pegasus_tracy::zone!("host pipeline", "{shaders:?}");
        let label = format!("{shaders:?}");
        blobs::label(label.clone());

        let is_compute = matches!(shaders, [only] if only.stage == "compute");
        let supported_gfx = |sh: &Arc<Shader>| matches!(sh.stage, "vertex" | "mesh" | "pixel");
        if !is_compute && !shaders.iter().all(supported_gfx) {
            return reject_once(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        if is_compute && quad {
            return reject_once("a quad mask variant of a compute pipeline", shaders);
        }

        let find_stage = |name: &str| shaders.iter().find(|sh| sh.stage == name);
        let front_sh = find_stage("mesh").or_else(|| find_stage("vertex"));
        let pixel_sh = find_stage("pixel");
        let synthesized_ps = if quad && pixel_sh.is_none() {
            match front_sh {
                Some(front) => Some(depth_only_quad_mask(front, force_baseline)?),
                None => None,
            }
        } else {
            None
        };

        let mut lineup: Vec<Lined> = Vec::with_capacity(2);
        if is_compute {
            lineup.push((&shaders[0], D3D12_SHADER_VISIBILITY_ALL, false));
        } else {
            let Some(front) = front_sh else {
                return reject_once("no vertex or mesh shader", shaders);
            };
            let front_vis = if front.stage == "mesh" {
                D3D12_SHADER_VISIBILITY_MESH
            } else {
                D3D12_SHADER_VISIBILITY_VERTEX
            };
            lineup.push((front, front_vis, false));
            if let Some(ps) = pixel_sh {
                lineup.push((ps, D3D12_SHADER_VISIBILITY_PIXEL, quad));
            } else if let Some(synth) = synthesized_ps.as_ref() {
                lineup.push((synth, D3D12_SHADER_VISIBILITY_PIXEL, false));
            }
        }

        let is_mesh = lineup[0].1 == D3D12_SHADER_VISIBILITY_MESH;
        let host_ref = host()?;
        if is_mesh && !host_ref.mesh_shaders() {
            return reject_once(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
                shaders,
            );
        }

        for &(sh, vis, use_quad) in &lineup {
            let mesh_paired = is_mesh_paired_stage(&lineup, vis);
            translation(sh, use_quad, force_baseline, mesh_paired)?;
        }

        let device = &host_ref.device;
        let (layout, stages) = root::Layout::of_mode(&lineup, force_baseline)?;

        let mut sampler_meta = Vec::new();
        for &(sh, vis, use_quad) in &lineup {
            let mesh_paired = is_mesh_paired_stage(&lineup, vis);
            let prog = &translation(sh, use_quad, force_baseline, mesh_paired)?.host;
            sampler_meta.extend(super::samplers::places(device, &prog.static_samplers));
        }

        let (root_sig, mut root_key) = match layout.make(device, is_compute) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(error = %err, ?shaders, "host root signature: refused");
                return None;
            }
        };
        root_key.extend_from_slice(&sampler_meta);

        let builder = PipelineBuilder {
            shaders,
            label,
            host: host_ref,
            lineup,
            force_baseline,
            root: root_sig,
            root_key,
            stages,
            synthesized_pixel: synthesized_ps.is_some(),
        };

        if is_compute {
            if let Some(ready) =
                builder.early_secondary(mode, "", &sampler_meta, |b| b.build_compute())
            {
                return Some(ready);
            }
            return builder.build_compute();
        }
        let Some(g) = gfx else {
            return reject_once("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = enable_depth_bounds(g.depth_bounds, host_ref);
        let title_bias = g.depth_bias_tuple();
        let use_dynamic_bias = host_ref.dynamic_depth_bias() && title_bias.is_some();
        let dynamic_depth_bias = use_dynamic_bias.then_some(title_bias).flatten();
        let state_desc = g.describe_for_host(use_dynamic_bias);
        let (sample_mask, state_key) = if quad {
            (u32::MAX, format!("{state_desc} quad mask"))
        } else {
            (g.sample_mask, state_desc)
        };
        let create = |b: PipelineBuilder<'_>| {
            if is_mesh {
                b.build_mesh(g, sample_mask, depth_bounds, &state_key, dynamic_depth_bias)
            } else {
                b.build_graphics(g, sample_mask, depth_bounds, &state_key, dynamic_depth_bias)
            }
        };
        if !quad
            && g.topology.0 != CONSOLE_TOPO_RECTS
            && let Some(ready) = builder.early_secondary(mode, &state_key, &sampler_meta, create)
        {
            return Some(ready);
        }
        create(builder)
    }
}

/// Helper trait attaching a transient cached PSO blob to a D3D12 pipeline descriptor
/// without dropping its borrowed root signature pointer.
trait TakesBlob: Sized {
    fn cached_slot(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE;

    fn holding(&self, blob: Option<&[u8]>) -> std::mem::ManuallyDrop<Self> {
        // SAFETY: Plain bitwise clone wrapped in `ManuallyDrop` so borrowed COM pointers never release.
        let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(self) });
        *copy.cached_slot() = cached_blob(blob);
        copy
    }
}

impl TakesBlob for D3D12_COMPUTE_PIPELINE_STATE_DESC {
    fn cached_slot(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE {
        &mut self.CachedPSO
    }
}

impl TakesBlob for D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    fn cached_slot(&mut self) -> &mut D3D12_CACHED_PIPELINE_STATE {
        &mut self.CachedPSO
    }
}

fn cached_blob(blob: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    let mut cached = D3D12_CACHED_PIPELINE_STATE::default();
    if let Some(bytes) = blob {
        cached.pCachedBlob = bytes.as_ptr().cast();
        cached.CachedBlobSizeInBytes = bytes.len();
    }
    cached
}

fn non_owning_root(
    root: &ID3D12RootSignature,
) -> std::mem::ManuallyDrop<Option<ID3D12RootSignature>> {
    // SAFETY: Non-owning raw COM pointer copy; never released because wrapped in `ManuallyDrop`.
    std::mem::ManuallyDrop::new(Some(unsafe {
        ID3D12RootSignature::from_raw(root.as_raw())
    }))
}

fn compute_desc(
    root: &ID3D12RootSignature,
    cs: D3D12_SHADER_BYTECODE,
) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
    D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: non_owning_root(root),
        CS: cs,
        ..Default::default()
    }
}

#[cfg(test)]
fn graphics_desc(
    root: &ID3D12RootSignature,
    vs: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    rect_gs: Option<&Vec<u8>>,
    g: &TitleGraphics,
    mask: u32,
) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    graphics_desc_with_bias(root, vs, ps, rect_gs, g, mask, false)
}

fn graphics_desc_with_bias(
    root: &ID3D12RootSignature,
    vs: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    rect_gs: Option<&Vec<u8>>,
    g: &TitleGraphics,
    mask: u32,
    dynamic_depth_bias: bool,
) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    let topology = match g.topology.0 {
        CONSOLE_TOPO_RECTS | CONSOLE_TOPO_QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        _ => g.topology,
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: non_owning_root(root),
        VS: vs,
        PS: ps,
        GS: rect_gs.map_or_else(D3D12_SHADER_BYTECODE::default, |gs| make_bytecode(gs)),
        BlendState: host_blend(&g.blend, &g.targets),
        SampleMask: mask,
        RasterizerState: g.rasterizer_for_host(dynamic_depth_bias),
        DepthStencilState: g.depth,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: g.inputs.as_ptr(),
            NumElements: g.inputs.len() as u32,
        },
        IBStripCutValue: g.strip_cut,
        PrimitiveTopologyType: topology,
        NumRenderTargets: g.targets.NumRenderTargets,
        RTVFormats: g.targets.RTFormats,
        DSVFormat: g.depth_format,
        SampleDesc: g.samples,
        Flags: if dynamic_depth_bias {
            D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS
        } else {
            D3D12_PIPELINE_STATE_FLAG_NONE
        },
        ..Default::default()
    }
}

/// Concise text summary of depth/stencil/cull/blend state pinned by `creation_pins`.
fn listing(g: &TitleGraphics, depth_bounds: bool) -> String {
    let d = &g.depth;
    let rt0 = &g.blend.RenderTarget[0];
    let fmt_face = |op: &D3D12_DEPTH_STENCILOP_DESC| {
        format!(
            "fail {} depth-fail {} pass {} func {}",
            op.StencilFailOp.0, op.StencilDepthFailOp.0, op.StencilPassOp.0, op.StencilFunc.0
        )
    };
    let mut s = format!(
        "depth {} write {} func {}",
        d.DepthEnable.as_bool(),
        d.DepthWriteMask.0,
        d.DepthFunc.0
    );
    if depth_bounds {
        s.push_str(" bounds true");
    }
    let _ = write!(
        s,
        "; stencil {} read {:#x} write {:#x} front [{}] back [{}]",
        d.StencilEnable.as_bool(),
        d.StencilReadMask,
        d.StencilWriteMask,
        fmt_face(&d.FrontFace),
        fmt_face(&d.BackFace)
    );
    let _ = write!(
        s,
        "; cull {} front-ccw {}",
        g.rasterizer.CullMode.0,
        g.rasterizer.FrontCounterClockwise.as_bool()
    );
    let _ = write!(
        s,
        "; blend {} src {} dst {} op {} mask {:#x}",
        rt0.BlendEnable.as_bool(),
        rt0.SrcBlend.0,
        rt0.DestBlend.0,
        rt0.BlendOp.0,
        rt0.RenderTargetWriteMask
    );
    s
}

#[cfg(test)]
#[path = "host/pinned_tests.rs"]
mod pinned_tests;

#[cfg(test)]
#[path = "host/creation_pins.rs"]
mod creation_pins;

#[cfg(test)]
#[path = "host/device_tests.rs"]
mod device_tests;

// Blob-name borrowing parity, per-device caching, and MegaIndirect draw metadata tests.
#[cfg(test)]
mod host_unit_tests {
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, ID3DBlob};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows::core::Interface;

    use super::{
        TitleGraphics, blobs, classify_title_graphics, dxil_slice, make_bytecode, root, stream,
    };

    fn copy_via_bytecode(code: Option<&[u8]>) -> Vec<u8> {
        let bc = code.map(make_bytecode).unwrap_or_default();
        if bc.pShaderBytecode.is_null() {
            return Vec::new();
        }
        // SAFETY: `bc` borrows `code` which stays live during this copy.
        unsafe {
            std::slice::from_raw_parts(bc.pShaderBytecode.cast::<u8>(), bc.BytecodeLength).to_vec()
        }
    }

    fn compute_cost_pair(
        edit: impl FnOnce(&mut super::Translated, &mut super::Translated),
    ) -> (Vec<super::Stage>, Vec<super::Stage>) {
        use super::creation_pins::{Fixture, shader};
        use pegasus_shader::emit::{PromotedBinding, PromotedKind, SLOT_TABLES};
        use pegasus_shader::{HwStage, ResourceType, RootType, UsedResource};
        use std::sync::Arc;

        let mut fixture = Fixture::new(HwStage::Cs, vec![1; 8]);
        fixture.srvs.push(SLOT_TABLES);
        fixture.promoted.push(PromotedBinding {
            table_slot: 0,
            table_dword: 8,
            kind: PromotedKind::Uav,
            register: 0,
            dxil_shape: 2,
            comp_ty: 0x409,
            cbv_bytes: 0,
        });
        let mut sh = shader("compute", "1111111111111111", fixture, None);
        let mut base = Fixture::new(HwStage::Cs, vec![2; 12]);
        base.srvs.push(SLOT_TABLES);
        let base = shader("compute", "1111111111111111", base, None);
        let cs = Arc::get_mut(&mut sh).unwrap();
        cs.baseline = Arc::into_inner(base).unwrap().translated;
        let p = cs.translated.get_mut().unwrap().as_mut().unwrap();
        let b = cs.baseline.get_mut().unwrap().as_mut().unwrap();
        for tr in [&mut *p, &mut *b] {
            tr.group_size = Some([8, 8, 1]);
            tr.writes_images = true;
            tr.used.push(UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            });
        }
        edit(p, b);
        let lineup = [(&sh, D3D12_SHADER_VISIBILITY_ALL, false)];
        (
            root::Layout::of(&lineup).unwrap().1,
            root::Layout::of_mode(&lineup, true).unwrap().1,
        )
    }

    #[test]
    fn d47_compute_cost_selects_declared_writes_but_keeps_dense_and_explicit() {
        use super::{CostMode::*, PairCost};
        let (p, b) = compute_cost_pair(|_, _| {});
        let hazards = super::FgPipelineStaticHazards::from_stages(&p);
        let baseline = super::FgPipelineStaticHazards::from_stages(&b);
        assert!(hazards.has_writes && hazards.permits_cost_selection(baseline, true));
        for unsafe_access in [
            super::FgPipelineStaticHazards {
                hard_opaque_write: true,
                ..hazards
            },
            super::FgPipelineStaticHazards {
                dag_opaque_write: true,
                ..hazards
            },
            super::FgPipelineStaticHazards {
                reads_opaque: true,
                ..hazards
            },
        ] {
            assert!(!unsafe_access.permits_cost_selection(unsafe_access, true));
        }
        let changed = super::FgPipelineStaticHazards {
            has_writes: false,
            ..hazards
        };
        assert!(!hazards.permits_cost_selection(changed, true));
        let cost = PairCost::classify(&p, &b).expect("ordinary static UAV");
        assert!(Auto.discard(true, cost));
        assert!(ControlCompute.discard(true, cost));
        assert!(!Control.discard(true, cost));
        assert!(!Off.discard(true, cost));
        assert!(!super::CostMode::parse(None, true).discard(true, cost));
        let (p, b) = compute_cost_pair(|p, _| p.host.root_srvs.clear());
        let dense = PairCost::classify(&p, &b).unwrap();
        assert!(!Auto.discard(true, dense));
        assert!(ControlCompute.discard(true, dense));
    }

    #[test]
    fn d47_compute_cost_requires_a_unique_title_root_uav_and_fixed_table_access() {
        use super::{CostMode::*, PairCost};
        use pegasus_shader::{ResourceType, RootType, UsedResource, emit::EVERY_ENTRY};
        for (alias, dynamic) in [(false, false), (true, false), (false, true)] {
            let (p, b) = compute_cost_pair(|p, b| {
                for tr in [p, b] {
                    tr.writes = true;
                    tr.host.root_uavs.push(1);
                    let root = UsedResource {
                        root: RootType::Descriptor,
                        slot: 1,
                        table_offset_dwords: 0,
                        ..tr.used[0]
                    };
                    tr.used.push(root);
                    if alias {
                        tr.used.push(UsedResource {
                            kind: ResourceType::Srv,
                            ..root
                        });
                    }
                    if dynamic {
                        tr.host.slot_views.push((0, EVERY_ENTRY));
                    }
                }
            });
            let cost = PairCost::classify(&p, &b).unwrap();
            assert_eq!(
                Auto.discard(true, cost),
                !alias && !dynamic,
                "{alias} {dynamic}"
            );
            assert_eq!(ControlCompute.discard(true, cost), !alias && !dynamic);
        }
    }

    #[test]
    fn d47_compute_cost_controls_never_bypass_alias_or_write_guards() {
        use super::{CostMode::ControlCompute, PairCost, Translated};
        use pegasus_shader::ResourceType;
        let reject = |edit: fn(&mut Translated, &mut Translated)| {
            let (p, b) = compute_cost_pair(edit);
            assert!(!PairCost::classify(&p, &b).is_some_and(|c| ControlCompute.discard(true, c)));
        };
        reject(|_, b| b.used[0].table_offset_dwords = 16);
        reject(|_, b| b.writes_images = false);
        reject(|_, b| b.group_size = Some([16, 8, 1]));
        reject(|_, b| b.from_override = true);
        reject(|_, b| b.host.uses_heap_rtas = true);
        reject(|_, b| b.host.half_views.push((0, 8)));
        reject(|_, b| {
            b.host
                .root_indexed_views
                .push(pegasus_shader::resource::RootIndexedView {
                    table_slot: 0,
                    constant_slot: 1,
                    constant_dword: 0,
                    byte_offset: 0,
                    shift: 0,
                })
        });
        reject(|p, b| {
            for tr in [p, b] {
                tr.writes_by_address = true;
            }
        });
        reject(|p, b| {
            for tr in [p, b] {
                tr.used.push(pegasus_shader::UsedResource {
                    kind: ResourceType::Srv,
                    ..tr.used[0]
                });
            }
        });
        reject(|p, b| {
            for tr in [p, b] {
                tr.used.clear();
            }
        });
        reject(|p, b| {
            for tr in [p, b] {
                tr.host.writes_resource_heap = true;
            }
        });
    }

    #[test]
    fn d47_cost_policy_respects_overrides_and_separates_controls() {
        use super::CostMode::{self, *};
        assert_eq!(CostMode::parse(None, false), Auto);
        assert_eq!(CostMode::parse(None, true), Off);
        for raw in ["0", "OFF", "false", "typo"] {
            assert_eq!(CostMode::parse(Some(raw), false), Off);
        }
        assert_eq!(CostMode::parse(Some("1"), true), Auto);
        assert_eq!(CostMode::parse(Some("Control"), true), Control);
        assert_eq!(
            CostMode::parse(Some("control-compute"), false),
            ControlCompute
        );
    }

    #[test]
    fn d47_cost_retains_simple_roots_and_dense_tables_in_all_stages() {
        use super::{
            CostMode::*,
            PairCost,
            creation_pins::{Fixture, shader},
        };
        use pegasus_shader::{
            HwStage,
            emit::{PromotedBinding, PromotedKind::*, SLOT_TABLES},
        };
        use std::sync::Arc;

        let cbv = PromotedBinding {
            table_slot: 0,
            table_dword: 0,
            kind: Cbv,
            register: 0,
            dxil_shape: 13,
            comp_ty: 256,
            cbv_bytes: 256,
        };
        let raw = PromotedBinding {
            kind: RawCbvSrv,
            dxil_shape: 11,
            comp_ty: 0,
            ..cbv
        };
        let tex = PromotedBinding {
            kind: Srv,
            dxil_shape: 2,
            comp_ty: 0x409,
            cbv_bytes: 0,
            ..cbv
        };
        for (stage, name, visibility) in [
            (HwStage::Vs, "vertex", D3D12_SHADER_VISIBILITY_VERTEX),
            (HwStage::Ms, "mesh", D3D12_SHADER_VISIBILITY_MESH),
            (HwStage::Ps, "pixel", D3D12_SHADER_VISIBILITY_PIXEL),
            (HwStage::Cs, "compute", D3D12_SHADER_VISIBILITY_ALL),
        ] {
            let compute = name == "compute";
            let pair = |bindings, listed| {
                let mut f = Fixture::new(stage, vec![1; 8]);
                f.promoted = bindings;
                if listed {
                    f.srvs.push(SLOT_TABLES);
                }
                let mut sh = shader(name, "1111111111111111", f, None);
                let mut base = Fixture::new(stage, vec![2; 12]);
                base.srvs.push(SLOT_TABLES);
                let base = shader(name, "1111111111111111", base, None);
                let shader = Arc::get_mut(&mut sh).unwrap();
                shader.baseline = Arc::into_inner(base).unwrap().translated;
                if compute {
                    use pegasus_shader::{ResourceType, RootType, UsedResource};
                    let p = shader.translated.get_mut().unwrap().as_mut().unwrap();
                    let b = shader.baseline.get_mut().unwrap().as_mut().unwrap();
                    p.group_size = Some([8, 8, 1]);
                    b.group_size = p.group_size;
                    for binding in &p.host.promoted {
                        p.used.push(UsedResource {
                            kind: if binding.kind == Cbv {
                                ResourceType::Cbv
                            } else {
                                ResourceType::Srv
                            },
                            root: RootType::Table,
                            table_offset_dwords: binding.table_dword,
                            lower_bound: binding.register,
                            stride: 0,
                            dwords: 8,
                            user_data: 0,
                            slot: 0,
                        });
                    }
                    b.used.clone_from(&p.used);
                }
                let lineup = [(&sh, visibility, false)];
                let primary = root::Layout::of(&lineup).unwrap().1;
                let baseline = root::Layout::of_mode(&lineup, true).unwrap().1;
                PairCost::classify(&primary, &baseline).unwrap()
            };
            let simple = pair(vec![cbv], false);
            assert!(!Auto.discard(compute, simple));
            assert!(!ControlCompute.discard(true, simple));
            if !compute {
                assert!(!Auto.discard(false, pair(vec![raw], true)));
                assert!(Control.discard(false, simple));
            }
            let dense = pair(vec![tex], false);
            assert!(!Auto.discard(compute, dense));
            assert!(dense.direct_mega());
            let sparse = PromotedBinding {
                table_dword: 24,
                register: 1,
                ..tex
            };
            let next = PromotedBinding {
                table_dword: 8,
                register: 1,
                ..cbv
            };
            for costly in [
                pair(vec![tex], true),
                pair(vec![tex, sparse], false),
                pair(vec![cbv], true),
                pair(vec![cbv, next], false),
            ] {
                assert!(!Off.discard(compute, costly));
                assert_eq!(Auto.discard(compute, costly), !compute || costly.compact);
                assert_eq!(Control.discard(compute, costly), !compute);
                assert_eq!(
                    ControlCompute.discard(compute, costly),
                    !compute || costly.compact
                );
            }
        }
    }

    #[test]
    fn d47_early_requires_verified_primary_and_real_secondary() {
        use super::BuildMode;
        let mut key = None;
        for mode in [BuildMode::Primary, BuildMode::Baseline] {
            assert_eq!(mode.try_secondary("p", |_| panic!(), || Some(1)), None);
        }
        let mut builds = 0;
        for (verified, secondary) in [(false, Some(1)), (true, None), (true, Some(2))] {
            let result = BuildMode::Retained(&mut key).try_secondary(
                "primary",
                |k| verified && k == "primary",
                || {
                    builds += 1;
                    secondary
                },
            );
            assert_eq!(result, secondary.filter(|_| verified));
            assert_eq!(key.as_deref(), result.map(|_| "primary"));
        }
        assert_eq!(builds, 2);
    }

    #[test]
    fn d47_early_matches_graphics_layout_and_guards() {
        use super::{
            CostMode::*,
            creation_pins::{Fixture, shader},
        };
        use pegasus_shader::{
            HwStage,
            emit::{PromotedBinding, PromotedKind, SLOT_TABLES},
        };
        use std::sync::Arc;

        for (name, kind, vis) in [
            ("mesh", HwStage::Ms, D3D12_SHADER_VISIBILITY_MESH),
            ("vertex", HwStage::Vs, D3D12_SHADER_VISIBILITY_VERTEX),
        ] {
            let mut f = Fixture::new(kind, vec![1; 8]);
            f.srvs.push(SLOT_TABLES);
            f.promoted.push(PromotedBinding {
                table_slot: 0,
                table_dword: 0,
                kind: PromotedKind::Cbv,
                register: 0,
                dxil_shape: 13,
                comp_ty: 256,
                cbv_bytes: 256,
            });
            let mut sh = shader(name, "1111111111111111", f, None);
            let mut base = Fixture::new(kind, vec![2; 8]);
            base.srvs.push(SLOT_TABLES);
            let base = shader(name, "1111111111111111", base, None);
            Arc::get_mut(&mut sh).unwrap().baseline = Arc::into_inner(base).unwrap().translated;
            let lineup = [(&sh, vis, false)];
            let mut p = root::Layout::of(&lineup).unwrap().1;
            let mut b = root::Layout::of_mode(&lineup, true).unwrap().1;
            assert!(Auto.early_discard(false, &p, &b));
            assert!(!Off.early_discard(false, &p, &b));
            assert!(!Auto.early_discard(false, &p, &[]));
            b[0].root_uavs.push((0, 1));
            assert!(!Control.early_discard(false, &p, &b));
            b[0].root_uavs.clear();
            b[0].mesh_paired = true;
            assert!(!Control.early_discard(false, &p, &b));
            b[0].mesh_paired = false;
            p[0].root_srvs.clear();
            assert!(!Auto.early_discard(false, &p, &b));
            assert!(Control.early_discard(false, &p, &b));
            p[0].masked = true;
            assert!(!Control.early_discard(false, &p, &b));
        }
    }

    #[test]
    fn d47_early_rejects_slot_aliases_and_sampler_bit_mismatches() {
        use super::creation_pins::{Fixture, shader};
        use pegasus_shader::{HwStage, emit::StaticSampler};
        use std::sync::Arc;

        let sampler = StaticSampler {
            filter: 0,
            address: [1; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 1,
            border: 0,
            min_lod: 0.0,
            max_lod: 1.0,
        };
        let stage = |bias, cbvs| {
            let mut f = Fixture::new(HwStage::Vs, vec![1; 8]);
            f.samplers.push(StaticSampler {
                mip_lod_bias: bias,
                ..sampler
            });
            f.cbvs = cbvs;
            shader("vertex", "1111111111111111", f, None)
        };
        for (bias, slots, same, disjoint) in [
            (0.0, vec![1], true, true),
            (-0.0, vec![1], false, true),
            (0.0, vec![1, 1], true, false),
        ] {
            use pegasus_shader::emit::{PromotedBinding, PromotedKind};
            let mut sh = stage(0.0, vec![1]);
            let base = stage(bias, slots);
            let vs = Arc::get_mut(&mut sh).unwrap();
            vs.baseline = Arc::into_inner(base).unwrap().translated;
            let code = vs.translated.get_mut().unwrap().as_mut().unwrap();
            code.host.promoted.push(PromotedBinding {
                table_slot: 0,
                table_dword: 0,
                kind: PromotedKind::Cbv,
                register: 0,
                dxil_shape: 13,
                comp_ty: 256,
                cbv_bytes: 256,
            });
            let lineup = [(&sh, D3D12_SHADER_VISIBILITY_VERTEX, false)];
            let p = root::Layout::of(&lineup).unwrap().1;
            let (layout, b) = root::Layout::of_mode(&lineup, true).unwrap();
            assert_eq!(super::same_static_samplers(&p, &b), same);
            assert_eq!(layout.verify_disjoint_registers(), disjoint);
        }
    }

    #[test]
    fn d47_compute_cost_requires_matching_unsplit_dispatch_metadata() {
        use super::{CostChecks, CostMode::*, PairCost};
        use crate::indirect::CountBound::*;
        use pegasus_shader::{
            RootType,
            emit::{USER_GROUP_BASE, UserData},
        };

        let (p, b) = compute_cost_pair(|p, b| {
            for tr in [p, b] {
                tr.host.user_data.push(UserData {
                    index: 3,
                    slot: 0,
                    root: RootType::Other(USER_GROUP_BASE),
                    dword: 0,
                });
            }
        });
        let cost = PairCost::classify(&p, &b).unwrap();
        let checks = |stages: &[super::Stage], bound| {
            let mut c = CostChecks::from_stages(stages, true);
            assert_eq!(c.compute_group_base, Some((0, 3)));
            c.indirect_count_bound = bound;
            c
        };
        for mode in [Auto, ControlCompute] {
            assert!(!mode.select(true, cost, checks(&p, None), checks(&b, None)));
            assert!(mode.early_discard(true, &p, &b));
            for bound in [Unchecked, CpuCapped, PerGroup, PerTile] {
                let a = || checks(&p, Some(bound));
                let z = || checks(&b, Some(bound));
                assert!(mode.select(true, cost, a(), z()));
                assert!(!mode.select(
                    true,
                    cost,
                    a(),
                    CostChecks {
                        compute_group_base: Some((0, 2)),
                        ..z()
                    }
                ));
                assert!(!mode.select(
                    true,
                    cost,
                    a(),
                    CostChecks {
                        compute_group_base: Some((1, 3)),
                        ..z()
                    }
                ));
            }
            let no_base = |bound| CostChecks {
                compute_group_base: None,
                ..checks(&p, bound)
            };
            assert!(mode.select(true, cost, no_base(None), no_base(None)));
            assert!(!mode.select(true, cost, no_base(None), no_base(Some(Unchecked))));
            assert!(!mode.select(true, cost, no_base(Some(PerTile)), no_base(Some(PerGroup))));
        }
    }

    #[test]
    fn d47_early_compute_obeys_alias_write_and_control_policy() {
        use super::CostMode::*;
        let (p, b) = compute_cost_pair(|_, _| {});
        let primary = || super::CostChecks::from_stages(&p, true);
        let base = || super::CostChecks::from_stages(&b, true);
        assert_eq!(
            primary().indirect_count_bound,
            Some(crate::indirect::CountBound::Unchecked)
        );
        assert!(primary().permits_selection());
        assert!(Auto.early_discard(true, &p, &b));
        assert!(ControlCompute.early_discard(true, &p, &b));
        let cost = super::PairCost::classify(&p, &b).unwrap();
        let allowed = |a, b| Auto.select(true, cost, a, b);
        assert!(allowed(primary(), base()));
        assert!(!allowed(
            super::CostChecks {
                has_rr_hook: true,
                ..primary()
            },
            base()
        ));
        assert!(!allowed(
            primary(),
            super::CostChecks {
                has_solarius_hook: true,
                ..base()
            }
        ));
        assert!(!allowed(
            super::CostChecks {
                has_rt_plugin_hook: true,
                ..primary()
            },
            base()
        ));
        assert!(!allowed(
            primary(),
            super::CostChecks {
                has_shadow_atlas_hook: true,
                ..base()
            }
        ));
        assert!(!allowed(
            primary(),
            super::CostChecks {
                compute_group_base: Some((0, 3)),
                ..base()
            }
        ));
        assert!(!Control.early_discard(true, &p, &b));
        assert!(!Off.early_discard(true, &p, &b));
        let (p, b) = compute_cost_pair(|p, b| {
            p.writes_by_address = true;
            b.writes_by_address = true;
        });
        assert!(!ControlCompute.early_discard(true, &p, &b));
        let (p, b) = compute_cost_pair(|_, b| b.used[0].slot += 1);
        assert!(!ControlCompute.early_discard(true, &p, &b));
    }

    #[test]
    fn d47_direct_mega_pairs_only_matching_expensive_graphics_stages() {
        use super::{
            PairCost,
            creation_pins::{Fixture, shader},
        };
        use pegasus_shader::{
            HwStage,
            emit::{PromotedBinding, PromotedKind, SLOT_TABLES},
        };
        use std::sync::Arc;

        let direct_mega_stages = |p: &[super::Stage], b: &[super::Stage]| {
            PairCost::classify(p, b).is_some_and(PairCost::direct_mega)
        };

        let cbv = PromotedBinding {
            table_slot: 0,
            table_dword: 0,
            kind: PromotedKind::Cbv,
            register: 0,
            dxil_shape: 13,
            comp_ty: 256,
            cbv_bytes: 256,
        };
        let texture = PromotedBinding {
            table_dword: 8,
            kind: PromotedKind::Srv,
            dxil_shape: 2,
            comp_ty: 0x409,
            cbv_bytes: 0,
            ..cbv
        };
        let pair = |bindings, uses_list| {
            let mut f = Fixture::new(HwStage::Vs, vec![1; 8]);
            f.promoted = bindings;
            if uses_list {
                f.srvs.push(SLOT_TABLES);
            }
            let mut vs = shader("vertex", "1111111111111111", f, None);
            let mut base = Fixture::new(HwStage::Vs, vec![2; 8]);
            base.srvs.push(SLOT_TABLES);
            let base = shader("vertex", "1111111111111111", base, None);
            Arc::get_mut(&mut vs).unwrap().baseline = Arc::into_inner(base).unwrap().translated;
            let lineup = [(&vs, D3D12_SHADER_VISIBILITY_VERTEX, false)];
            (
                root::Layout::of(&lineup).unwrap().1,
                root::Layout::of_mode(&lineup, true).unwrap().1,
            )
        };
        let (cheap, base) = pair(vec![cbv], false);
        assert!(!direct_mega_stages(&cheap, &base));
        let (listed, base) = pair(vec![cbv], true);
        assert!(direct_mega_stages(&listed, &base));
        let (heavy, base) = pair(
            vec![
                cbv,
                PromotedBinding {
                    table_dword: 8,
                    register: 1,
                    ..cbv
                },
            ],
            false,
        );
        assert!(direct_mega_stages(&heavy, &base));
        let (mut primary, mut paired) = pair(vec![texture], false);
        assert!(direct_mega_stages(&primary, &paired));
        assert!(!direct_mega_stages(&primary, &base));
        assert!(!direct_mega_stages(&primary, &[]));
        paired[0].masked = true;
        assert!(!direct_mega_stages(&primary, &paired));
        paired[0].masked = false;
        paired[0].root_uavs.push((0, 4));
        let guarded = PairCost::classify(&primary, &paired).unwrap();
        assert!(!super::CostMode::Control.discard(false, guarded));
        assert!(!super::CostMode::ControlCompute.discard(true, guarded));
        paired[0].root_uavs.clear();
        primary[0].bind_plan.traces_structures = true;
        assert!(!direct_mega_stages(&primary, &paired));
        primary[0].bind_plan.traces_structures = false;
        paired[0].heap_holds_structures = true;
        assert!(!direct_mega_stages(&primary, &paired));
        let (uav, base) = pair(
            vec![PromotedBinding {
                kind: PromotedKind::Uav,
                ..texture
            }],
            true,
        );
        assert!(!direct_mega_stages(&uav, &base));
    }

    #[test]
    fn borrowed_code_blob_keys_match_copied_code_keys() {
        let a: Vec<u8> = (0..4096u32).map(|n| (n * 31 % 251) as u8).collect();
        let b: Vec<u8> = (0..777u32).map(|n| (n * 7 % 13) as u8).collect();
        let root_bytes = [9u8, 8, 7];
        let gs_bytes = [5u8; 33];

        let scenarios: [(&str, Vec<Option<&[u8]>>, &str); 4] = [
            ("compute", vec![Some(&a)], ""),
            ("graphics", vec![Some(&a), Some(&b)], "state"),
            ("graphics", vec![Some(&a), None], "state"),
            ("mesh triangles", vec![Some(&b), Some(&a)], "mesh state"),
        ];

        for (kind, stages, state) in scenarios {
            let owned: Vec<Vec<u8>> = stages.iter().map(|&c| copy_via_bytecode(c)).collect();
            let mut copied: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            let mut borrowed: Vec<&[u8]> = stages.iter().map(|c| c.unwrap_or_default()).collect();
            assert_eq!(
                blobs::name(kind, &root_bytes, &borrowed, state),
                blobs::name(kind, &root_bytes, &copied, state),
                "{kind}"
            );
            borrowed.push(&gs_bytes);
            copied.push(&gs_bytes);
            assert_eq!(
                blobs::name(kind, &root_bytes, &borrowed, state),
                blobs::name(kind, &root_bytes, &copied, state),
                "{kind} + gs"
            );
        }
        assert_eq!(dxil_slice(None), &[] as &[u8]);
    }

    fn serialize_root_constants(count: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    Num32BitValues: count,
                    ..Default::default()
                },
            },
        };
        let params = [param];
        let desc1 = D3D12_ROOT_SIGNATURE_DESC1 {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            ..Default::default()
        };
        let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: desc1 },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: `params` stays live across serialization; bytes copied before drop.
        unsafe {
            D3D12SerializeVersionedRootSignature(&versioned, &mut blob, None).expect("serialize");
            let b = blob.expect("blob");
            std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                .to_vec()
        }
    }

    fn create_test_device(adapter: Option<&windows::core::IUnknown>) -> ID3D12Device {
        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: Standard D3D12 FL11_0 device creation for test verification.
        unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut dev) }.expect("device");
        dev.expect("device")
    }

    #[test]
    #[ignore = "needs a hardware D3D12 adapter as well as WARP"]
    fn root_signatures_and_device2_cache_isolate_per_device() {
        let hw = create_test_device(None);
        // SAFETY: Standard DXGI WARP adapter enumeration.
        let warp_adapter: IDXGIAdapter = unsafe {
            CreateDXGIFactory1::<IDXGIFactory4>()
                .expect("factory")
                .EnumWarpAdapter()
        }
        .expect("warp");
        let warp = create_test_device(Some(&warp_adapter.cast().expect("IUnknown")));
        assert_ne!(warp.as_raw(), hw.as_raw());

        let four = serialize_root_constants(4);
        let eight = serialize_root_constants(8);
        let r1 = root::shared(&hw, &four).expect("r1");
        let r2 = root::shared(&hw, &four).expect("r2");
        assert_eq!(r1.as_raw(), r2.as_raw());
        let r3 = root::shared(&hw, &eight).expect("r3");
        assert_ne!(r1.as_raw(), r3.as_raw());
        let rw1 = root::shared(&warp, &four).expect("rw1");
        assert_ne!(r1.as_raw(), rw1.as_raw());
        let rw2 = root::shared(&warp, &four).expect("rw2");
        assert_eq!(rw1.as_raw(), rw2.as_raw());

        for _ in 0..2 {
            assert!(root::shared(&hw, b"not a root signature").is_err());
        }

        let d2a = stream::kept_device2(&hw).expect("ID3D12Device2");
        let d2b = stream::kept_device2(&hw).expect("cached");
        assert!(std::ptr::eq(d2a, d2b));
        assert!(stream::kept_device2(&warp).is_none());
    }

    fn make_opaque_gbuffer() -> TitleGraphics {
        let mut g = TitleGraphics::default();
        g.targets.NumRenderTargets = 4;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R10G10B10A2_UNORM;
        g.targets.RTFormats[2] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[3] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.depth.DepthEnable = true.into();
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        g
    }

    #[test]
    fn opaque_gbuffer_shadow_and_integer_rt_passes_allow_reordering() {
        let g = make_opaque_gbuffer();
        let meta = classify_title_graphics(&g, false);
        assert!(!meta.any_blend_enable);
        assert!(meta.depth_write);
        assert!(meta.depth_func_monotonic);
        assert!(!meta.stencil_write);
        assert!(!meta.depth_biased);
        assert!(!meta.has_uav_write);
        assert!(meta.is_strictly_opaque_reorderable());

        let mut depth_only = make_opaque_gbuffer();
        depth_only.targets.NumRenderTargets = 0;
        depth_only.blend.RenderTarget[0].BlendEnable = true.into();
        let shadow_meta = classify_title_graphics(&depth_only, false);
        assert!(!shadow_meta.any_blend_enable);
        assert!(shadow_meta.depth_write);
        assert!(shadow_meta.is_strictly_opaque_reorderable());

        let mut int_target = make_opaque_gbuffer();
        int_target.targets.NumRenderTargets = 1;
        int_target.targets.RTFormats[0] = DXGI_FORMAT_R8_UINT;
        int_target.blend.RenderTarget[0].BlendEnable = true.into();
        let int_meta = classify_title_graphics(&int_target, false);
        assert!(!int_meta.any_blend_enable);
        assert!(int_meta.is_strictly_opaque_reorderable());
    }

    #[test]
    fn hazardous_blend_depth_stencil_bias_or_uav_passes_block_reordering() {
        let mut no_dsv = TitleGraphics::default();
        no_dsv.targets.NumRenderTargets = 1;
        no_dsv.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(!classify_title_graphics(&no_dsv, false).depth_write);
        assert!(!classify_title_graphics(&no_dsv, false).is_strictly_opaque_reorderable());

        let mut always = make_opaque_gbuffer();
        always.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        let always_m = classify_title_graphics(&always, false);
        assert!(always_m.depth_write);
        assert!(!always_m.depth_func_monotonic);
        assert!(!always_m.is_strictly_opaque_reorderable());

        let mut blend0 = make_opaque_gbuffer();
        blend0.blend.RenderTarget[0].BlendEnable = true.into();
        assert!(classify_title_graphics(&blend0, false).any_blend_enable);
        assert!(!classify_title_graphics(&blend0, false).is_strictly_opaque_reorderable());

        let mut indep = make_opaque_gbuffer();
        indep.blend.IndependentBlendEnable = true.into();
        indep.blend.RenderTarget[2].BlendEnable = true.into();
        assert!(classify_title_graphics(&indep, false).any_blend_enable);
        assert!(!classify_title_graphics(&indep, false).is_strictly_opaque_reorderable());

        let mut logic = make_opaque_gbuffer();
        logic.blend.RenderTarget[0].LogicOpEnable = true.into();
        assert!(classify_title_graphics(&logic, false).any_blend_enable);
        assert!(!classify_title_graphics(&logic, false).is_strictly_opaque_reorderable());

        let mut stencil = make_opaque_gbuffer();
        stencil.depth.StencilEnable = true.into();
        stencil.depth.StencilWriteMask = 0xFF;
        assert!(classify_title_graphics(&stencil, false).stencil_write);
        assert!(!classify_title_graphics(&stencil, false).is_strictly_opaque_reorderable());

        let mut bias = make_opaque_gbuffer();
        bias.rasterizer.DepthBias = -4;
        assert!(classify_title_graphics(&bias, false).depth_biased);
        assert!(!classify_title_graphics(&bias, false).is_strictly_opaque_reorderable());

        let mut slope = make_opaque_gbuffer();
        slope.rasterizer.SlopeScaledDepthBias = 1.0;
        assert!(classify_title_graphics(&slope, false).depth_biased);
        assert!(!classify_title_graphics(&slope, false).is_strictly_opaque_reorderable());

        let uav_m = classify_title_graphics(&make_opaque_gbuffer(), true);
        assert!(uav_m.has_uav_write);
        assert!(!uav_m.is_strictly_opaque_reorderable());
    }

    #[test]
    fn dynamic_depth_bias_collapses_four_shadow_variants_while_preserving_describe() {
        let base = make_opaque_gbuffer();
        assert_eq!(base.depth_bias_tuple(), None);
        assert_eq!(base.describe(), base.describe_for_host(false));
        assert_eq!(base.describe(), base.describe_for_host(true));

        let biases = [
            (-100, 0.0f32, 1.5f32),
            (-200, 0.01, 2.5),
            (-400, 0.02, 3.5),
            (-800, 0.05, 5.0),
        ];
        let mut raw_descs = std::collections::HashSet::new();
        let mut host_descs = std::collections::HashSet::new();
        for (db, clamp, slope) in biases {
            let mut g = make_opaque_gbuffer();
            g.rasterizer.DepthBias = db;
            g.rasterizer.DepthBiasClamp = clamp;
            g.rasterizer.SlopeScaledDepthBias = slope;
            assert_eq!(g.depth_bias_tuple(), Some((db as f32, clamp, slope)));
            // `describe()` remains distinct per bias (pinning created-pipelines.bin / drawn-pipelines.txt).
            raw_descs.insert(g.describe());
            assert_eq!(g.describe_for_host(false), g.describe());
            // `describe_for_host(true)` zeroes bias and collapses all 4 cascades into ONE key!
            let collapsed = g.describe_for_host(true);
            assert!(collapsed.ends_with(" dynamic-depth-bias"));
            host_descs.insert(collapsed);
            let r = g.rasterizer_for_host(true);
            assert_eq!(r.DepthBias, 0);
            assert_eq!(r.DepthBiasClamp, 0.0);
            assert_eq!(r.SlopeScaledDepthBias, 0.0);
        }
        assert_eq!(raw_descs.len(), 4);
        assert_eq!(host_descs.len(), 1);
    }

    #[test]
    fn dynamic_depth_bias_sets_flags_on_graphics_desc_and_subobject_streams() {
        let mut g = make_opaque_gbuffer();
        g.rasterizer.DepthBias = -50;
        g.rasterizer.DepthBiasClamp = 0.01;
        g.rasterizer.SlopeScaledDepthBias = 2.0;

        // SAFETY: Test-only non-null sentinel pointer; never dereferenced by descriptor builders.
        let fake_root = std::mem::ManuallyDrop::new(unsafe {
            ID3D12RootSignature::from_raw(0x1000 as *mut std::ffi::c_void)
        });
        let bc = D3D12_SHADER_BYTECODE::default();

        let static_desc =
            super::graphics_desc_with_bias(&fake_root, bc, bc, None, &g, u32::MAX, false);
        assert_eq!(static_desc.Flags, D3D12_PIPELINE_STATE_FLAG_NONE);
        assert_eq!(static_desc.RasterizerState.DepthBias, -50);

        let dyn_desc = super::graphics_desc_with_bias(&fake_root, bc, bc, None, &g, u32::MAX, true);
        assert_eq!(dyn_desc.Flags, D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS);
        assert_eq!(dyn_desc.RasterizerState.DepthBias, 0);
        assert_eq!(dyn_desc.RasterizerState.DepthBiasClamp, 0.0);
        assert_eq!(dyn_desc.RasterizerState.SlopeScaledDepthBias, 0.0);

        // Stream helpers include `FLAGS` subobject ONLY when dynamic depth bias is active.
        let db_static = stream::depth_bounds(&fake_root, &static_desc, g.depth1());
        let db_dyn = stream::depth_bounds(&fake_root, &dyn_desc, g.depth1());
        assert_eq!(db_dyn.bytes().1, db_static.bytes().1 + 8);
        let tail_flag = unsafe {
            let (ptr, len) = db_dyn.bytes();
            let sub_ty = ptr.add(len - 8).cast::<i32>().read_unaligned();
            let sub_val = ptr.add(len - 4).cast::<i32>().read_unaligned();
            (sub_ty, sub_val)
        };
        assert_eq!(
            tail_flag,
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS.0,
                D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS.0
            )
        );

        let mesh_static = stream::mesh_with_bias(&fake_root, bc, bc, &g, u32::MAX, false, false);
        let mesh_dyn = stream::mesh_with_bias(&fake_root, bc, bc, &g, u32::MAX, false, true);
        assert_eq!(mesh_dyn.bytes().1, mesh_static.bytes().1 + 8);
    }

    #[test]
    fn shared_pso_cache_deduplicates_concurrent_builds_and_isolates_devices() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier, Mutex};

        let table: Mutex<Option<super::SharedObjectCache<usize>>> = Mutex::new(None);
        let creates = Arc::new(AtomicUsize::new(0));
        let hits = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));

        // 4 threads simultaneously requesting the same `(device=1, key="shadow")` compile ONCE.
        let results: Vec<Arc<usize>> = std::thread::scope(|s| {
            (0..4)
                .map(|_| {
                    let t = &table;
                    let c = Arc::clone(&creates);
                    let h = Arc::clone(&hits);
                    let b = Arc::clone(&barrier);
                    s.spawn(move || {
                        b.wait();
                        super::cache_get_or_create(
                            t,
                            0x1111,
                            "shadow_key",
                            || {
                                h.fetch_add(1, Ordering::Relaxed);
                            },
                            || -> Result<usize, ()> {
                                std::thread::sleep(std::time::Duration::from_millis(15));
                                Ok(c.fetch_add(1, Ordering::Relaxed) + 100)
                            },
                        )
                        .unwrap()
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|j| j.join().unwrap())
                .collect()
        });
        assert_eq!(creates.load(Ordering::Relaxed), 1);
        assert_eq!(hits.load(Ordering::Relaxed), 3);
        for item in &results {
            assert!(Arc::ptr_eq(&results[0], item));
        }

        // Different device pointer MUST NOT share the cached COM object.
        let other_dev = super::cache_get_or_create(
            &table,
            0x2222,
            "shadow_key",
            || {},
            || -> Result<usize, ()> { Ok(creates.fetch_add(1, Ordering::Relaxed) + 100) },
        )
        .unwrap();
        assert_eq!(creates.load(Ordering::Relaxed), 2);
        assert!(!Arc::ptr_eq(&results[0], &other_dev));

        // Dropping all strong refs evicts the weak entry so the next request rebuilds cleanly.
        drop(results);
        let rebuilt = super::cache_get_or_create(
            &table,
            0x1111,
            "shadow_key",
            || {},
            || -> Result<usize, ()> { Ok(creates.fetch_add(1, Ordering::Relaxed) + 100) },
        )
        .unwrap();
        assert_eq!(creates.load(Ordering::Relaxed), 3);
        assert_eq!(*rebuilt, 102);
    }

    #[test]
    fn nvidia_first_bind_guard_serializes_only_first_bind_and_bypasses_non_nvidia() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        // Non-NVIDIA (`enabled = false`): flag is untouched and calls never serialize.
        let non_nv_flag = AtomicBool::new(false);
        let ran = super::run_first_bind_guarded(false, 0x1000, Some(&non_nv_flag), || 7usize);
        assert_eq!(ran, 7);
        assert!(!non_nv_flag.load(Ordering::Relaxed));

        // NVIDIA (`enabled = true`): concurrent first binds serialize until the first finishes;
        // once `bound_once` is set, subsequent binds run lock-free even if the shard lock is held.
        let flag = Arc::new(AtomicBool::new(false));
        let in_first = Arc::new(AtomicUsize::new(0));
        let overlap_detected = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(4));
        let pso_raw = 0x5555_0000usize;

        std::thread::scope(|s| {
            for _ in 0..4 {
                let f = Arc::clone(&flag);
                let inside = Arc::clone(&in_first);
                let overlap = Arc::clone(&overlap_detected);
                let b = Arc::clone(&start);
                s.spawn(move || {
                    b.wait();
                    super::run_first_bind_guarded(true, pso_raw, Some(&f), || {
                        if !f.load(Ordering::Acquire) {
                            if inside.fetch_add(1, Ordering::SeqCst) != 0 {
                                overlap.store(true, Ordering::SeqCst);
                            }
                            std::thread::sleep(std::time::Duration::from_millis(8));
                            inside.fetch_sub(1, Ordering::SeqCst);
                        }
                    });
                });
            }
        });
        assert!(flag.load(Ordering::Acquire));
        assert!(
            !overlap_detected.load(Ordering::SeqCst),
            "first bind must never execute concurrently on the same PSO"
        );

        // Lock the shard manually and prove subsequent binds still complete immediately (lock-free!).
        let shard = super::first_bind_shard_index(pso_raw);
        let _held = super::FIRST_BIND_LOCKS[shard].lock().unwrap();
        let fast = super::run_first_bind_guarded(true, pso_raw, Some(&flag), || 99usize);
        assert_eq!(fast, 99);
    }

    #[test]
    fn compute_root_only_space2_defers_baseline_fallback_lazily_until_invoked() {
        use std::sync::OnceLock;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Compute root-only (no promoted_table): 0 eager baseline PSOs!
        assert!(!super::needs_eager_baseline_pair(true, true, false));
        // Compute with compact table (opt-in PEGASUS_C6_TABLES=1): keeps eager pair!
        assert!(super::needs_eager_baseline_pair(true, true, true));
        // Graphics promoted (root-only or compact table): keeps eager pair!
        assert!(super::needs_eager_baseline_pair(false, true, false));
        assert!(super::needs_eager_baseline_pair(false, true, true));
        // Non-promoted: never needs a baseline pair.
        assert!(!super::needs_eager_baseline_pair(true, false, false));
        assert!(!super::needs_eager_baseline_pair(false, false, false));

        // Verify lazy OnceLock semantics: 0 builds at publication time, exactly 1 build
        // across concurrent fallback callers if a fallback bind ever triggers.
        let cell: OnceLock<Option<Box<usize>>> = OnceLock::new();
        let build_count = AtomicUsize::new(0);
        // Before any fallback bind: cell is empty (0 baseline PSOs compiled!).
        assert!(cell.get().is_none());
        assert_eq!(build_count.load(Ordering::Relaxed), 0);

        // Simulate 4 threads simultaneously triggering a fallback bind: compiles ONCE.
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let fb = cell
                        .get_or_init(|| {
                            build_count.fetch_add(1, Ordering::Relaxed);
                            Some(Box::new(0xBEEF))
                        })
                        .as_deref()
                        .copied();
                    assert_eq!(fb, Some(0xBEEF));
                });
            }
        });
        assert_eq!(build_count.load(Ordering::Relaxed), 1);
    }
}
