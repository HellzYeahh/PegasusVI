//! Deterministic NVIDIA Windows static-sampler pre-registration.
//!
//! NVIDIA's Windows D3D12 driver assigns internal device-table indices to distinct static
//! samplers in first-creation order and embeds those indices directly into cached PSO blobs
//! (`super::blobs`). Because parallel pipeline workers create root signatures in arbitrary
//! order across runs, a cached PSO loaded on a later run can sample through the wrong slot
//! unless static samplers are pre-registered in a canonical order right after device creation.
//!
//! [`prime`] creates and retains single-sampler root signatures for the title's 27 canonical
//! samplers (25 retail/replacement + 2 Compiler 6.1 `C61_LEAST_TEXEL` min-reduction samplers)
//! on native Windows NVIDIA adapters. [`places`] encodes the resolved slot indices
//! into each pipeline's blob cache key; any previously unseen sampler appends a process-local
//! nonce and marks [`claim_own_run`] so the warm manifest never records an ephemeral key.

use std::cell::Cell;
use std::sync::{Mutex, OnceLock};

use pegasus_shader::emit::StaticSampler as Static;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1, D3D12_COMPARISON_FUNC, D3D12_FILTER, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_FLAGS, D3D12_SHADER_VISIBILITY_ALL, D3D12_STATIC_BORDER_COLOR,
    D3D12_STATIC_SAMPLER_DESC, D3D12_TEXTURE_ADDRESS_MODE, D3D12SerializeRootSignature,
    ID3D12Device, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};
use windows::core::Result as WinResult;

/// Packed 10-dword canonical representation of a `D3D12_STATIC_SAMPLER_DESC`:
/// `[filter, addr_u, addr_v, addr_w, mip_bias_bits, max_aniso, cmp_func, border, min_lod_bits, max_lod_bits]`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct SamplerKey([u32; 10]);

impl SamplerKey {
    fn from_static(samp: &Static) -> Self {
        Self([
            samp.filter,
            samp.address[0],
            samp.address[1],
            samp.address[2],
            samp.mip_lod_bias.to_bits(),
            samp.max_anisotropy,
            samp.comparison,
            samp.border,
            samp.min_lod.to_bits(),
            samp.max_lod.to_bits(),
        ])
    }

    fn to_d3d12(self) -> D3D12_STATIC_SAMPLER_DESC {
        let k = self.0;
        D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER(k[0] as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(k[1] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(k[2] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(k[3] as i32),
            MipLODBias: f32::from_bits(k[4]),
            MaxAnisotropy: k[5],
            ComparisonFunc: D3D12_COMPARISON_FUNC(k[6] as i32),
            BorderColor: D3D12_STATIC_BORDER_COLOR(k[7] as i32),
            MinLOD: f32::from_bits(k[8]),
            MaxLOD: f32::from_bits(k[9]),
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }
    }
}

/// Append-only table of static sampler descriptors used across the title and `shaders/replace`.
/// Slot indices are hashed into cached PSO names, so existing entries must never be reordered.
const CANONICAL_SAMPLERS: [SamplerKey; 27] = [
    SamplerKey([0x15, 3, 3, 3, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x15, 1, 1, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x00, 3, 3, 3, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x14, 3, 3, 3, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x95, 4, 4, 3, 0x0000_0000, 1, 4, 2, 0, 0x4140_0000]),
    SamplerKey([0x15, 4, 4, 3, 0x0000_0000, 1, 1, 2, 0, 0x4140_0000]),
    SamplerKey([0x15, 4, 4, 4, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x00, 1, 1, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x95, 3, 3, 3, 0x0000_0000, 1, 4, 0, 0, 0x4140_0000]),
    SamplerKey([0x14, 1, 1, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x55, 1, 1, 1, 0x0000_0000, 4, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x00, 4, 4, 4, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x15, 3, 1, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x14, 1, 1, 4, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x55, 4, 4, 4, 0x0000_0000, 4, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x14, 4, 4, 4, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x55, 3, 3, 3, 0x0000_0000, 4, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x55, 3, 3, 3, 0x0000_0000, 8, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x55, 1, 1, 1, 0xbfc0_0000, 2, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x15, 4, 4, 4, 0x0000_0000, 1, 1, 2, 0, 0x4140_0000]),
    SamplerKey([0x15, 1, 1, 1, 0xbf00_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x15, 3, 4, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x15, 4, 4, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x00, 4, 4, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    SamplerKey([0x15, 3, 3, 1, 0x0000_0000, 1, 1, 0, 0, 0x4140_0000]),
    // Compiler 6.1 `C61_LEAST_TEXEL` minimum-reduction (`D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR = 0x114`)
    // depth-gather replacement samplers (appended at slots 25..26 to preserve existing blob keys).
    SamplerKey([0x114, 3, 3, 3, 0x0000_0000, 1, 1, 0, 0, 0x0000_0000]),
    SamplerKey([0x114, 4, 4, 1, 0x0000_0000, 1, 1, 0, 0, 0x0000_0000]),
];

const PLACE_PREFIX: &[u8] = b"sampler places";
const NVIDIA_PCI_VENDOR: u32 = 0x10de;

struct SamplerRegistry {
    registered: Vec<SamplerKey>,
    _retained_roots: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 root signatures are thread-safe immutable COM objects and are only retained here.
unsafe impl Send for SamplerRegistry {}

static REGISTRY: OnceLock<Mutex<SamplerRegistry>> = OnceLock::new();

thread_local! {
    static EPHEMERAL_SLOT_USED: Cell<bool> = const { Cell::new(false) };
}

/// Pre-registers the canonical static samplers on native Windows NVIDIA devices so
/// driver-internal sampler indices match across every process invocation.
pub(crate) fn prime(dev: &ID3D12Device) {
    if crate::host::on_wine() || !adapter_is_nvidia(dev) {
        return;
    }

    let mut retained = Vec::with_capacity(CANONICAL_SAMPLERS.len());
    for &key in &CANONICAL_SAMPLERS {
        match compile_single_sampler_root(dev, key) {
            Ok(root_sig) => retained.push(root_sig),
            Err(err) => {
                tracing::warn!(
                    reason = %err,
                    sampler = ?key.0,
                    "NVIDIA static-sampler priming aborted; pipelines with static samplers will use ephemeral keys"
                );
                let _ = REGISTRY.set(Mutex::new(SamplerRegistry {
                    registered: Vec::new(),
                    _retained_roots: retained,
                }));
                return;
            }
        }
    }

    tracing::info!(
        primed_count = retained.len(),
        "primed NVIDIA canonical static-sampler table"
    );
    let _ = REGISTRY.set(Mutex::new(SamplerRegistry {
        registered: CANONICAL_SAMPLERS.to_vec(),
        _retained_roots: retained,
    }));
}

/// Returns the static-sampler slot suffix to append to a pipeline's serialized root-signature key.
///
/// Must be called before creating the pipeline's host root signature so any non-canonical sampler
/// is registered first under the registry lock.
pub(crate) fn places(dev: &ID3D12Device, static_list: &[Static]) -> Vec<u8> {
    if static_list.is_empty() {
        return Vec::new();
    }
    let Some(lock) = REGISTRY.get() else {
        return Vec::new();
    };

    let mut reg = lock.lock().unwrap_or_else(|p| p.into_inner());
    let mut encoded = Vec::with_capacity(PLACE_PREFIX.len() + static_list.len() * 4);
    encoded.extend_from_slice(PLACE_PREFIX);

    for samp in static_list {
        let key = SamplerKey::from_static(samp);
        let slot_idx = match reg.registered.iter().position(|existing| *existing == key) {
            Some(idx) => idx,
            None => {
                tracing::warn!(
                    sampler = ?key.0,
                    "unlisted static sampler encountered; PSO blob key scoped to current process"
                );
                match compile_single_sampler_root(dev, key) {
                    Ok(root_sig) => reg._retained_roots.push(root_sig),
                    Err(err) => {
                        tracing::warn!(reason = %err, "failed registering unlisted static sampler")
                    }
                }
                reg.registered.push(key);
                reg.registered.len() - 1
            }
        };

        encoded.extend_from_slice(&(slot_idx as u32).to_le_bytes());
        if CANONICAL_SAMPLERS.get(slot_idx) != Some(&key) {
            encoded.extend_from_slice(&process_nonce().to_le_bytes());
            EPHEMERAL_SLOT_USED.set(true);
        }
    }
    encoded
}

/// Consumes and returns whether the calling thread emitted an ephemeral process-scoped sampler key.
#[inline]
pub(crate) fn claim_own_run() -> bool {
    EPHEMERAL_SLOT_USED.replace(false)
}

/// Returns a deterministic compile-time digest of the canonical static-sampler table.
///
/// Unlike [`order_identity`], this does not depend on whether GPU device initialization
/// has called [`prime`], so `pegasus.exe shader-abi` and live runtime manifest checks
/// always agree on the static shader/pipeline ABI digest.
#[inline]
pub(crate) fn canonical_table_digest() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"pegasus-canonical-samplers-v1");
    h.update(&(CANONICAL_SAMPLERS.len() as u64).to_le_bytes());
    for entry in &CANONICAL_SAMPLERS {
        for word in entry.0 {
            h.update(&word.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

/// Returns the static-sampler ordering identity tag embedded into the warm manifest digest.
#[inline]
pub(crate) fn order_identity() -> &'static [u8] {
    match REGISTRY.get() {
        None => UNORDERED,
        Some(lock) => {
            let registry = lock.lock().unwrap_or_else(|p| p.into_inner());
            match registry.registered.starts_with(&CANONICAL_SAMPLERS) {
                true => TITLE_ORDER,
                false => RUN_ORDER,
            }
        }
    }
}

/// The tags [`order_identity`] gives: no registry (not NVIDIA on Windows), the
/// title's samplers in their canonical places, or places of this run's own.
const UNORDERED: &[u8] = b"unordered";
const TITLE_ORDER: &[u8] = b"title places";
const RUN_ORDER: &[u8] = b"this run's places";

fn process_nonce() -> u128 {
    static NONCE: OnceLock<u128> = OnceLock::new();
    *NONCE.get_or_init(|| {
        let nanos = std::time::UNIX_EPOCH
            .elapsed()
            .map_or(0u128, |dur| dur.as_nanos());
        nanos ^ (u128::from(std::process::id()) << 96)
    })
}

fn adapter_is_nvidia(dev: &ID3D12Device) -> bool {
    // SAFETY: valid live ID3D12Device; DXGI factory and adapter lookups are standard COM calls.
    unsafe {
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0));
        let adapter =
            factory.and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(dev.GetAdapterLuid()));
        let desc = adapter.and_then(|a| a.GetDesc1());
        desc.is_ok_and(|info| info.VendorId == NVIDIA_PCI_VENDOR)
    }
}

fn compile_single_sampler_root(
    dev: &ID3D12Device,
    key: SamplerKey,
) -> WinResult<ID3D12RootSignature> {
    let only = [key.to_d3d12()];
    let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 0,
        pParameters: std::ptr::null(),
        NumStaticSamplers: only.len() as u32,
        pStaticSamplers: only.as_ptr(),
        Flags: D3D12_ROOT_SIGNATURE_FLAGS(0),
    };
    // SAFETY: `only` outlives serialization and the resulting blob slice is read before drop.
    unsafe {
        let mut serialized: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(
            &rs_desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut serialized,
            None,
        )?;
        let blob = serialized.ok_or_else(windows::core::Error::empty)?;
        let raw =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let seh_on = super::seh_guard::is_guard_enabled_for(adapter_is_nvidia(dev));
        super::seh_guard::create_root_signature_guarded(
            "CreateRootSignature(sampler_prime)",
            seh_on,
            || dev.CreateRootSignature(0, raw),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_static_sampler(key: SamplerKey) -> Static {
        let k = key.0;
        Static {
            filter: k[0],
            address: [k[1], k[2], k[3]],
            mip_lod_bias: f32::from_bits(k[4]),
            max_anisotropy: k[5],
            comparison: k[6],
            border: k[7],
            min_lod: f32::from_bits(k[8]),
            max_lod: f32::from_bits(k[9]),
        }
    }

    #[test]
    fn canonical_sampler_entries_are_unique_and_round_trip() {
        let unique: std::collections::HashSet<SamplerKey> =
            CANONICAL_SAMPLERS.into_iter().collect();
        assert_eq!(unique.len(), CANONICAL_SAMPLERS.len());
        for &entry in &CANONICAL_SAMPLERS {
            let unpacked = to_static_sampler(entry);
            assert_eq!(SamplerKey::from_static(&unpacked), entry);
        }
    }

    #[test]
    #[ignore = "requires a native Windows NVIDIA D3D12 adapter"]
    fn primed_nvidia_sampler_slots_match_canonical_indices() {
        let dev = &crate::host::host().expect("host device initialized").device;
        if crate::host::on_wine() || !adapter_is_nvidia(dev) {
            assert_eq!(order_identity(), UNORDERED);
            return;
        }
        assert_eq!(order_identity(), TITLE_ORDER, "canonical places");
        claim_own_run();

        for (idx, &entry) in CANONICAL_SAMPLERS.iter().enumerate() {
            let encoded = places(dev, &[to_static_sampler(entry)]);
            let mut expect = PLACE_PREFIX.to_vec();
            expect.extend_from_slice(&(idx as u32).to_le_bytes());
            assert_eq!(encoded, expect);
            assert!(!claim_own_run(), "no ephemeral key");
        }

        let mut novel = CANONICAL_SAMPLERS[0];
        novel.0[4] = 0.25f32.to_bits();
        let novel_encoded = places(dev, &[to_static_sampler(novel)]);
        assert_eq!(novel_encoded.len(), PLACE_PREFIX.len() + 4 + 16);
        assert!(claim_own_run(), "an ephemeral key");
        assert!(!claim_own_run(), "no ephemeral key");
        assert_eq!(novel_encoded, places(dev, &[to_static_sampler(novel)]));
        assert!(claim_own_run(), "an ephemeral key");
        assert!(places(dev, &[]).is_empty());
        assert!(!claim_own_run(), "no ephemeral key");
        assert_eq!(order_identity(), TITLE_ORDER, "canonical places");
    }
}
