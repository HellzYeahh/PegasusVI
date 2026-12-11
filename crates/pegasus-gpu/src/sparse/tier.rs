//! The device's tiled resources tier, asked once, which decides whether buffers are reserved
//! at all.

use std::sync::atomic::{AtomicI32, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_TILED_RESOURCES_TIER_1,
    ID3D12Device,
};

/// The tier once asked; below 0 until then.
static TIER_SEEN: AtomicI32 = AtomicI32::new(-1);

/// The tier as known so far (below 0 when not asked yet).
#[cfg(feature = "diagnostics")]
pub(super) fn known() -> i32 {
    TIER_SEEN.load(Relaxed)
}

/// The device's tiled resources tier; 0 where the query fails, or where `PEGASUS_RT_WHOLE` asks
/// for whole buffers.
pub(super) fn of(device: &ID3D12Device) -> i32 {
    match TIER_SEEN.load(Relaxed) {
        seen if seen >= 0 => seen,
        _ => probe(device),
    }
}

/// Asks the device for its tier, says what follows from it, and keeps it.
fn probe(device: &ID3D12Device) -> i32 {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a feature query into a struct of the size given.
    let queried = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            std::ptr::from_mut(&mut options).cast(),
            std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    };
    let found = match queried {
        Ok(()) => options.TiledResourcesTier.0,
        Err(_) => 0,
    };
    let tiled = found >= D3D12_TILED_RESOURCES_TIER_1.0;
    // `PEGASUS_RT_WHOLE` makes these buffers whole whatever the device offers, for frame
    // captures: a replay rebuilds the structures in buffers it maps itself, and replaying a
    // capture with reserved buffers once stopped the card inside a structure build (NVIDIA
    // Nsight Graphics 2026.4 under Proton; whether the mappings caused it is not known).
    if tiled && pegasus_core::env::var_os("PEGASUS_RT_WHOLE").is_some() {
        tracing::info!(
            tier = found,
            "PEGASUS_RT_WHOLE: ray tracing's structure memory and positions' pool are whole \
             buffers even though the host device has tiled resources"
        );
        TIER_SEEN.store(0, Relaxed);
        return 0;
    }
    TIER_SEEN.store(found, Relaxed);
    if tiled {
        tracing::info!(
            tier = found,
            "tiled resources on the host device: ray tracing's structure memory and positions' \
             pool are reserved buffers mapped where used, and from tier 2 the streamed \
             geometry's buffers too"
        );
    } else {
        tracing::warn!(
            tier = found,
            "the host device has no tiled resources: ray tracing's structure memory, its \
             positions' pool and the streamed geometry's buffers are all whole buffers"
        );
    }
    found
}
