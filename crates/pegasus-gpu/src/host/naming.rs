//! Names on host objects, for the reports that name what a fault hit, and
//! what heap a resource lives in.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface};

use super::dred_on;

/// Whether NVIDIA's Aftermath is asked for (`crate::aftermath`). Only a
/// build with the `aftermath` feature has it; every other build says no.
#[cfg(feature = "aftermath")]
pub(super) use crate::aftermath::wanted as aftermath_wanted;

#[cfg(not(feature = "aftermath"))]
pub(super) fn aftermath_wanted() -> bool {
    false
}

/// Whether host objects get names. They do when a report will use them:
/// device-removed data (`PEGASUS_D3D12_DRED`), whose page-fault report names
/// the allocations at the address; Aftermath (the `aftermath` feature),
/// whose dump names the resource the address lay in, alive or destroyed; or
/// `PEGASUS_NAME_OBJECTS` in any build, for dumps taken by tools outside
/// the program (Nsight's crash-dump monitor; under vkd3d-proton the names
/// reach the driver only with `debug_utils` in `VKD3D_CONFIG`).
pub(crate) fn naming_on() -> bool {
    static NAMING: OnceLock<bool> = OnceLock::new();
    *NAMING.get_or_init(|| {
        let asked = || pegasus_core::env::var_os("PEGASUS_NAME_OBJECTS").is_some();
        dred_on() || aftermath_wanted() || asked()
    })
}

/// Gives `object` the name `text` makes, when names are on ([`naming_on`]).
/// The text is not made otherwise.
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if !naming_on() {
        return;
    }
    let Ok(named) = object.cast::<ID3D12Object>() else {
        return;
    };
    // SAFETY: a plain call on a live object.
    let _ = unsafe { named.SetName(&HSTRING::from(text())) };
}

/// What a heap of the given type, memory pool and CPU page property is
/// called in diagnostics: the pool (L0 the PC's memory, L1 the card's) and
/// the page property are only said for a custom heap.
#[cfg(any(test, feature = "diagnostics"))]
fn heap_words(
    kind: D3D12_HEAP_TYPE,
    pool: D3D12_MEMORY_POOL,
    page: D3D12_CPU_PAGE_PROPERTY,
) -> String {
    let named = [
        (D3D12_HEAP_TYPE_DEFAULT, "default"),
        (D3D12_HEAP_TYPE_UPLOAD, "upload (PC memory)"),
        (D3D12_HEAP_TYPE_READBACK, "readback (PC memory)"),
        (D3D12_HEAP_TYPE_GPU_UPLOAD, "gpu-upload (card memory)"),
    ];
    if let Some(&(_, words)) = named.iter().find(|(known, _)| *known == kind) {
        return words.to_owned();
    }
    if kind != D3D12_HEAP_TYPE_CUSTOM {
        return format!("type {}", kind.0);
    }
    let pools = [
        (D3D12_MEMORY_POOL_L0, "L0 (PC memory)"),
        (D3D12_MEMORY_POOL_L1, "L1 (card memory)"),
    ];
    let pages = [
        (D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, "not-available"),
        (D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, "write-combine"),
        (D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, "write-back"),
    ];
    let look_up = |table: &[(i32, &'static str)], key: i32, otherwise| {
        table
            .iter()
            .find(|&&(known, _)| known == key)
            .map_or(otherwise, |&(_, words)| words)
    };
    let pool = look_up(&pools.map(|(k, w)| (k.0, w)), pool.0, "pool unknown");
    let page = look_up(&pages.map(|(k, w)| (k.0, w)), page.0, "unknown");
    format!("custom {pool} cpu-page {page}")
}

/// The heap `resource` was made in, as the device reports it
/// (diagnostics); see [`heap_words`].
#[cfg(feature = "diagnostics")]
pub(crate) fn memory_kind_of(resource: &ID3D12Resource) -> String {
    let mut props = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: asks a live resource about its heap; nothing else is read.
    match unsafe { resource.GetHeapProperties(Some(&mut props), None) } {
        Ok(()) => heap_words(
            props.Type,
            props.MemoryPoolPreference,
            props.CPUPageProperty,
        ),
        Err(_) => "heap unknown (reserved?)".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heaps_are_described_by_type_then_pool_and_page() {
        let none = (D3D12_MEMORY_POOL_UNKNOWN, D3D12_CPU_PAGE_PROPERTY_UNKNOWN);
        let say = |kind, (pool, page)| heap_words(kind, pool, page);
        assert_eq!(say(D3D12_HEAP_TYPE_DEFAULT, none), "default");
        assert_eq!(say(D3D12_HEAP_TYPE_UPLOAD, none), "upload (PC memory)");
        assert_eq!(say(D3D12_HEAP_TYPE_READBACK, none), "readback (PC memory)");
        assert_eq!(
            say(D3D12_HEAP_TYPE_GPU_UPLOAD, none),
            "gpu-upload (card memory)"
        );
        assert_eq!(say(D3D12_HEAP_TYPE(9), none), "type 9");
        assert_eq!(
            say(
                D3D12_HEAP_TYPE_CUSTOM,
                (D3D12_MEMORY_POOL_L0, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK)
            ),
            "custom L0 (PC memory) cpu-page write-back"
        );
        assert_eq!(
            say(
                D3D12_HEAP_TYPE_CUSTOM,
                (D3D12_MEMORY_POOL_L1, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE)
            ),
            "custom L1 (card memory) cpu-page write-combine"
        );
        assert_eq!(
            say(
                D3D12_HEAP_TYPE_CUSTOM,
                (D3D12_MEMORY_POOL_L1, D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE)
            ),
            "custom L1 (card memory) cpu-page not-available"
        );
        assert_eq!(
            say(D3D12_HEAP_TYPE_CUSTOM, none),
            "custom pool unknown cpu-page unknown"
        );
    }
}
