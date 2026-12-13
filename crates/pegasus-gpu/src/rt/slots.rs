//! View-heap slots that hold a structure view.
//!
//! Some programs pick their structure from the view heap by an index they read from memory. The
//! host slot at the same index as such a title slot shows the host top level at the view's
//! address. A top level's name is its card address and never changes, so a slot shows the empty
//! top level until the first build at that name has run ([`Reshow`], once per top level) and that
//! address from then on. Later builds are in place and only change what the slot keeps alive
//! ([`shown_built`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, Once};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};

/// HostStructure views carry no format.
const NO_FORMAT: DXGI_FORMAT = DXGI_FORMAT_UNKNOWN;

use super::device::made;
use super::records::{BottomKeep, keep_holds, keep_span, map_read};
use super::tallies::{Bound, SlotEvent};
use crate::descriptor::host::MirrorCause;
use crate::host::HostList;
use crate::sparse::ChunkHold;

/// A top level as a slot shows it: what keeps it and its bottom levels alive while shown.
#[derive(Clone)]
pub(super) struct Shown {
    buffer: ID3D12Resource,
    gpu: u64,
    mapping: Option<Arc<ChunkHold>>,
    keeps: Option<Arc<BottomKeep>>,
}

/// One host slot: the name of the top level its title view points at, and what it shows
/// (`None`: written as a null view before the host side was ready).
struct SlotView {
    top_name: u64,
    showing: Option<Shown>,
}

#[derive(Default)]
struct SlotBook {
    /// By the title slot's descriptor handle.
    views: HashMap<u64, SlotView>,
    /// By top-level name, the newest top level whose build has finished running.
    finished: HashMap<u64, Shown>,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for SlotBook {}

static SLOT_BOOK: Mutex<Option<SlotBook>> = Mutex::new(None);

/// The registry, made on first use.
fn with_registry<R>(work: impl FnOnce(&mut SlotBook) -> R) -> R {
    let mut guard: MutexGuard<'_, Option<SlotBook>> =
        SLOT_BOOK.lock().unwrap_or_else(|e| e.into_inner());
    work(guard.get_or_insert_with(SlotBook::default))
}

/// The empty top level as a slot shows it; `None` before the host side is made.
fn empty_shown() -> Option<Shown> {
    let setup = made()?;
    Some(Shown {
        buffer: setup.empty.resource.clone(),
        gpu: setup.empty.gpu,
        mapping: None,
        keeps: None,
    })
}

/// Writes host slot `at` for title slot `handle`, whose structure view names the top level
/// `title`: a view of the newest top level finished there, else of the empty one. Returns what
/// the slot keeps alive; `None` before the host side is ready, in which case the slot is left
/// null and made again at the first bind of a program that reads it.
pub(crate) fn show(
    title_slot: u64,
    top_name: u64,
    host_slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<ID3D12Resource> {
    with_registry(|registry| {
        let Some(shown) = registry
            .finished
            .get(&top_name)
            .cloned()
            .or_else(empty_shown)
        else {
            SlotEvent::MadeUnready.note();
            registry.views.insert(
                title_slot,
                SlotView {
                    top_name,
                    showing: None,
                },
            );
            return None;
        };
        const AS_VIEW: D3D12_SRV_DIMENSION = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        let location = shown.gpu;
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: NO_FORMAT,
            ViewDimension: AS_VIEW,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                    Location: location,
                },
            },
        };
        let host = crate::host::host()?;
        // SAFETY: a slot of the layer's heap; a structure view names no resource.
        unsafe {
            host.device
                .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&view), host_slot)
        };
        crate::shows::wrote(host_slot, None, "as a view of a host top level");
        let kept = shown.buffer.clone();
        let before = registry.views.insert(
            title_slot,
            SlotView {
                top_name,
                showing: Some(shown),
            },
        );
        // What the slot showed before goes once the work running now has finished.
        if let Some(old) = before.and_then(|v| v.showing) {
            crate::host::retire(old);
        }
        Some(kept)
    })
}

/// The top level named `name` was just recorded as built on `list` into card address `gpu`.
/// On its first build the slots of `name` switch to it once `list`'s submission has finished
/// ([`Reshow`]) and show the empty top level until then; on a rebuild in place they only swap
/// what they keep alive for what the new build holds.
pub(super) fn shown_built(
    list: &HostList,
    name: u64,
    resource: &ID3D12Resource,
    gpu: u64,
    mapping: &Option<Arc<ChunkHold>>,
    keeps: &Option<Arc<BottomKeep>>,
) {
    let rebuilt = with_registry(|registry| {
        if registry.finished.get(&name).is_none_or(|f| f.gpu != gpu) {
            return false;
        }
        // The bottom levels of the previous build go once the work running now has finished; a
        // list that binds these slots keeps them as well (`heap_structures`).
        let slot_copies = registry
            .views
            .values_mut()
            .filter(|v| v.top_name == name)
            .filter_map(|v| v.showing.as_mut());
        for shown in registry
            .finished
            .get_mut(&name)
            .into_iter()
            .chain(slot_copies)
            .filter(|shown| shown.gpu == gpu)
        {
            if let Some(old) = std::mem::replace(&mut shown.keeps, keeps.clone()) {
                crate::host::retire(old);
            }
            if let Some(old) = std::mem::replace(&mut shown.mapping, mapping.clone()) {
                crate::host::retire(old);
            }
        }
        true
    });
    if rebuilt {
        return;
    }
    let first = Shown {
        buffer: resource.clone(),
        gpu,
        mapping: mapping.clone(),
        keeps: keeps.clone(),
    };
    list.defer_host(move || {
        SlotEvent::RemakeQueued.note();
        crate::host::retire(Reshow {
            top_name: name,
            pending: Some(first.clone()),
        });
    });
}

/// Dropped by the retire queue once the submission that first built the top level `top_name` has
/// finished: from then on the slots of that name show it. `crate::host` relies on this drop doing
/// its work without holding any lock of the retire queue.
struct Reshow {
    top_name: u64,
    pending: Option<Shown>,
}

impl Drop for Reshow {
    fn drop(&mut self) {
        let Some(now) = self.pending.take() else {
            return;
        };
        SlotEvent::RemakeRan.note();
        let name = self.top_name;
        let gpu = now.gpu;
        let behind: Vec<u64> = with_registry(|registry| {
            if let Some(old) = registry.finished.insert(name, now) {
                crate::host::retire(old);
            }
            let outdated = |v: &SlotView| {
                v.top_name == name && v.showing.as_ref().is_none_or(|s| s.gpu != gpu)
            };
            registry
                .views
                .iter()
                .filter(|(_, v)| outdated(v))
                .map(|(&handle, _)| handle)
                .collect()
        });
        // A slot the title has since written with another view leaves the registry; the rest
        // are written again (which comes back through `show`, so no lock is held here).
        let (rewrite, dropped): (Vec<u64>, Vec<u64>) = behind
            .into_iter()
            .partition(|&handle| crate::descriptor::structure_view_at(handle) == Some(name));
        forget(&dropped);
        for handle in rewrite {
            crate::descriptor::remake(handle, MirrorCause::Write);
        }
    }
}

/// Takes the slots `handles` out of the registry, retiring what they showed.
fn forget(handles: &[u64]) {
    if !handles.is_empty() {
        with_registry(|registry| {
            for handle in handles {
                if let Some(old) = registry.views.remove(handle).and_then(|v| v.showing) {
                    crate::host::retire(old);
                }
            }
        });
    }
}

/// The top level named `name` ended: slots stop treating it as finished. What they show stays
/// until the title writes them again.
pub(super) fn top_ended(name: u64) {
    // The registry stays locked while the old entry is retired, as it always was: whether the
    // retire queue can drop it on the spot is not known.
    let mut book = SLOT_BOOK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = book.as_mut().and_then(|r| r.finished.remove(&name)) {
        crate::host::retire(old);
    }
}

/// At the bind of a program that picks structures from the view heap (`shader_replace`, a
/// `.views` file's `heap` line) on `list`: slots made before the host side was ready are made
/// now, and the list keeps alive what every slot shows plus the structure standing at each
/// slot's name (an in-place rebuild changes what a top level holds). False before the host side
/// is ready: the dispatch is dropped and counted for `hash`.
pub(crate) fn heap_structures(bind_list: &HostList, program: &str) -> bool {
    let Some(_) = made() else {
        Bound::DroppedUnready.note(program);
        return false;
    };
    bind_list.mark_reads_rt();
    SlotEvent::Dispatches.note();
    // Slots the title has written with another view since are let go.
    let named: Vec<(u64, u64)> = with_registry(|registry| {
        registry
            .views
            .iter()
            .map(|(&h, v)| (h, v.top_name))
            .collect()
    });
    let moved_on: Vec<u64> = named
        .iter()
        .filter(|&&(handle, name)| crate::descriptor::structure_view_at(handle) != Some(name))
        .map(|&(handle, _)| handle)
        .collect();
    // One lock for letting those go and finding the slots still null.
    let null_slots: Vec<u64> = with_registry(|registry| {
        for handle in &moved_on {
            if let Some(old) = registry.views.remove(handle).and_then(|v| v.showing) {
                crate::host::retire(old);
            }
        }
        registry
            .views
            .iter()
            .filter(|(_, v)| v.showing.is_none())
            .map(|(&handle, _)| handle)
            .collect()
    });
    for handle in null_slots {
        crate::descriptor::remake(handle, MirrorCause::Write);
    }
    let mut names: Vec<u64> = Vec::new();
    let showing = with_registry(|registry| {
        let mut shown_count = 0;
        for view in registry.views.values() {
            if let Some(shown) = &view.showing {
                shown_count += 1;
                bind_list.keep(&shown.buffer);
                keep_span(bind_list, &shown.mapping);
                if let Some(holds) = &shown.keeps {
                    keep_holds(bind_list, holds);
                }
            }
            if !names.contains(&view.top_name) {
                names.push(view.top_name);
            }
        }
        shown_count
    });
    if let Some(records) = map_read().as_ref() {
        for structure in names
            .iter()
            .filter_map(|name| records.get(name))
            .filter(|s| s.is_top)
        {
            bind_list.keep(&structure.buffer);
            keep_span(bind_list, &structure.mapping);
            if let Some(holds) = &structure.keep {
                keep_holds(bind_list, holds);
            }
        }
    }
    if showing == 0 {
        SlotEvent::NoneShown.note();
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                hash = program,
                "host ray tracing: a program that picks structures from the view heap runs while no slot shows a \
                 structure of the layer's"
            );
        });
    }
    true
}

/// Slots showing a host top level, slots showing the empty one, then the [`SlotEvent`] totals.
#[cfg(feature = "diagnostics")]
pub(super) fn heap_counts() -> [u64; 7] {
    let empty_gpu = made().map(|setup| setup.empty.gpu);
    let mut showing_host = 0;
    let mut showing_empty = 0;
    with_registry(|registry| {
        for shown in registry.views.values().filter_map(|v| v.showing.as_ref()) {
            *if Some(shown.gpu) == empty_gpu {
                &mut showing_empty
            } else {
                &mut showing_host
            } += 1;
        }
    });
    let [remakes_queued, ran, unready, dispatches, none_shown] = SlotEvent::totals();
    [
        showing_host,
        showing_empty,
        remakes_queued,
        ran,
        unready,
        dispatches,
        none_shown,
    ]
}
