//! Physical owners shared with the allocation sites. A generation may have
//! multiple, unrelated texture copies at one title address. Never resolve one
//! owner's copy through another owner's address.
use std::sync::atomic::AtomicBool;

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Buffer,
    Texture,
    Shelf,
}

pub(super) struct Info {
    kind: Kind,
    gpu_va: u64,
    used: AtomicBool,
}

// Only the owning site has typed access. The book keeps that exact allocation
// alive, including its slab, twin, layout and synchronization state.
pub(super) trait Pin: Send + Sync {
    fn info(&self) -> &Info;
}

struct Allocation<T> {
    value: T,
    info: Info,
}

impl<T: Send + Sync> Pin for Allocation<T> {
    fn info(&self) -> &Info {
        &self.info
    }
}

impl<T> Allocation<T> {
    fn new(kind: Kind, gpu_va: u64, value: T) -> Arc<Self> {
        Arc::new(Self {
            value,
            info: Info {
                kind,
                gpu_va,
                used: AtomicBool::new(false),
            },
        })
    }

    fn get(&self, use_now: bool) -> &T {
        if use_now && !self.info.used.load(Ordering::Relaxed) {
            self.info.used.store(true, Ordering::Relaxed);
        }
        &self.value
    }
}

/// One typed owner. No raw COM identity or AddRef is needed to pin it.
/// The existing host/list lifetime remains valid even after supersession.
pub(crate) struct Binding<T: Send + Sync + 'static> {
    value: Arc<Allocation<T>>,
    handle: NativeHandle,
}

impl<T: Send + Sync + 'static> Binding<T> {
    pub(crate) fn new(kind: Kind, gpu_va: u64, value: T, handle: NativeHandle) -> Self {
        let mut binding = Self {
            value: Allocation::new(kind, gpu_va, value),
            handle: NativeHandle::INVALID,
        };
        binding.link(handle);
        binding
    }

    pub(crate) fn link(&mut self, handle: NativeHandle) {
        if self.handle == handle {
            return;
        }
        if self.handle.is_valid() {
            crate::native_book::global_book().detach(
                self.handle,
                self.value.clone(),
                crate::native_book::global_retire_ring(),
            );
            self.handle = NativeHandle::INVALID;
        }
        if handle.is_valid() && crate::native_book::global_book().attach(handle, self.value.clone())
        {
            self.handle = handle;
        }
    }

    pub(crate) fn get(&self, use_now: bool) -> &T {
        self.value.get(use_now)
    }

    pub(crate) fn handle(&self) -> NativeHandle {
        self.handle
    }
}

// Read-only inspection (e.g. GetDesc) is not a use.
impl<T: Send + Sync + 'static> std::ops::Deref for Binding<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.get(false)
    }
}

impl<T: Send + Sync + 'static> Drop for Binding<T> {
    fn drop(&mut self) {
        self.link(NativeHandle::INVALID);
    }
}

#[derive(Default)]
pub(in crate::native_book) struct PhysicalStats {
    pub eligible: u64,
    pub backed: u64,
    pub used: u64,
    pub buffers: u64,
    pub textures: u64,
    pub shelves: u64,
    // Mutually exclusive missing backing classes, counted per live generation.
    pub missing_shadow: u64,
    pub missing_texture: u64,
    pub missing_shared: u64,
    pub missing_readback: u64,
    pub missing_shelf: u64,
    pub unused_shelves: u64,
}

impl HandleSlot {
    pub(super) fn physical_va(&self) -> u64 {
        // Textures have no linear GPU VA. Multiple aliases do not establish
        // a unique linear address, even if one of them is a buffer.
        match self.pins.as_slice() {
            [one] if self.texture_owners == 0 => one.info().gpu_va,
            _ => self.gpu_va,
        }
    }
}

impl NativeResourceBook {
    fn attach(&self, handle: NativeHandle, pin: Arc<dyn Pin>) -> bool {
        let (idx, local) = slot_shard_and_local(handle.id);
        let mut shard = self.core.slot_shards[idx]
            .inner
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let Some(slot) = shard.slots.get_mut(local) else {
            return false;
        };
        if slot.state != SlotState::Live
            || slot.generation != handle.generation
            || slot.purpose == ResourcePurpose::CpuOnly
        {
            return false;
        }
        let eligible = match pin.info().kind {
            Kind::Texture => slot.texture_owners > 0 && !slot.host_shelf,
            Kind::Buffer => slot.address_owner && !slot.host_shelf && pin.info().gpu_va != 0,
            Kind::Shelf => slot.address_owner && slot.host_shelf,
        };
        if !eligible {
            return false;
        }
        slot.pins.push(pin);
        true
    }

    fn detach(&self, handle: NativeHandle, pin: Arc<dyn Pin>, ring: &MultiQueueRetireRing) {
        let (idx, local) = slot_shard_and_local(handle.id);
        let (ticket, removed) = {
            let mut shard = self.core.slot_shards[idx]
                .inner
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let Some(slot) = shard.slots.get_mut(local) else {
                return;
            };
            if slot.state != SlotState::Live || slot.generation != handle.generation {
                return;
            }
            let Some(i) = slot.pins.iter().position(|p| Arc::ptr_eq(p, &pin)) else {
                return;
            };
            (slot.release_ticket, slot.pins.swap_remove(i))
        };
        // Final retirement already took its pins. A partial release must
        // honor earlier owners' tickets without stranding the other aliases.
        if !ticket.is_immediate() {
            ring.enqueue(
                ticket,
                crate::native_book::RetirePayload::Custom(Box::new(removed)),
            );
        }
    }

    /// Once per telemetry interval. No counters or locks on repeated binds.
    pub(in crate::native_book) fn physical_stats(&self) -> PhysicalStats {
        let mut stats = PhysicalStats::default();
        for shard in &self.core.slot_shards {
            let shard = shard.inner.read().unwrap_or_else(|e| e.into_inner());
            for slot in &shard.slots {
                if slot.state != SlotState::Live || slot.purpose == ResourcePurpose::CpuOnly {
                    continue;
                }
                stats.eligible += 1;
                if slot.pins.is_empty() && slot.resource.is_none() {
                    // Inspect only the generation already under the shard lock. Looking
                    // up a shadow here would invert the table -> book lock order.
                    if slot.host_shelf {
                        stats.missing_shelf += 1;
                    } else if slot.texture_owners > 0 && slot.address_owner {
                        stats.missing_shared += 1;
                    } else if slot.texture_owners > 0 {
                        stats.missing_texture += 1;
                    } else if slot.purpose == ResourcePurpose::Readback {
                        stats.missing_readback += 1;
                    } else {
                        stats.missing_shadow += 1;
                    }
                    continue;
                }
                stats.backed += 1;
                let mut used = false;
                for pin in &slot.pins {
                    let info = pin.info();
                    used |= info.used.load(Ordering::Relaxed);
                    match info.kind {
                        Kind::Buffer => stats.buffers += 1,
                        Kind::Texture => stats.textures += 1,
                        Kind::Shelf => stats.shelves += 1,
                    }
                }
                stats.used += u64::from(used);
                stats.unused_shelves += u64::from(slot.host_shelf && !used);
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_book::{HeapBacking, NativeEntryDesc, QueueKind};

    fn desc(size: u64) -> NativeEntryDesc {
        NativeEntryDesc::new(
            0x2000_0000,
            size,
            ResourcePurpose::GpuOnly,
            HeapBacking::Default,
            true,
            0,
            0,
            "test",
        )
    }

    #[test]
    fn d47_missing_backing_is_counted_once_per_live_generation() {
        let book = NativeResourceBook::new(true);
        let shadow = book.register(desc(4096));
        assert_eq!(book.physical_stats().missing_shadow, 1);
        let texture = book.register_texture(desc(4096), NativeHandle::INVALID);
        assert_eq!(shadow, texture);
        let shared = book.physical_stats();
        assert_eq!((shared.missing_shadow, shared.missing_shared), (0, 1));
        let ring = MultiQueueRetireRing::new();
        assert!(
            book.retire_by_va(0x2000_0000, FenceTicket::EMPTY, &ring)
                .is_none()
        );
        assert_eq!(book.physical_stats().missing_texture, 1);

        let mut rb = desc(4096);
        rb.title_va += 4096;
        rb.purpose = ResourcePurpose::Readback;
        book.register(rb);
        let mut shelf = desc(4096).with_host_shelf();
        shelf.title_va += 8192;
        shelf.purpose = ResourcePurpose::Readback;
        let h = book.register(shelf);
        let stats = book.physical_stats();
        assert_eq!((stats.eligible, stats.backed), (3, 0));
        assert_eq!((stats.missing_readback, stats.missing_shelf), (1, 1));
        let owner = Allocation::new(Kind::Shelf, 0, 42);
        assert!(book.attach(h, owner.clone()));
        let stats = book.physical_stats();
        assert_eq!((stats.missing_shelf, stats.unused_shelves), (0, 1));
        owner.get(true);
        assert_eq!(book.physical_stats().unused_shelves, 0);
    }

    #[test]
    fn physical_aliases_keep_independent_owners_until_all_fences_finish() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();
        let h = book.register_texture(desc(4096), NativeHandle::INVALID);
        assert_eq!(book.register_texture(desc(4096), NativeHandle::INVALID), h);
        let first = Allocation::new(Kind::Texture, 0, 11);
        let second = Allocation::new(Kind::Texture, 0, 22);
        let probe = Arc::downgrade(&first);
        assert!(book.attach(h, first.clone()));
        assert!(book.attach(h, second.clone()));
        assert_eq!(book.physical_stats().backed, 1);
        assert_eq!(book.physical_stats().textures, 2);
        assert_eq!(book.physical_stats().used, 0);
        assert_eq!(*first.get(true), 11);
        assert_eq!(*second.get(false), 22);
        assert_eq!(book.physical_stats().used, 1);
        assert!(!book.release_texture(h, FenceTicket::single(QueueKind::Copy, 8), &ring));
        drop(first);
        let new = book.register_inner(desc(8192), Some(NativeHandle::INVALID), &ring);
        assert!(!book.attach(h, second.clone()));
        assert_eq!(book.physical_stats().backed, 0);
        assert_eq!(book.physical_stats().eligible, 1);
        assert!(probe.upgrade().is_some());
        ring.advance_completed(QueueKind::Copy, 8);
        assert!(probe.upgrade().is_none());
        assert!(book.lookup_handle(new).is_some());
    }

    #[test]
    fn physical_detach_respects_partial_release_and_rejects_stale_or_wrong_kind() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();
        let h = book.register_texture(desc(4096), NativeHandle::INVALID);
        assert_eq!(book.register_texture(desc(4096), NativeHandle::INVALID), h);
        assert!(!book.attach(h, Allocation::new(Kind::Buffer, 12, 7)));
        assert!(!book.attach(h, Allocation::new(Kind::Shelf, 12, 7)));
        let a = Allocation::new(Kind::Texture, 0, 42);
        let b = Allocation::new(Kind::Texture, 0, 77);
        let probe = Arc::downgrade(&a);
        assert!(book.attach(h, a.clone()));
        assert!(book.attach(h, b.clone()));
        assert!(!book.release_texture(h, FenceTicket::single(QueueKind::Direct, 4), &ring));
        book.detach(h, a.clone(), &ring);
        drop(a);
        assert!(probe.upgrade().is_some());
        assert_eq!(book.physical_stats().textures, 1);
        ring.advance_completed(QueueKind::Direct, 4);
        assert!(probe.upgrade().is_none());
        assert!(book.release_texture(h, FenceTicket::EMPTY, &ring));
        assert!(!book.attach(h, b));
    }
}
