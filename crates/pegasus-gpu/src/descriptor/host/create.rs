//! Making a host heap: its size, its side tables, and the nulls every slot
//! starts with.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64};

use windows::Win32::Graphics::Direct3D12::*;

use super::layout::{GPU_SPANS, GpuSpan, SAMPLERS, SINGLES, STAGED, probe_view_limit, title_end};
use super::nulls::{kind, null_sampler, null_view};
use super::ring::SlotRing;
use super::{BufferSlots, HeapPlace, HostHeap, Records, STRIPES, ShiftTable, SideTables, Stripe};
use crate::host::host;

/// How a heap is sized: its slots in all, and the title slots it mirrors.
struct Sizes {
    total: u32,
    title: u32,
}

impl HostHeap {
    /// A sampler heap, or a view heap, for a title heap of `count` slots.
    pub(crate) fn new(
        sampler: bool,
        count: u32,
        title_heap_id: usize,
        title_base: u64,
        title_stride: u32,
    ) -> Option<Self> {
        let host = host()?;
        let _ = crate::native_desc::capture_device_profile(&host.device);
        let heap_type = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let create = |slots: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // A view heap's memory belongs to no pool of the account: what
            // the system reports around its making says what it took.
            if !sampler {
                host.log_video_memory(&format!("a view heap of {slots} slots: before it is made"));
            }
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: heap_type,
                NumDescriptors: slots,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: heap creation from a filled description.
            let made = unsafe { host.device.CreateDescriptorHeap(&desc) };
            if !sampler {
                host.log_video_memory("that view heap: after it is made");
            }
            made
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: its slots,
        // the host's, then nulls up to and with that one.
        if !sampler {
            probe_view_limit();
        }
        let clamp = if sampler {
            0
        } else {
            pegasus_shader::emit::view_heap_limit()
        };
        let sizes = match (sampler, clamp) {
            // The most a host takes whatever the title's count: shaders that
            // pick a sampler by an index they compute clamp it to 2,047
            // (`pegasus_shader::emit::Shader::heap_handle`), and past a
            // smaller heap such an index read whatever the host had there.
            // Under vkd3d-proton that stopped the card (an MMU fault in the
            // draw of PS_DecorationBlend, whose title heap has 128 samplers;
            // its breadcrumbs named the draw).
            (true, _) => Sizes {
                total: count.max(SAMPLERS),
                title: count,
            },
            // No clamp known: the title's slots, the null slot, the single
            // slots and the staged views.
            (false, 0) => Sizes {
                total: count + 1 + SINGLES + STAGED,
                title: count,
            },
            (false, last) => {
                let total = last + 1;
                // Title slots stop at the boundary the shader translator was
                // given; anything the title has beyond it reads a null slot.
                let limit = title_end(total);
                if count > limit {
                    tracing::warn!(
                        count,
                        title_limit = limit,
                        "host view heap: title slots at {limit} and above read the null slot"
                    );
                }
                Sizes {
                    total,
                    title: count.min(limit),
                }
            }
        };
        let heap = match create(sizes.total) {
            Ok(heap) => heap,
            Err(error) => {
                tracing::warn!(error = %error, count, size = sizes.total, sampler, "host descriptor heap: not made");
                return None;
            }
        };
        // SAFETY: queries of a live heap and of the device.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(heap_type),
            )
        };
        if sampler {
            // The slots past the title's hold a plain sampler.
            plain_samplers(&host.device, cpu, step, sizes.title..sizes.total);
        }
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        tracing::debug!(count = sizes.title, sampler, "host descriptor heap: made");
        GPU_SPANS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(GpuSpan {
                start: gpu,
                bytes: u64::from(step) * u64::from(sizes.total),
                step: u64::from(step),
                sampler,
            });
        let mut tables = SideTables::default();
        if !sampler {
            tables.strides = side_table(host, "element strides by view heap slot");
            tables.shifts = side_table(host, "raw view shifts by view heap slot").map(
                |(buffer, at, mapped)| {
                    (
                        buffer,
                        at,
                        std::sync::Arc::new(ShiftTable::new(mapped as *mut u32)),
                    )
                },
            );
            if tables.strides.is_some() && crate::perf_flags::opt_view_mirror() {
                let mirrored = sizes.title.min(pegasus_shader::emit::SLOT_STRIDES_COUNT);
                tables.strides_held = (0..mirrored).map(|_| AtomicU32::new(0)).collect();
            }
        }
        // A view heap: the title's slots, the null slot that ends them, the
        // single slots, the staged views, nulls to the end.
        let (ring_base, ring_len) = match (sampler, clamp) {
            (true, _) => (sizes.title, 0),
            (false, 0) => (sizes.title + 1, SINGLES),
            (false, _) => (title_end(sizes.total) + 1, SINGLES),
        };
        let held_slots = if sampler {
            sizes.title
        } else {
            ring_base + SINGLES + STAGED
        };
        // Dynamic slots never handed out: the heap view's, for good
        // (`HostHeap::heap_view`), and with the loop report its slot too
        // (`crate::loopreport`).
        let reserved = if cfg!(feature = "diagnostics") && pegasus_shader::emit::loop_report() {
            2
        } else {
            1
        };
        let first_null = if sampler { kind::NOT_NULL } else { kind::PLAIN };
        // Paired CPU-only (`FLAG_NONE`) shadow heap for D3D12-legal hardware
        // `CopyDescriptorsSimple` transfers on all vendors (32 B NV/AMD, 64 B Intel Arc).
        let shadow = if crate::native_desc::enabled() && sizes.title > 0 {
            let shadow_desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: heap_type,
                NumDescriptors: sizes.title,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            };
            // SAFETY: valid CPU-only descriptor heap description on live host device.
            match unsafe {
                host.device
                    .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&shadow_desc)
            } {
                Ok(shadow_heap) => {
                    // SAFETY: live CPU-only descriptor heap.
                    let shadow_cpu =
                        unsafe { shadow_heap.GetCPUDescriptorHandleForHeapStart().ptr };
                    Some((shadow_heap, shadow_cpu))
                }
                Err(error) => {
                    tracing::warn!(
                        %error,
                        count = sizes.title,
                        sampler,
                        "native_desc: CPU shadow descriptor heap unavailable; direct copy fast path disabled for this heap"
                    );
                    None
                }
            }
        } else {
            None
        };
        let native_map = if crate::native_desc::enabled() && title_heap_id != 0 {
            let kind = if sampler {
                crate::native_desc::NativeHeapKind::Sampler
            } else {
                crate::native_desc::NativeHeapKind::CbvSrvUav
            };
            crate::native_desc::register_heap(crate::native_desc::NativeHeapDesc {
                heap_id: title_heap_id,
                kind,
                title_base,
                title_stride,
                title_count: count,
                host_cpu_start: cpu,
                host_gpu_start: gpu,
                shadow_cpu_start: shadow.as_ref().map_or(0, |(_, ptr)| *ptr),
                host_inc: step,
                host_title_limit: sizes.title,
                host_total_slots: sizes.total,
                null_slot: if sampler { u32::MAX } else { ring_base - 1 },
            })
        } else {
            None
        };
        let host_heap = HostHeap {
            heap,
            place: HeapPlace { cpu, gpu, step },
            sampler,
            title_heap_id,
            shadow,
            native_map,
            count: sizes.title,
            records: Records {
                stripes: (0..STRIPES).map(|_| Stripe(Mutex::new(()))).collect(),
                made: (0..sizes.title).map(|_| AtomicU64::new(0)).collect(),
                null: (0..sizes.title)
                    .map(|_| AtomicU8::new(first_null))
                    .collect(),
            },
            kept: (0..held_slots).map(|_| Mutex::new(None)).collect(),
            ring: SlotRing::new(ring_base, ring_len, reserved),
            tables,
            buffers: BufferSlots::new(sizes.title),
            heap_view: super::HeapView::default(),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { held_slots })
                .map(|_| AtomicU8::new(0))
                .collect(),
        };
        // A slot never written is undefined, and a shader reading one (a
        // slot the title wrote in a way we do not follow, or a table entry
        // no used-resource entry names) reads a wild address: every slot
        // starts null instead.
        let filling = std::time::Instant::now();
        if let Err(error) = host_heap.fill_null(heap_type, sizes.total) {
            tracing::warn!(error = %error, "host descriptor heap: its slots were not made null");
        }
        tracing::debug!(
            ms = filling.elapsed().as_millis(),
            "host descriptor heap: every slot made null"
        );
        if !sampler {
            let shift_table = host_heap.tables.shifts.as_ref().map(|(_, _, t)| t.clone());
            super::super::stage::set_up_region(
                &host_heap.heap,
                cpu,
                step,
                ring_base + SINGLES,
                STAGED,
                shift_table,
            );
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(cpu, step, [ring_base, ring_base + SINGLES, held_slots]);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&host_heap, ring_base);
        }
        Some(host_heap)
    }

    /// Nulls the first `total` slots: a single null is written into a
    /// CPU-side heap, copied onto itself in doubling steps to build a
    /// block, and the block is then copied across the whole heap.
    fn fill_null(
        &self,
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE,
        total: u32,
    ) -> windows::core::Result<()> {
        const BLOCK: u32 = 65_536;
        let Some(host) = host() else { return Ok(()) };
        let device = &host.device;
        let staging_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            NumDescriptors: BLOCK,
            Type: heap_type,
            ..Default::default()
        };
        // SAFETY: heap creation from a filled description.
        let staging: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&staging_desc)? };
        // SAFETY: a live heap.
        let origin = unsafe { staging.GetCPUDescriptorHandleForHeapStart() };
        let in_block = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: origin.ptr + (slot * self.place.step) as usize,
        };
        if self.sampler {
            null_sampler(origin);
        } else {
            null_view(origin);
        }
        // Double what is null until the block is: 1, 2, 4, ... slots.
        let mut ready = 1;
        while ready < BLOCK {
            let copied = ready.min(BLOCK - ready);
            // SAFETY: both ranges lie inside the block and do not overlap.
            unsafe { device.CopyDescriptorsSimple(copied, in_block(ready), origin, heap_type) };
            ready += copied;
        }
        let mut covered = 0;
        while covered < total {
            let copied = (total - covered).min(BLOCK);
            // SAFETY: the block's slots onto slots inside our heap.
            unsafe { device.CopyDescriptorsSimple(copied, self.cpu(covered), origin, heap_type) };
            covered += copied;
        }
        // Defense-in-depth for `D3D12_DEBUG=1`: null-fill the paired CPU-only
        // shadow heap (`0..self.count`) using the same null staging block so no
        // shadow slot ever holds uninitialized descriptor memory.
        if self.shadow.is_some() {
            let mut shadow_covered = 0;
            while shadow_covered < self.count {
                let copied = (self.count - shadow_covered).min(BLOCK);
                if let Some(dst) = self.shadow_cpu(shadow_covered) {
                    // SAFETY: the CPU-only staging block's null descriptors onto
                    // slots inside our CPU-only shadow heap (`0..self.count`).
                    unsafe { device.CopyDescriptorsSimple(copied, dst, origin, heap_type) };
                }
                shadow_covered += copied;
            }
        }
        Ok(())
    }
}

/// Plain linear samplers clamped at the edges in slots `slots` of the heap
/// at `cpu`.
fn plain_samplers(device: &ID3D12Device, cpu: usize, step: u32, slots: std::ops::Range<u32>) {
    let clamp = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    let trilinear = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    let linear = D3D12_SAMPLER_DESC {
        Filter: trilinear,
        AddressU: clamp,
        AddressV: clamp,
        AddressW: clamp,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    for slot in slots {
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu + slot as usize * step as usize,
        };
        // SAFETY: a slot inside the live sampler heap.
        unsafe { device.CreateSampler(&linear, at) };
    }
}

/// One table shaders read beside a view heap
/// (`pegasus_shader::emit::SLOT_STRIDES_COUNT` dwords, zeroed), in the
/// card's memory where the host maps it there (as the lists' scratch
/// memory: read by shaders, only written by the CPU), else in upload
/// memory: the buffer, its GPU address and its mapping's address.
fn side_table(
    host: &crate::host::Host,
    name: &'static str,
) -> Option<(ID3D12Resource, u64, usize)> {
    let bytes = 4 * u64::from(pegasus_shader::emit::SLOT_STRIDES_COUNT);
    let pool = crate::hostmem::HostPool::Bind;
    let (buffer, mapped) = host
        .card_mapped_buffer(pool, bytes)
        .or_else(|| host.upload_buffer(pool, bytes))?;
    // SAFETY: the whole of a live buffer's mapping.
    unsafe { std::ptr::write_bytes(mapped, 0, bytes as usize) };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    crate::host::name(&buffer, || name.to_owned());
    Some((buffer, gpu, mapped as usize))
}
