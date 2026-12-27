//! The work a host list has the card do around its own commands: its two
//! side lists (the prelude, which runs before it and does the fills taken
//! to the card, and the list behind it, which copies textures back), the
//! constant buffers it copies on the card from host copies, and title
//! buffer copies taken to the card by the submission's plan.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_UAV_BARRIER, ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::core::Interface;

use super::card_order::{CARD_COPIES, CardCopy};
use super::crossing::PreludeTally;
use super::line::FILL_LATE;
use super::list_notes::locked;
use super::steps::Batch;
use super::{
    BEHIND_SLOT, DIRTY_CARD_CONSTANTS, DIRTY_CARD_FILLS, DIRTY_CARD_READS, DIRTY_SCRATCH, HostList,
    PRELUDE_SLOT, end_on_gpu_failure, host, name, transition,
};
use crate::askwhy::{self, Ask};
use crate::vmcalls::{self, SubmitPhase};
use crate::{hostmem::HostPool, shadow::Shadow};

/// The device-local buffer of a list's constants copied on the card.
const CARD_CONSTANTS_BYTES: u64 = 1 << 20;

/// A barrier that orders every unordered-access write before what follows
/// (`pResource = None`), covering placed-resource aliases in `poolheap` and `Shadow::grid`.
fn all_writes_first() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
        ..Default::default()
    }
}

impl HostList {
    /// The closed list kept in `cell` for one of the sides, made on the
    /// first call for the list's queue; `None` when none could be made.
    fn side_list<'a>(
        &self,
        cell: &'a OnceLock<Option<ID3D12GraphicsCommandList>>,
    ) -> Option<&'a ID3D12GraphicsCommandList> {
        let made = cell.get_or_init(|| {
            let host = host()?;
            host.prelude_list_for(self.compute)
        });
        made.as_ref()
    }

    /// Records side `side` into `side_list`: opened on a fresh lease,
    /// `body` between the profiler's layer marks, then closed and the
    /// lease told. A side that cannot be recorded ends the run, named by
    /// `what`. The side list is not executing: a host list is submitted
    /// again only once its last submission has run, and its sides with it.
    fn record_side(
        &self,
        side: usize,
        side_list: &ID3D12GraphicsCommandList,
        layer: &'static str,
        what: &str,
        body: impl FnOnce(&ID3D12GraphicsCommandList),
    ) {
        let recorded = self.open_side(side, side_list).and_then(|()| {
            crate::cardzones::layer(side_list, false, layer);
            body(side_list);
            crate::cardzones::layer_close(side_list);
            // SAFETY: the side list is ours and open.
            unsafe { side_list.Close() }
        });
        if let Err(why) = recorded {
            end_on_gpu_failure(format_args!("{what} did not record ({why})"));
        }
        self.side_closed(side);
    }

    /// At submission: the fills this submission does on the card
    /// ([`fills_on_card`]), recorded into the prelude that runs right before
    /// the list; `None` when there are none. The host copies they read are
    /// added to `noted.read` either way.
    pub(super) fn prelude(&self, noted: &mut PreludeTally) -> Option<ID3D12CommandList> {
        if !self.is_dirty(DIRTY_CARD_FILLS) {
            return None;
        }
        let _zone = pegasus_tracy::zone!("prelude of a host list");
        let on_card = std::mem::take(&mut *locked(&self.card_fills));
        for (_, _, copy, _, _) in &on_card {
            noted.read.push(Arc::as_ptr(copy) as usize);
        }
        // None to record without fills.
        on_card.first()?;
        let Some(prelude) = self.side_list(&self.prelude) else {
            end_on_gpu_failure(format_args!("no host list could be made for a prelude"));
        };
        // What the list's draws read the scratch in: on a compute-type
        // list, only the read states a compute queue takes.
        let readable = if self.is_compute_type() {
            D3D12_RESOURCE_STATES(
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
                    | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
                    | D3D12_RESOURCE_STATE_COPY_SOURCE.0,
            )
        } else {
            D3D12_RESOURCE_STATE_GENERIC_READ
        };
        self.record_side(
            PRELUDE_SLOT,
            prelude,
            "layer: preludes",
            "a host prelude",
            |side| {
                FILL_LATE[5].fetch_add(1, Relaxed);
                // The copies read what the flights' shaders wrote into the
                // host copies; they write the scratch chunks (buffers of a GPU
                // upload heap, common, promoted to copy destinations), which
                // then go to the read state for the list's draws.
                let mut targets: Vec<&ID3D12Resource> = Vec::new();
                // SAFETY: the side list is open; chunks and copies are live.
                unsafe {
                    side.ResourceBarrier(&[all_writes_first()]);
                    for (chunk, into, copy, from, bytes) in &on_card {
                        side.CopyBufferRegion(chunk, *into, &copy.buffer, *from, *bytes);
                        let raw = chunk.as_raw();
                        if targets.iter().all(|seen| seen.as_raw() != raw) {
                            targets.push(chunk);
                        }
                    }
                    let to_read: Vec<D3D12_RESOURCE_BARRIER> = targets
                        .iter()
                        .map(|chunk| transition(chunk, D3D12_RESOURCE_STATE_COPY_DEST, readable))
                        .collect();
                    side.ResourceBarrier(&to_read);
                }
            },
        );
        // The host copies stay held by the list's steps until its reset.
        drop(on_card);
        prelude.cast().ok()
    }

    /// The list `crate::copyback` has run right after the submission this
    /// list ends, its commands written by `commands`, closed; `None` when
    /// no such list could be made.
    pub(crate) fn record_behind(
        &self,
        commands: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> Option<ID3D12CommandList> {
        let behind = self.side_list(&self.behind)?;
        self.record_side(
            BEHIND_SLOT,
            behind,
            "layer: copies back behind the lists",
            "a host list of texture copies back",
            commands,
        );
        behind.cast().ok()
    }

    /// The card's address of `bytes` bytes of host copy `copy` at title
    /// address `address`, copied on the card at this point of the list
    /// into its own constants buffer (on 256 bytes, as a constant buffer
    /// view needs); `None` without the buffer or room in it.
    ///
    /// Filled through upload memory, those bytes would be read from title
    /// memory on the CPU at submission, and a submission whose fill reads
    /// what a flight's shaders write must wait for the flight (52-80 ms a
    /// frame in the world, for one table's 512-byte constants). Copied on
    /// the card behind the flight (on the same host queue by its order, on
    /// the other by a wait for what the list's card copies read, [`meet`]),
    /// they are what the shaders wrote, with no wait; the title's own
    /// writes reach the copy first, through its refresh.
    pub(crate) fn card_constants(&self, copy: &Shadow, address: u64, bytes: u64) -> Option<u64> {
        let (buffer, offset) = self.card_constant_slot(copy, address, bytes)?;
        // SAFETY: the buffer is alive.
        let base = unsafe { buffer.GetGPUVirtualAddress() };
        Some(base + offset)
    }

    /// [`HostList::card_constants`] as the buffer and the offset in it (on
    /// 256 bytes): what a raw view of the bytes is made from (a table's
    /// constants, `crate::draw`).
    pub(crate) fn card_constant_slot(
        &self,
        copy: &Shadow,
        address: u64,
        bytes: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        let source_at = copy.offset_in(address)?;
        if bytes == 0 || copy.left(address) < bytes {
            return None;
        }
        let taken = bytes.next_multiple_of(256);
        // Materialize any buffered Coalesce 2.0 micro-stream BEFORE locking `card_constants`
        // and recording direct barriers/copies so stream-merged lists never drop or reorder
        // CBV copies ahead of earlier dispatches in the same list.
        self.materialize_stream();
        self.mark_non_pure_barrier();
        // Held to the end: the buffer's state and use go with the commands.
        let mut slot = locked(&self.card_constants);
        if slot.is_none() {
            let host = host()?;
            let made = host.uav_buffer(HostPool::Bind, CARD_CONSTANTS_BYTES)?;
            name(&made, || "list constants on the card".into());
            *slot = Some((made, 0, false));
        }
        let (made, used, in_read_state) = slot.as_mut()?;
        let buffer: &ID3D12Resource = made;
        let offset = *used;
        if offset + taken > CARD_CONSTANTS_BYTES {
            return None;
        }
        *used = offset + taken;
        // Read both as a root constant buffer view and through a table's
        // raw view: every read state of a shader's buffer.
        let mut read_as = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
            | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        if !self.is_compute_type() {
            read_as |= D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        }
        let list = self.d3d_list();
        // SAFETY: the list is open; both buffers are alive and the ranges
        // lie in them (checked above).
        unsafe {
            if *in_read_state {
                list.ResourceBarrier(&[transition(
                    buffer,
                    read_as,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
            // Behind what this list's shaders wrote to the host copy (global UAV barrier
            // also covers placed-resource aliases in `poolheap` and `Shadow::grid`).
            list.ResourceBarrier(&[all_writes_first()]);
            list.CopyBufferRegion(buffer, offset, &copy.buffer, source_at, bytes);
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, read_as)]);
        }
        *in_read_state = true;
        self.mark_dirty(DIRTY_CARD_CONSTANTS);
        let copy_key = std::ptr::from_ref(copy) as usize;
        let span = (address as usize, (address + bytes) as usize);
        {
            let mut reads = locked(&self.card_reads);
            reads.push((copy_key, span.0, span.1));
            self.mark_dirty(DIRTY_CARD_READS);
        }
        Some((buffer.clone(), offset))
    }

    /// [`copies_on_card`]: a title buffer copy the submission's plan takes to
    /// the card. Both host copies' ranges are brought up to date through
    /// `refreshes`, the target's range is declared written by this submission,
    /// and the copy is kept for the list's prelude.
    pub(super) fn copy_on_card(
        &self,
        source: &Arc<Shadow>,
        target: &Arc<Shadow>,
        into: usize,
        from: usize,
        bytes: usize,
        refreshes: &mut Batch,
    ) {
        let Some(source_at) = source.offset_in(from as u64) else {
            return;
        };
        let Some(target_at) = target.offset_in(into as u64) else {
            return;
        };
        let asked = || Ask::sized(askwhy::Who::Fill, bytes as u64);
        // The source as title memory has it, around what flights write.
        refreshes.add(source, from, bytes, asked());
        // The target as title memory has it, then declared written: what
        // the copy changes there is found once the flight lands and put
        // back, as for a shader's write (`Step::GpuWrite`).
        refreshes.add(target, into, bytes, asked());
        refreshes.flush_one(target);
        {
            let _declaring = vmcalls::enter(SubmitPhase::Declaring);
            target.writing(into, bytes);
        }
        locked(&self.card_declared).push((target.clone(), into, bytes));
        let planned = CardCopy {
            src: Arc::clone(source),
            from: source_at,
            dst: Arc::clone(target),
            to: target_at,
            len: bytes as u64,
        };
        CARD_COPIES.with(|copies| copies.borrow_mut().push(planned));
    }

    /// The list's scratch chunk in a GPU upload heap that holds title
    /// scratch bytes `[at, at + bytes)`, and their offset in it
    /// ([`fills_on_card`]); `None` if no such chunk does.
    pub(super) fn fill_chunk(&self, at: usize, bytes: usize) -> Option<(ID3D12Resource, u64)> {
        if !self.is_dirty(DIRTY_SCRATCH) {
            return None;
        }
        let scratch = locked(&self.scratch);
        scratch.chunks.iter().find_map(|(chunk, size)| {
            let inside =
                chunk.card && chunk.data <= at && at + bytes <= chunk.data + *size as usize;
            inside.then(|| (chunk.buffer.clone(), (at - chunk.data) as u64))
        })
    }
}
