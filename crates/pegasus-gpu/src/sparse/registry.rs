//! Every reserved buffer alive, its chunks with memory, and the work waiting for the next
//! `send`: one registry behind one lock.

use super::{Purpose, counts};
use crate::heaps::HeapKind;
use std::collections::{BTreeMap, BTreeSet, VecDeque as Fifo};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Resource};

/// A chunk with memory: how many spans hold it, its piece of a heap, whether its mapping has
/// been sent, and since when it has had no user (the time its last user went, in
/// `crate::host::now_us` microseconds).
pub(super) struct Chunk {
    pub(super) users: u32,
    pub(super) piece: crate::heaps::TileRun,
    pub(super) sent: bool,
    pub(super) idle_since: Option<u64>,
}

/// A live buffer: its chunks with memory by index. `ended` once its owner and spans are all
/// gone while some chunk was still mapped; those are mapped to NULL at the next send, and the
/// buffer goes with them.
pub(super) struct Buffer {
    pub(super) d3d: ID3D12Resource,
    pub(super) chunk_bytes: u64,
    pub(super) width: u64,
    pub(super) kind: Purpose,
    pub(super) chunks: BTreeMap<u32, Chunk>,
    pub(super) ended: bool,
}

/// The buffers alive and the work for the next send: chunks taken (to be mapped), chunks whose
/// last user went (by that time, oldest first; one used again since is passed over), and ended
/// buffers that still have chunks mapped.
pub(super) struct Ledger {
    pub(super) buffers: BTreeMap<u64, Buffer>,
    next_id: u64,
    pub(super) unsent: BTreeSet<(u64, u32)>,
    pub(super) went_idle: Fifo<(u64, u64, u32)>,
    pub(super) ended: Vec<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Ledger {}

static REGISTRY: Mutex<Ledger> = Mutex::new(Ledger {
    buffers: BTreeMap::new(),
    next_id: 0,
    unsent: BTreeSet::new(),
    went_idle: Fifo::new(),
    ended: Vec::new(),
});

pub(super) fn lock() -> MutexGuard<'static, Ledger> {
    REGISTRY.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether the next send has anything to do: written under the registry's lock, read without
/// it.
pub(super) static WORK_WAITING: AtomicBool = AtomicBool::new(false);

pub(super) fn work_waits() {
    WORK_WAITING.store(true, Ordering::Release);
}

/// Where a buffer's chunks get their memory: pieces of `bytes` of a card heap for `pool`.
pub(super) struct Pieces<'a> {
    pub(super) device: &'a ID3D12Device,
    pub(super) bytes: u64,
    pub(super) pool: crate::hostmem::HostPool,
    pub(super) kind: Purpose,
}

impl Ledger {
    /// Records a new buffer with nothing mapped, and returns its id.
    pub(super) fn register(
        &mut self,
        d3d: ID3D12Resource,
        chunk_bytes: u64,
        width: u64,
        kind: Purpose,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let buffer = Buffer {
            chunks: BTreeMap::new(),
            ended: false,
            d3d,
            chunk_bytes,
            width,
            kind,
        };
        self.buffers.insert(id, buffer);
        id
    }

    /// Chunks `first` to `last` of buffer `id` count one more user each; a chunk without memory
    /// takes a piece from `pieces` and waits to be mapped. Where no piece can be had, the
    /// chunks already counted here are counted down again and `None` is returned.
    pub(super) fn hold(&mut self, id: u64, first: u32, last: u32, pieces: &Pieces) -> Option<()> {
        let buffer = self.buffers.get_mut(&id)?;
        for index in first..=last {
            if let Some(chunk) = buffer.chunks.get_mut(&index) {
                chunk.users += 1;
                chunk.idle_since = None;
                continue;
            }
            let piece = crate::heaps::tiles(
                pieces.device,
                HeapKind::CardMemory,
                pieces.pool,
                pieces.bytes,
            );
            let Some(piece) = piece else {
                if index > first {
                    self.let_go(id, first, index - 1);
                }
                counts::of(pieces.kind).span_refused();
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        bytes = pieces.bytes,
                        "a chunk of a reserved buffer found no heap memory, so the work that \
                         needs it is refused (said once, counted)"
                    );
                });
                return None;
            };
            let chunk = Chunk {
                users: 1,
                sent: false,
                idle_since: None,
                piece,
            };
            buffer.chunks.insert(index, chunk);
            self.unsent.insert((id, index));
            counts::of(pieces.kind).memory_taken(pieces.bytes);
        }
        if !self.unsent.is_empty() {
            work_waits();
        }
        Some(())
    }

    /// Chunks `first` to `last` of buffer `id` count one user less. A chunk left with none
    /// gives its piece back at once if it was never mapped (no queue maps it), and otherwise
    /// starts its idle time now.
    pub(super) fn let_go(&mut self, id: u64, first: u32, last: u32) {
        let Some(buffer) = self.buffers.get_mut(&id) else {
            return;
        };
        let now = crate::host::now_us();
        for index in first..=last {
            let Some(chunk) = buffer.chunks.get_mut(&index) else {
                continue;
            };
            chunk.users = chunk.users.saturating_sub(1);
            if chunk.users != 0 {
                continue;
            }
            if !chunk.sent {
                buffer.chunks.remove(&index);
                self.unsent.remove(&(id, index));
                counts::of(buffer.kind).memory_returned(buffer.chunk_bytes);
                continue;
            }
            chunk.idle_since = Some(now);
            self.went_idle.push_back((now, id, index));
            work_waits();
        }
    }

    /// Buffer `id`'s owner and spans are gone: its chunks never mapped give their pieces back
    /// now. With none mapped it goes at once (its resource is returned, to be retired); with
    /// some mapped it waits, ended, for the next send.
    pub(super) fn end(&mut self, id: u64) -> Option<ID3D12Resource> {
        let buffer = self.buffers.get_mut(&id)?;
        let held = buffer.chunks.len() as u64;
        buffer.chunks.retain(|_, chunk| chunk.sent);
        let returned = held - buffer.chunks.len() as u64;
        let class = counts::of(buffer.kind);
        class.memory_returned(returned * buffer.chunk_bytes);
        if buffer.chunks.is_empty() {
            class.buffer_gone(buffer.width);
            return self.buffers.remove(&id).map(|gone| gone.d3d);
        }
        buffer.ended = true;
        self.ended.push(id);
        work_waits();
        None
    }
}
