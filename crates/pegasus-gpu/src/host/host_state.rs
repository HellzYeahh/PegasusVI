//! The host's state: its device, queues and fences, and what the
//! submissions, sends and presents keep between them. The methods live in
//! `host.rs` and the modules beside this one; the fields are open to the
//! `host` module and its children.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12InfoQueue,
};
use windows::Win32::Graphics::Dxgi::IDXGIAdapter3;

// `HANDLE` through `host`'s own import of it.
use super::{HANDLE, Presenter};

/// The host device and what every thread of the layer shares on it.
pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// Graphics and compute, indexed by `crate::queues::MAIN` and
    /// `crate::queues::COMPUTE`.
    pub(super) queues: [ID3D12CommandQueue; 2],
    /// Dedicated high-priority Direct queue for swap-chain presentation and FG blits
    /// so paced `Synth`/`Native` frames never stall behind Frame `N+1` rendering on `MAIN`.
    pub(super) present_queue: ID3D12CommandQueue,
    /// Fence signalled on `present_queue` after each non-FG `Present()` so `queues[MAIN]`
    /// never overwrites a swap-chain back buffer before `present_queue` finishes presenting it.
    pub(super) present_sync_fence: ID3D12Fence,
    pub(super) present_sync_seq: std::sync::atomic::AtomicU64,
    /// One fence per queue, signalled after the work sent to it.
    pub(super) fences: [ID3D12Fence; 2],
    /// Per queue, the newest fence value signalled; read and raised with
    /// the submission lock held.
    pub(super) submitted: Mutex<[u64; 2]>,
    /// Those values again once the signals are on their queues, read by
    /// threads without the submission lock (the relay's fetch).
    pub(super) signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the newest value of the other queue's fence it was made
    /// to wait for ([`Host::order`]). Locked while such a wait goes on the
    /// queue, so anything sent afterwards by any thread is behind it.
    pub(super) waited: Mutex<[u64; 2]>,
    /// Lock-free mirror of [`Host::waited`], updated under the `waited` lock
    /// inside [`Host::order`] (`Release`) and read without locking in
    /// [`Host::flights`] (`Acquire`).
    pub(super) waited_mirror: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the highest value of the other queue's fence that the
    /// title's own waits put its work behind ([`Host::title_ordered`]).
    pub(super) ordered: [std::sync::atomic::AtomicU64; 2],
    /// Set when the layer sent something of its own to the graphics queue
    /// for the submission now being prepared ([`Host::graphics_send`],
    /// [`Host::sends_signal`]).
    pub(super) sends_made: std::sync::atomic::AtomicBool,
    /// The graphics fence value signalled after the layer's newest sends
    /// of its own ([`Host::sends_signal`]).
    pub(super) sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue, which moves upload memory into buffers in the
    /// card's memory beside the work of the host queues
    /// ([`Host::copy_send`]), and the fence signalled after each of its
    /// sends.
    pub(super) copy_queue: ID3D12CommandQueue,
    pub(super) copy_fence: ID3D12Fence,
    /// The newest value signalled on `copy_fence`; sends happen with the
    /// submission lock held.
    pub(super) copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the newest `copy_fence` value it waits for or was
    /// seen to have passed ([`Host::behind_copies`]), updated lock-freely
    /// via monotonic `fetch_max`.
    pub(super) copy_waited: [std::sync::atomic::AtomicU64; 2],
    /// A fence the graphics queue signals after each send that maps
    /// chunks of the pieces' buffers ([`Host::tiles_mapped_on_graphics`]), its
    /// newest value, and the newest value the copy queue was made to wait
    /// for ([`Host::copies_wait_for_tiles`]); both counters change only with
    /// the submission lock held.
    pub(super) tiles_fence: ID3D12Fence,
    pub(super) tiles_sent: std::sync::atomic::AtomicU64,
    pub(super) tiles_waited: std::sync::atomic::AtomicU64,
    /// The event a submitting thread waits on for `fences[MAIN]`, with
    /// the submission lock held.
    pub(super) event: HANDLE,
    /// Bytes per render target descriptor, for stepping through the slots
    /// of each thread's own view heaps (`ThreadTargetHeaps` in `host`; its depth
    /// heap holds a single view).
    pub(super) rtv_size: u32,
    /// The debug layer's message queue, when `PEGASUS_D3D12_DEBUG` is set.
    pub(super) messages: Option<ID3D12InfoQueue>,
    pub(super) presenter: Mutex<Option<Presenter>>,
    /// Per host queue, the PIX `BeginEvent` scopes now open on it, each
    /// tagged with the owner id of the title queue that opened it.
    pub(super) pix_queue_events: [Mutex<crate::pix::QueueEventStack>; 2],
    /// The adapter of the device, asked for its memory budget
    /// ([`Host::video_memory`]); `None` when the system does not say which.
    pub(super) adapter: Option<IDXGIAdapter3>,
}

// SAFETY: the device, queues, fences and info queue are free-threaded
// D3D12 objects; the event is waited on only with the submission lock
// held (`submitted`), and every other field guards itself.
unsafe impl Send for Host {}
// SAFETY: as for `Send`.
unsafe impl Sync for Host {}
