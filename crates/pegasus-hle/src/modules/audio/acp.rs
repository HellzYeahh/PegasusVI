//! COM-style `IAcpHal` command submission and message inbox interface.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering as MemOrder};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use super::arena::device_to_host;
use super::xma_engine::dispatch_xma_cmd;
use super::{E_INVALIDARG, E_NOTIMPL, HR_E_FAIL, HRESULT, S_OK, acquire_unpoisoned};

const CMD_LOAD_FLOWGRAPH: u32 = 1;
pub(super) const CMD_REGISTER_MESSAGES: u32 = 2;
const CMD_UNREGISTER_MESSAGES: u32 = 3;

const MSG_FLOWGRAPH_COMPLETED: u32 = 0x02;
pub(super) const MSG_COMMAND_COMPLETED: u32 = 0x10;
const MSG_DISCONNECTED: u32 = 0x80;

const ACP_FRAMES_PER_SEC: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub(super) struct Message {
    pub(super) kind: u32,
    pub(super) dropped: u32,
    pub(super) usec: u32,
    pub(super) data: [u8; 16],
}

struct AcpState {
    connected: bool,
    event_mask: u32,
    inbox: VecDeque<Message>,
    queue_cap: usize,
    dropped_count: u32,
    epoch: Instant,
}

impl AcpState {
    fn elapsed_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    fn current_frame(&self) -> u32 {
        (self.elapsed_us() * ACP_FRAMES_PER_SEC / 1_000_000) as u32
    }

    fn enqueue_message(&mut self, kind: u32, payload: &[u8]) {
        if (self.event_mask & kind) == 0 {
            return;
        }
        if self.inbox.len() >= self.queue_cap {
            self.dropped_count = self.dropped_count.saturating_add(1);
            tracing::debug!(
                kind,
                dropped = self.dropped_count,
                "audio: ACP message queue full, dropping event"
            );
            return;
        }
        let mut msg = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped_count),
            usec: self.elapsed_us() as u32,
            data: [0u8; 16],
        };
        let n = payload.len().min(msg.data.len());
        msg.data[..n].copy_from_slice(&payload[..n]);
        self.inbox.push_back(msg);
    }
}

/// COM-style `IAcpHal` instance returned by `AcpHalCreate`.
#[repr(C)]
pub struct Acp {
    pub(super) vtable: &'static AcpVtable,
    inner: Mutex<AcpState>,
}

extern "system" fn unimpl_vtable_slot<const OFFSET: usize>(_: *mut Acp) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{OFFSET:#x}"),
        "audio: unimplemented IAcpHal vtable method invoked"
    );
    E_NOTIMPL
}

/// Method dispatch table for `IAcpHal`, padded with 8 defensive `E_NOTIMPL` slots.
#[repr(C)]
pub(super) struct AcpVtable {
    pub(super) connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    pub(super) disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    pub(super) submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pub(super) pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    pub(super) message_count: extern "system" fn(*mut Acp) -> u32,
    pub(super) release: extern "system" fn(*mut Acp),
    reserved_slots: [extern "system" fn(*mut Acp) -> HRESULT; 8],
}

pub(super) static ACP_VTABLE: AcpVtable = AcpVtable {
    connect: acp_connect,
    disconnect: acp_disconnect,
    submit: acp_submit,
    pop_message: acp_pop_message,
    message_count: acp_message_count,
    release: acp_release,
    reserved_slots: [
        unimpl_vtable_slot::<0x30>,
        unimpl_vtable_slot::<0x38>,
        unimpl_vtable_slot::<0x40>,
        unimpl_vtable_slot::<0x48>,
        unimpl_vtable_slot::<0x50>,
        unimpl_vtable_slot::<0x58>,
        unimpl_vtable_slot::<0x60>,
        unimpl_vtable_slot::<0x68>,
    ],
};

fn lock_acp(this: *mut Acp) -> MutexGuard<'static, AcpState> {
    // SAFETY: `this` is an `IAcpHal` instance created by `AcpHalCreate`, alive until `release`.
    acquire_unpoisoned(unsafe { &(*this).inner })
}

extern "system" fn acp_connect(this: *mut Acp, cmd_cap: u32, msg_cap: u32) -> HRESULT {
    if cmd_cap == 0 {
        return E_INVALIDARG;
    }
    let mut st = lock_acp(this);
    st.connected = true;
    st.queue_cap = msg_cap as usize;
    S_OK
}

extern "system" fn acp_disconnect(this: *mut Acp) -> HRESULT {
    let mut st = lock_acp(this);
    if !st.connected {
        return HR_E_FAIL;
    }
    st.enqueue_message(MSG_DISCONNECTED, &[]);
    st.connected = false;
    S_OK
}

extern "system" fn acp_submit(
    this: *mut Acp,
    command: u32,
    command_id: u64,
    _target_frame: u32,
    data: *const c_void,
    notify_apu_addr: u32,
) -> HRESULT {
    static LOGGED_CMDS: AtomicU64 = AtomicU64::new(0);
    if command < 64 {
        let bit = 1u64 << command;
        if (LOGGED_CMDS.load(MemOrder::Relaxed) & bit) == 0
            && (LOGGED_CMDS.fetch_or(bit, MemOrder::Relaxed) & bit) == 0
        {
            tracing::info!(command, "audio: first ACP command observed");
        }
    }

    let mut st = lock_acp(this);
    let read_arg = |idx: usize| -> Option<u32> {
        if data.is_null() {
            return None;
        }
        // SAFETY: title command payload starts with packed `u32` fields.
        Some(unsafe { data.cast::<u32>().add(idx).read_unaligned() })
    };

    match command {
        CMD_REGISTER_MESSAGES => st.event_mask |= read_arg(0).unwrap_or(0),
        CMD_UNREGISTER_MESSAGES => st.event_mask &= !read_arg(0).unwrap_or(0),
        CMD_LOAD_FLOWGRAPH => {
            let fg_id = read_arg(1).unwrap_or(0);
            st.enqueue_message(MSG_FLOWGRAPH_COMPLETED, &fg_id.to_le_bytes());
        }
        _ => {
            let _ = dispatch_xma_cmd(command, read_arg);
        }
    }

    if command_id != 0 {
        let mut ack = [0u8; 16];
        ack[0..4].copy_from_slice(&command.to_le_bytes());
        ack[4..12].copy_from_slice(&command_id.to_le_bytes());
        ack[12..16].copy_from_slice(&st.current_frame().to_le_bytes());
        st.enqueue_message(MSG_COMMAND_COMPLETED, &ack);
    }

    if notify_apu_addr != 0
        && let Some(host) = device_to_host(notify_apu_addr)
    {
        // SAFETY: title-allocated notification `u32` inside a live APU slab.
        unsafe { host.cast::<u32>().write_volatile(1) };
    }
    S_OK
}

extern "system" fn acp_pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(msg) = lock_acp(this).inbox.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: caller supplies a `Message` buffer.
        unsafe { out.write_unaligned(msg) };
    }
    true
}

extern "system" fn acp_message_count(this: *mut Acp) -> u32 {
    lock_acp(this).inbox.len() as u32
}

extern "system" fn acp_release(this: *mut Acp) {
    // SAFETY: frees instance created via `Box::into_raw` in `AcpHalCreate`.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let instance = Box::new(Acp {
        vtable: &ACP_VTABLE,
        inner: Mutex::new(AcpState {
            connected: false,
            event_mask: 0,
            inbox: VecDeque::new(),
            queue_cap: 0,
            dropped_count: 0,
            epoch: Instant::now(),
        }),
    });
    // SAFETY: `out` checked non-null.
    unsafe { out.write(Box::into_raw(instance)) };
    S_OK
}
