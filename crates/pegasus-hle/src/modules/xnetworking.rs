//! Offline `XNetworking` runtime provider.
//!
//! Reports an initialized local network stack with no external connectivity
//! (`level = 1`), returns the standard local multiplayer UDP port (`3074`),
//! and denies security-allow-list lookups and server certificate validation
//! with `ERROR_NETWORK_UNREACHABLE`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::ptr;

use super::xasync::{self, AsyncBlock};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, VtableBuilder, put, register, unregister, with_text,
};

pub const PROVIDER: Guid = Guid::from_groups(
    0x37e5_6907,
    0x2f10,
    0x41e8,
    0xb72f,
    [0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a],
);

/// Retail 2026 interface GUID sharing the 0x18..=0x88 slot layout with `PROVIDER`.
pub const IID_2026: Guid = Guid::from_groups(
    0xbf23_46b2,
    0x39af,
    0x4658,
    0xb5ea,
    [0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3],
);

pub static OBJECT: Object = Object::new("networking", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)`.
pub const UNREACHABLE: HRESULT = 0x8007_04CF_u32 as i32;

const DEFAULT_MULTIPLAYER_UDP_PORT: u16 = 3074;

/// Binary-compatible `XNetworkingConnectivityHint` (`16` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ConnectivityHint {
    pub connectivity_level: u32,
    pub connectivity_cost: u32,
    pub nic_type: u32,
    pub network_initialized: bool,
    pub approaching_limit: bool,
    pub over_limit: bool,
    pub is_roaming: bool,
}
const _: () = assert!(size_of::<ConnectivityHint>() == 16);

const OFFLINE_HINT: ConnectivityHint = ConnectivityHint {
    connectivity_level: 1,
    connectivity_cost: 0,
    nic_type: 0,
    network_initialized: true,
    approaching_limit: false,
    over_limit: false,
    is_roaming: false,
};

type This = *const Object;

/// Distinct static identity markers separating concurrent async call kinds.
#[repr(u8)]
enum AsyncIdentity {
    PreferredUdpPort,
    SecurityAllowList,
}

static ID_UDP_PORT: AsyncIdentity = AsyncIdentity::PreferredUdpPort;
static ID_SECURITY_INFO: AsyncIdentity = AsyncIdentity::SecurityAllowList;

impl AsyncIdentity {
    fn tag(&'static self) -> *const c_void {
        ptr::from_ref(self).cast()
    }
}

extern "system" fn query_preferred_udp_port(_: This, out_port: *mut u16) -> HRESULT {
    put(out_port, DEFAULT_MULTIPLAYER_UDP_PORT)
}

extern "system" fn query_preferred_udp_port_async(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::finished_with(
        block,
        ID_UDP_PORT.tag(),
        Ok(xasync::bytes(DEFAULT_MULTIPLAYER_UDP_PORT)),
    )
}

extern "system" fn query_preferred_udp_port_result(
    _: This,
    block: *mut AsyncBlock,
    out_port: *mut u16,
) -> HRESULT {
    xasync::result(block, ID_UDP_PORT.tag(), out_port)
}

extern "system" fn query_security_info_async(
    _: This,
    url: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    if tracing::enabled!(tracing::Level::DEBUG) {
        with_text(url, |target| {
            tracing::debug!(
                url = target.as_deref().unwrap_or_default(),
                "xnetworking security allow-list denied offline"
            );
        });
    }
    xasync::finished(block, ID_SECURITY_INFO.tag(), UNREACHABLE)
}

extern "system" fn query_security_info_size(
    _: This,
    block: *mut AsyncBlock,
    out_size: *mut usize,
) -> HRESULT {
    xasync::XAsyncGetResultSize(block, out_size)
}

extern "system" fn query_security_info_result(
    _: This,
    block: *mut AsyncBlock,
    buffer_size: usize,
    buffer_used: *mut usize,
    buffer: *mut u8,
    _out_info: *mut *const c_void,
) -> HRESULT {
    xasync::XAsyncGetResult(
        block,
        ID_SECURITY_INFO.tag(),
        buffer_size,
        buffer.cast(),
        buffer_used,
    )
}

extern "system" fn verify_server_certificate(
    _: This,
    _request: *mut c_void,
    _security_info: *const c_void,
) -> HRESULT {
    UNREACHABLE
}

extern "system" fn get_connectivity_hint(_: This, out_hint: *mut ConnectivityHint) -> HRESULT {
    put(out_hint, OFFLINE_HINT)
}

static VTABLE: Methods<18> = VtableBuilder::<18>::with_iunknown()
    .bind(0x18, query_preferred_udp_port as *const ())
    .bind(0x20, query_preferred_udp_port_async as *const ())
    .bind(0x28, query_preferred_udp_port_result as *const ())
    .bind(0x40, query_security_info_async as *const ())
    .bind(0x48, query_security_info_size as *const ())
    .bind(0x50, query_security_info_result as *const ())
    .bind(0x70, verify_server_certificate as *const ())
    .bind(0x78, get_connectivity_hint as *const ())
    .bind(0x80, register as *const ())
    .bind(0x88, unregister as *const ())
    .finish();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::S_OK;
    use std::ptr::{null, null_mut};

    fn fresh_block() -> AsyncBlock {
        AsyncBlock {
            queue: null(),
            context: null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    #[test]
    fn connectivity_hint_and_sync_port_match_offline_console() {
        assert_eq!(size_of::<ConnectivityHint>(), 16);
        let mut port = 0u16;
        assert_eq!(query_preferred_udp_port(&OBJECT, &mut port), S_OK);
        assert_eq!(port, DEFAULT_MULTIPLAYER_UDP_PORT);
        assert_eq!(
            query_preferred_udp_port(&OBJECT, null_mut()),
            xasync::E_INVALIDARG
        );

        let mut hint = ConnectivityHint {
            connectivity_level: 9,
            connectivity_cost: 9,
            nic_type: 9,
            network_initialized: false,
            approaching_limit: true,
            over_limit: true,
            is_roaming: true,
        };
        assert_eq!(get_connectivity_hint(&OBJECT, &mut hint), S_OK);
        assert_eq!(hint, OFFLINE_HINT);
        assert_eq!(
            verify_server_certificate(&OBJECT, null_mut(), null()),
            UNREACHABLE
        );
    }

    #[test]
    fn async_operations_keep_separate_identities_and_reject_security_queries() {
        let mut block = fresh_block();
        let mut port = 0u16;
        let mut used = 123usize;

        assert_eq!(query_preferred_udp_port_async(&OBJECT, &mut block), S_OK);
        assert_eq!(
            query_security_info_result(&OBJECT, &mut block, 0, &mut used, null_mut(), null_mut()),
            xasync::E_INVALIDARG
        );
        assert_eq!(
            query_preferred_udp_port_result(&OBJECT, &mut block, &mut port),
            S_OK
        );
        assert_eq!(port, DEFAULT_MULTIPLAYER_UDP_PORT);

        assert_eq!(query_security_info_async(&OBJECT, null(), &mut block), S_OK);
        assert_eq!(
            query_security_info_size(&OBJECT, &mut block, &mut used),
            UNREACHABLE
        );
        assert_eq!(
            query_security_info_result(&OBJECT, &mut block, 0, &mut used, null_mut(), null_mut()),
            UNREACHABLE
        );
        assert_eq!(used, 123);
    }
}
