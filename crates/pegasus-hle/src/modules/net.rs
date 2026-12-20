//! Offline loopback-only network guard for Winsock (`ws2_32.dll`) and WinHTTP (`winhttp.dll`).
//!
//! Enforces strict local-only isolation while permitting host loopback IPC:
//! - Outbound TCP/UDP connects, `ConnectEx`, `WSASendMsg`, and datagram sends
//!   targeting anything outside `127.0.0.0/8` or `::1` fail with `WSAENETUNREACH`.
//! - Forward DNS lookups allow only empty queries, `localhost`, and numeric IP
//!   literals; all other hostnames fail with `WSAHOST_NOT_FOUND`.
//! - Reverse lookups stay numeric unless the address is loopback, or fail with
//!   `WSAHOST_NOT_FOUND` when `NI_NAMEREQD` is set.
//! - Wildcard binds (`0.0.0.0` / `::`) are rewritten to loopback on a private
//!   scratch buffer without mutating caller memory; non-loopback interface binds
//!   fail with `WSAEADDRNOTAVAIL`.
//! - `WSAIoctl` replaces `WSAID_CONNECTEX` and `WSAID_WSASENDMSG` pointers with
//!   guarded thunks, rejects deferred/overlapped guarded extension queries, and
//!   blocks `SIO_GET_MULTIPLE_EXTENSION_FUNCTION_POINTER` (RIO).
//! - WinHTTP blocks non-loopback `WinHttpConnect`, forces `WINHTTP_ACCESS_TYPE_NO_PROXY`,
//!   ignores `WINHTTP_OPTION_PROXY`, and denies WPAD/PAC auto-proxy discovery.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::collections::HashSet;
use std::ffi::{c_char, c_void};
use std::net::{IpAddr, SocketAddr};
use std::ptr::{self, null, null_mut};
use std::slice;
use std::sync::Mutex;

use windows_sys::Win32::Foundation::SetLastError;

use crate::modules::files::host;
use crate::modules::xgameruntime::text as read_ansi;
use crate::{HleExport, HleModule, hle_export};

type SocketHandle = usize;
type RawHandle = *mut c_void;

mod wsa_const {
    pub const ERR_SOCKET: i32 = -1;
    pub const BAD_SOCKET: super::SocketHandle = !0;

    pub const ERR_ACCESS: i32 = 10013;
    pub const ERR_INVALID: i32 = 10022;
    pub const ERR_ADDR_NOT_AVAIL: i32 = 10049;
    pub const ERR_NET_UNREACH: i32 = 10051;
    pub const ERR_SERVICE_NOT_FOUND: i32 = 10108;
    pub const ERR_HOST_NOT_FOUND: i32 = 11001;

    pub const FAMILY_IPV4: u16 = 2;
    pub const FAMILY_IPV6: u16 = 23;
    pub const FLAG_NUMERIC_HOST: i32 = 0x02;
    pub const FLAG_NAME_REQD: i32 = 0x04;

    pub const IPPROTO_IP: i32 = 0;
    pub const IPPROTO_IPV6: i32 = 41;
    pub const IP_ADD_MEMBERSHIP: i32 = 12;
    pub const IP_ADD_SOURCE_MEMBERSHIP: i32 = 15;
    pub const IPV6_ADD_MEMBERSHIP: i32 = 12;
    pub const MCAST_JOIN_GROUP: i32 = 41;
    pub const MCAST_JOIN_SOURCE_GROUP: i32 = 45;

    pub const IOCTL_EXT_FN_PTR: u32 = 0xC800_0006;
    pub const IOCTL_MULTI_EXT_FN_PTR: u32 = 0xC800_0024;
}

mod offline_const {
    pub const ERROR_NETWORK_UNREACHABLE: u32 = 1231;
    pub const MF_E_UNSUPPORTED_SCHEME: i32 = 0xC00D_36C3_u32 as i32;
}

mod winhttp_const {
    pub const ERR_CANNOT_CONNECT: u32 = 12029;
    pub const ERR_AUTODETECT_FAILED: u32 = 12180;
    pub const ACCESS_NO_PROXY: u32 = 1;
    pub const OPT_PROXY: u32 = 38;
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C)]
struct WsaGuid {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

const GUID_CONNECTEX: WsaGuid = WsaGuid {
    d1: 0x25a2_07b9,
    d2: 0xddf3,
    d3: 0x4660,
    d4: [0x8e, 0xe9, 0x76, 0xe5, 0x8c, 0x74, 0x06, 0x3e],
};

const GUID_WSASENDMSG: WsaGuid = WsaGuid {
    d1: 0xa441_e712,
    d2: 0x754f,
    d3: 0x43ca,
    d4: [0x84, 0xa7, 0x0d, 0xee, 0x44, 0xcf, 0x60, 0x6d],
};

/// ABI-compatible `SOCKET_ADDRESS` (`WSAMSG` begins with the identical pair).
#[derive(Clone, Copy)]
#[repr(C)]
struct RawSocketAddress {
    addr: *const u8,
    len: i32,
}

/// ABI-compatible `SOCKET_ADDRESS_LIST` prefix.
#[repr(C)]
struct RawSocketAddressList {
    count: i32,
    entries: [RawSocketAddress; 0],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GuardEvent {
    ConnectBlocked,
    DnsLookupBlocked,
    ReverseDnsBlocked,
    DatagramBlocked,
    MulticastBlocked,
    WildcardBindRewritten,
    BindBlocked,
    NamespaceBlocked,
    HttpConnectBlocked,
    HttpProxyIgnored,
    HttpAutoProxyBlocked,
    IcmpArpBlocked,
    MediaUrlBlocked,
    CryptUrlBlocked,
}

impl GuardEvent {
    const fn description(self) -> &'static str {
        match self {
            Self::ConnectBlocked => "outbound connect denied",
            Self::DnsLookupBlocked => "dns lookup denied",
            Self::ReverseDnsBlocked => "reverse dns denied",
            Self::DatagramBlocked => "outbound datagram denied",
            Self::MulticastBlocked => "multicast group join denied",
            Self::WildcardBindRewritten => "wildcard bind redirected to loopback",
            Self::BindBlocked => "non-loopback bind denied",
            Self::NamespaceBlocked => "namespace query denied",
            Self::HttpConnectBlocked => "winhttp outbound connect denied",
            Self::HttpProxyIgnored => "winhttp proxy setting ignored",
            Self::HttpAutoProxyBlocked => "winhttp proxy auto-detection denied",
            Self::IcmpArpBlocked => "icmp/arp network probe denied",
            Self::MediaUrlBlocked => "media foundation url reader denied",
            Self::CryptUrlBlocked => "crypt32 url retrieval denied",
        }
    }
}

/// Deduplicates guard diagnostics and releases the mutex before calling `tracing`.
fn record_guard_event(event: GuardEvent, target: String) {
    static SEEN_EVENTS: Mutex<Option<HashSet<(GuardEvent, String)>>> = Mutex::new(None);
    let is_fresh = {
        let mut guard = SEEN_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get_or_insert_with(HashSet::new)
            .insert((event, target.clone()))
    };
    if is_fresh {
        tracing::debug!(action = event.description(), %target, "offline network guard");
    }
}

fn set_wsa_error(code: i32) {
    let setter = host!("ws2_32.dll", "WSASetLastError": extern "system" fn(i32));
    setter(code);
}

fn read_wide(raw: *const u16) -> Option<String> {
    if raw.is_null() {
        return None;
    }
    // SAFETY: Caller provides a NUL-terminated UTF-16 string pointer.
    let units = unsafe {
        let mut len = 0usize;
        while *raw.add(len) != 0 {
            len += 1;
        }
        slice::from_raw_parts(raw, len)
    };
    Some(String::from_utf16_lossy(units))
}

fn read_bytes<const N: usize>(base: *const u8, total_len: i32, offset: usize) -> Option<[u8; N]> {
    if base.is_null() {
        return None;
    }
    let byte_len = usize::try_from(total_len).ok()?;
    let end = offset.checked_add(N)?;
    if end > byte_len {
        return None;
    }
    // SAFETY: Bounds validated against caller-declared buffer length; `[u8; N]` has align 1.
    Some(unsafe { base.add(offset).cast::<[u8; N]>().read() })
}

fn decode_sockaddr(addr: *const u8, len: i32) -> Option<SocketAddr> {
    if len < 16 {
        return None;
    }
    let family = u16::from_le_bytes(read_bytes::<2>(addr, len, 0)?);
    let port = u16::from_be_bytes(read_bytes::<2>(addr, len, 2)?);
    let ip = match family {
        wsa_const::FAMILY_IPV4 => IpAddr::from(read_bytes::<4>(addr, len, 4)?),
        wsa_const::FAMILY_IPV6 if len >= 28 => IpAddr::from(read_bytes::<16>(addr, len, 8)?),
        _ => return None,
    };
    Some(SocketAddr::new(ip, port))
}

fn decode_raw_ip(addr: *const c_char, len: i32, family: i32) -> Option<IpAddr> {
    match u16::try_from(family).ok()? {
        wsa_const::FAMILY_IPV4 => read_bytes::<4>(addr.cast(), len, 0).map(IpAddr::from),
        wsa_const::FAMILY_IPV6 => read_bytes::<16>(addr.cast(), len, 0).map(IpAddr::from),
        _ => None,
    }
}

fn is_local_loopback(ip: IpAddr) -> bool {
    ip.to_canonical().is_loopback()
}

fn describe_endpoint(addr: Option<impl ToString>) -> String {
    addr.map_or_else(|| String::from("not an IP address"), |v| v.to_string())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostPolicy {
    DnsLookup,
    /// Legacy IPv4-only lookup (`gethostbyname` / `WSAAsyncGetHostByName`):
    /// Windows does not parse IPv6 literals here and would trigger OS DNS/LLMNR queries.
    Ipv4DnsLookup,
    EndpointConnect,
}

impl HostPolicy {
    fn validate(self, host: &str) -> Result<(), i32> {
        if matches!(self, Self::DnsLookup | Self::Ipv4DnsLookup) && host.is_empty() {
            return Ok(());
        }
        let (candidate, bracketed) = match self {
            Self::EndpointConnect => match host.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
            {
                Some(inner) => (inner, true),
                None => (host, false),
            },
            Self::DnsLookup | Self::Ipv4DnsLookup => (host, false),
        };
        if candidate.eq_ignore_ascii_case("localhost") {
            return Ok(());
        }
        if self == Self::Ipv4DnsLookup {
            return if candidate.parse::<std::net::Ipv4Addr>().is_ok() {
                Ok(())
            } else {
                Err(wsa_const::ERR_HOST_NOT_FOUND)
            };
        }
        match candidate.parse::<IpAddr>() {
            Ok(_) if self == Self::DnsLookup => Ok(()),
            Ok(ip) if is_local_loopback(ip) => Ok(()),
            Ok(_) if !bracketed => Err(wsa_const::ERR_NET_UNREACH),
            _ => Err(wsa_const::ERR_HOST_NOT_FOUND),
        }
    }

    fn enforce(self, name: Option<String>) -> bool {
        let Some(host_str) = name else {
            return true;
        };
        match self.validate(&host_str) {
            Ok(()) => true,
            Err(code) => {
                let event = match self {
                    Self::DnsLookup | Self::Ipv4DnsLookup => GuardEvent::DnsLookupBlocked,
                    Self::EndpointConnect => GuardEvent::ConnectBlocked,
                };
                record_guard_event(event, host_str);
                set_wsa_error(code);
                false
            }
        }
    }
}

fn enforce_loopback_sockaddr(event: GuardEvent, addr: *const u8, len: i32) -> bool {
    let parsed = decode_sockaddr(addr, len);
    if parsed.is_some_and(|ep| is_local_loopback(ep.ip())) {
        return true;
    }
    record_guard_event(event, describe_endpoint(parsed));
    set_wsa_error(wsa_const::ERR_NET_UNREACH);
    false
}

fn allow_reverse_lookup(ip: Option<IpAddr>) -> bool {
    if ip.is_some_and(is_local_loopback) {
        return true;
    }
    record_guard_event(GuardEvent::ReverseDnsBlocked, describe_endpoint(ip));
    false
}

fn sanitize_nameinfo_flags(
    sa: *const u8,
    sa_len: i32,
    wants_host: bool,
    flags: i32,
) -> Option<i32> {
    if !wants_host || (flags & wsa_const::FLAG_NUMERIC_HOST) != 0 {
        return Some(flags);
    }
    let ip = decode_sockaddr(sa, sa_len).map(|ep| ep.ip());
    if allow_reverse_lookup(ip) {
        return Some(flags);
    }
    if (flags & wsa_const::FLAG_NAME_REQD) != 0 {
        set_wsa_error(wsa_const::ERR_HOST_NOT_FOUND);
        return None;
    }
    Some(flags | wsa_const::FLAG_NUMERIC_HOST)
}

fn is_stream_socket(sock: SocketHandle) -> bool {
    const SOL_SOCKET: i32 = 0xFFFF;
    const SO_TYPE: i32 = 0x1008;
    const SOCK_STREAM: i32 = 1;
    let mut sock_type = 0i32;
    let mut opt_len = size_of::<i32>() as i32;
    let getsockopt = host!(
        "ws2_32.dll",
        "getsockopt": extern "system" fn(SocketHandle, i32, i32, *mut i32, *mut i32) -> i32
    );
    getsockopt(sock, SOL_SOCKET, SO_TYPE, &mut sock_type, &mut opt_len) == 0
        && sock_type == SOCK_STREAM
}

fn allow_datagram_target(sock: SocketHandle, to: *const u8, to_len: i32) -> bool {
    to.is_null()
        || is_stream_socket(sock)
        || enforce_loopback_sockaddr(GuardEvent::DatagramBlocked, to, to_len)
}

/// Copies a caller `sockaddr` into private storage, rewrites `0.0.0.0` -> `127.0.0.1`
/// or `::` -> `::1` while preserving port/scope/trailing bytes, and invokes `bind_fn`.
fn bind_rewritten_loopback(
    sock: SocketHandle,
    original: *const u8,
    len: i32,
    parsed: SocketAddr,
    bind_fn: extern "system" fn(SocketHandle, *const u8, i32) -> i32,
) -> i32 {
    let byte_len = len as usize;
    let mut stack_copy = [0u8; 28];
    let mut heap_copy = Vec::<u8>::new();
    let scratch_ptr = if byte_len <= stack_copy.len() {
        stack_copy.as_mut_ptr()
    } else {
        heap_copy.reserve_exact(byte_len);
        heap_copy.as_mut_ptr()
    };

    // SAFETY: `original` was validated for `byte_len` bytes by `decode_sockaddr`,
    // and `scratch_ptr` owns at least `byte_len` writable bytes for the call duration.
    unsafe {
        ptr::copy_nonoverlapping(original, scratch_ptr, byte_len);
        match parsed {
            SocketAddr::V4(_) => scratch_ptr.add(4).cast::<[u8; 4]>().write([127, 0, 0, 1]),
            SocketAddr::V6(_) => scratch_ptr.add(23).write(1),
        }
    }
    bind_fn(sock, scratch_ptr, len)
}

type ConnectExFn = extern "system" fn(
    SocketHandle,
    *const u8,
    i32,
    *const c_void,
    u32,
    *mut u32,
    *mut c_void,
) -> i32;

type WsaIoctlFn = extern "system" fn(
    SocketHandle,
    u32,
    *const c_void,
    u32,
    *mut c_void,
    u32,
    *mut u32,
    *mut c_void,
    *const c_void,
) -> i32;

struct IoctlInvocation {
    sock: SocketHandle,
    ctrl_code: u32,
    in_buf: *const c_void,
    in_len: u32,
    out_buf: *mut c_void,
    out_len: u32,
    bytes_out: *mut u32,
    ovl: *mut c_void,
    comp_fn: *const c_void,
}

/// Guarded `ConnectEx` thunk returned by `WSAIoctl(SIO_GET_EXTENSION_FUNCTION_POINTER)`.
extern "system" fn guarded_connect_ex(
    sock: SocketHandle,
    sockaddr: *const u8,
    addrlen: i32,
    send_buf: *const c_void,
    send_len: u32,
    bytes_sent: *mut u32,
    ovl: *mut c_void,
) -> i32 {
    if !enforce_loopback_sockaddr(GuardEvent::ConnectBlocked, sockaddr, addrlen) {
        return 0;
    }
    let host_ioctl = host!("ws2_32.dll", "WSAIoctl": WsaIoctlFn);
    let mut real_fn: Option<ConnectExFn> = None;
    let mut bytes_returned = 0u32;
    let rc = host_ioctl(
        sock,
        wsa_const::IOCTL_EXT_FN_PTR,
        ptr::from_ref(&GUID_CONNECTEX).cast(),
        size_of::<WsaGuid>() as u32,
        ptr::from_mut(&mut real_fn).cast(),
        size_of::<Option<ConnectExFn>>() as u32,
        &mut bytes_returned,
        null_mut(),
        null(),
    );
    match (rc, real_fn) {
        (0, Some(invoke)) => invoke(sock, sockaddr, addrlen, send_buf, send_len, bytes_sent, ovl),
        _ => 0,
    }
}

/// Inspects a `SIO_GET_EXTENSION_FUNCTION_POINTER` input GUID before the host
/// provider can overwrite an aliased buffer.
fn guarded_extension_target(in_buf: *const c_void, in_len: u32) -> Option<*const ()> {
    if in_buf.is_null() || (in_len as usize) < size_of::<WsaGuid>() {
        return None;
    }
    // SAFETY: Caller declared at least `size_of::<WsaGuid>()` readable bytes.
    let requested = unsafe { in_buf.cast::<WsaGuid>().read_unaligned() };
    if requested == GUID_CONNECTEX {
        Some(guarded_connect_ex as *const ())
    } else if requested == GUID_WSASENDMSG {
        Some(WSASendMsg as *const ())
    } else {
        None
    }
}

/// Core `WSAIoctl` enforcement shared by the FFI export and unit tests.
///
/// Rejects multi-pointer RIO queries and rejects deferred/async queries
/// (`overlapped` or `completion` non-null) for guarded extension pointers so no
/// deferred completion can write an unguarded host pointer after returning.
fn execute_guarded_ioctl(
    req: IoctlInvocation,
    provider: impl FnOnce(&IoctlInvocation) -> i32,
    report_err: impl FnOnce(i32),
) -> i32 {
    if req.ctrl_code == wsa_const::IOCTL_MULTI_EXT_FN_PTR {
        report_err(wsa_const::ERR_INVALID);
        return wsa_const::ERR_SOCKET;
    }

    let guarded_ptr = if req.ctrl_code == wsa_const::IOCTL_EXT_FN_PTR {
        guarded_extension_target(req.in_buf, req.in_len)
    } else {
        None
    };

    if guarded_ptr.is_some() {
        let is_async_query = !req.ovl.is_null() || !req.comp_fn.is_null();
        let lacks_output_room =
            req.out_buf.is_null() || (req.out_len as usize) < size_of::<*const ()>();
        if is_async_query || lacks_output_room {
            report_err(wsa_const::ERR_INVALID);
            return wsa_const::ERR_SOCKET;
        }
    }

    let status = provider(&req);
    if status == 0 {
        if let Some(replacement) = guarded_ptr {
            // SAFETY: Validated non-null `out_buf` with room for one pointer above.
            unsafe { req.out_buf.cast::<*const ()>().write_unaligned(replacement) };
        }
    }
    status
}

// === Winsock Connect & Control Exports ===

pub extern "system" fn connect(sock: SocketHandle, sockaddr: *const u8, addrlen: i32) -> i32 {
    if !enforce_loopback_sockaddr(GuardEvent::ConnectBlocked, sockaddr, addrlen) {
        return wsa_const::ERR_SOCKET;
    }
    let forward =
        host!("ws2_32.dll", "connect": extern "system" fn(SocketHandle, *const u8, i32) -> i32);
    forward(sock, sockaddr, addrlen)
}

pub extern "system" fn WSAConnect(
    sock: SocketHandle,
    sockaddr: *const u8,
    addrlen: i32,
    caller_buf: *const c_void,
    callee_buf: *mut c_void,
    send_qos: *const c_void,
    recv_qos: *const c_void,
) -> i32 {
    if !enforce_loopback_sockaddr(GuardEvent::ConnectBlocked, sockaddr, addrlen) {
        return wsa_const::ERR_SOCKET;
    }
    let forward = host!(
        "ws2_32.dll",
        "WSAConnect": extern "system" fn(
            SocketHandle, *const u8, i32, *const c_void, *mut c_void, *const c_void, *const c_void
        ) -> i32
    );
    forward(
        sock, sockaddr, addrlen, caller_buf, callee_buf, send_qos, recv_qos,
    )
}

pub extern "system" fn WSAConnectByNameA(
    sock: SocketHandle,
    nodename: *const c_char,
    servname: *const c_char,
    local_addr_len: *mut u32,
    local_addr: *mut c_void,
    remote_addr_len: *mut u32,
    remote_addr: *mut c_void,
    timeout_ptr: *const c_void,
    reserved_ptr: *mut c_void,
) -> i32 {
    if !HostPolicy::EndpointConnect.enforce(read_ansi(nodename)) {
        return 0;
    }
    let forward = host!(
        "ws2_32.dll",
        "WSAConnectByNameA": extern "system" fn(
            SocketHandle, *const c_char, *const c_char, *mut u32, *mut c_void, *mut u32, *mut c_void, *const c_void, *mut c_void
        ) -> i32
    );
    forward(
        sock,
        nodename,
        servname,
        local_addr_len,
        local_addr,
        remote_addr_len,
        remote_addr,
        timeout_ptr,
        reserved_ptr,
    )
}

pub extern "system" fn WSAConnectByNameW(
    sock: SocketHandle,
    nodename: *const u16,
    servname: *const u16,
    local_addr_len: *mut u32,
    local_addr: *mut c_void,
    remote_addr_len: *mut u32,
    remote_addr: *mut c_void,
    timeout_ptr: *const c_void,
    reserved_ptr: *mut c_void,
) -> i32 {
    if !HostPolicy::EndpointConnect.enforce(read_wide(nodename)) {
        return 0;
    }
    let forward = host!(
        "ws2_32.dll",
        "WSAConnectByNameW": extern "system" fn(
            SocketHandle, *const u16, *const u16, *mut u32, *mut c_void, *mut u32, *mut c_void, *const c_void, *mut c_void
        ) -> i32
    );
    forward(
        sock,
        nodename,
        servname,
        local_addr_len,
        local_addr,
        remote_addr_len,
        remote_addr,
        timeout_ptr,
        reserved_ptr,
    )
}

pub extern "system" fn WSAConnectByList(
    sock: SocketHandle,
    addr_list: *const u8,
    local_addr_len: *mut u32,
    local_addr: *mut c_void,
    remote_addr_len: *mut u32,
    remote_addr: *mut c_void,
    timeout_ptr: *const c_void,
    reserved_ptr: *mut c_void,
) -> i32 {
    if !addr_list.is_null() {
        let header = addr_list.cast::<RawSocketAddressList>();
        // SAFETY: Title supplies a valid `SOCKET_ADDRESS_LIST` with `count` entries.
        let count = unsafe { ptr::addr_of!((*header).count).read_unaligned() };
        for idx in 0..count {
            // SAFETY: `idx` is bounded by `count`; unaligned read copies each descriptor.
            let candidate = unsafe {
                ptr::addr_of!((*header).entries)
                    .cast::<RawSocketAddress>()
                    .add(idx as usize)
                    .read_unaligned()
            };
            if !enforce_loopback_sockaddr(GuardEvent::ConnectBlocked, candidate.addr, candidate.len)
            {
                return 0;
            }
        }
    }
    let forward = host!(
        "ws2_32.dll",
        "WSAConnectByList": extern "system" fn(
            SocketHandle, *const u8, *mut u32, *mut c_void, *mut u32, *mut c_void, *const c_void, *mut c_void
        ) -> i32
    );
    forward(
        sock,
        addr_list,
        local_addr_len,
        local_addr,
        remote_addr_len,
        remote_addr,
        timeout_ptr,
        reserved_ptr,
    )
}

pub extern "system" fn WSAJoinLeaf(
    sock: SocketHandle,
    sockaddr: *const u8,
    addrlen: i32,
    caller_buf: *const c_void,
    callee_buf: *mut c_void,
    send_qos: *const c_void,
    recv_qos: *const c_void,
    join_flags: u32,
) -> SocketHandle {
    if !enforce_loopback_sockaddr(GuardEvent::ConnectBlocked, sockaddr, addrlen) {
        return wsa_const::BAD_SOCKET;
    }
    let forward = host!(
        "ws2_32.dll",
        "WSAJoinLeaf": extern "system" fn(
            SocketHandle, *const u8, i32, *const c_void, *mut c_void, *const c_void, *const c_void, u32
        ) -> SocketHandle
    );
    forward(
        sock, sockaddr, addrlen, caller_buf, callee_buf, send_qos, recv_qos, join_flags,
    )
}

pub extern "system" fn WSAIoctl(
    sock: SocketHandle,
    ctrl_code: u32,
    in_buf: *const c_void,
    in_len: u32,
    out_buf: *mut c_void,
    out_len: u32,
    bytes_out: *mut u32,
    ovl: *mut c_void,
    comp_fn: *const c_void,
) -> i32 {
    let host_ioctl = host!("ws2_32.dll", "WSAIoctl": WsaIoctlFn);
    let invocation = IoctlInvocation {
        sock,
        ctrl_code,
        in_buf,
        in_len,
        out_buf,
        out_len,
        bytes_out,
        ovl,
        comp_fn,
    };
    execute_guarded_ioctl(
        invocation,
        |req| {
            host_ioctl(
                req.sock,
                req.ctrl_code,
                req.in_buf,
                req.in_len,
                req.out_buf,
                req.out_len,
                req.bytes_out,
                req.ovl,
                req.comp_fn,
            )
        },
        set_wsa_error,
    )
}

// === Winsock Datagram & Bind Exports ===

pub extern "system" fn sendto(
    sock: SocketHandle,
    payload: *const u8,
    payload_len: i32,
    send_flags: i32,
    dest_addr: *const u8,
    dest_len: i32,
) -> i32 {
    if !allow_datagram_target(sock, dest_addr, dest_len) {
        return wsa_const::ERR_SOCKET;
    }
    let forward = host!(
        "ws2_32.dll",
        "sendto": extern "system" fn(SocketHandle, *const u8, i32, i32, *const u8, i32) -> i32
    );
    forward(sock, payload, payload_len, send_flags, dest_addr, dest_len)
}

pub extern "system" fn WSASendTo(
    sock: SocketHandle,
    wsabufs: *const c_void,
    buf_count: u32,
    bytes_sent: *mut u32,
    send_flags: u32,
    dest_addr: *const u8,
    dest_len: i32,
    ovl: *mut c_void,
    comp_fn: *const c_void,
) -> i32 {
    if !allow_datagram_target(sock, dest_addr, dest_len) {
        return wsa_const::ERR_SOCKET;
    }
    let forward = host!(
        "ws2_32.dll",
        "WSASendTo": extern "system" fn(
            SocketHandle, *const c_void, u32, *mut u32, u32, *const u8, i32, *mut c_void, *const c_void
        ) -> i32
    );
    forward(
        sock, wsabufs, buf_count, bytes_sent, send_flags, dest_addr, dest_len, ovl, comp_fn,
    )
}

pub extern "system" fn WSASendMsg(
    sock: SocketHandle,
    msg_ptr: *const c_void,
    send_flags: u32,
    bytes_sent: *mut u32,
    ovl: *mut c_void,
    comp_fn: *const c_void,
) -> i32 {
    if !msg_ptr.is_null() {
        // SAFETY: `WSAMSG` begins with `(LPSOCKADDR name, INT namelen)` matching `RawSocketAddress`.
        let dest = unsafe { msg_ptr.cast::<RawSocketAddress>().read_unaligned() };
        if !dest.addr.is_null()
            && !enforce_loopback_sockaddr(GuardEvent::DatagramBlocked, dest.addr, dest.len)
        {
            return wsa_const::ERR_SOCKET;
        }
    }
    let forward = host!(
        "ws2_32.dll",
        "WSASendMsg": extern "system" fn(
            SocketHandle, *const c_void, u32, *mut u32, *mut c_void, *const c_void
        ) -> i32
    );
    forward(sock, msg_ptr, send_flags, bytes_sent, ovl, comp_fn)
}

fn is_blocked_multicast_sockopt(level: i32, optname: i32) -> bool {
    match level {
        wsa_const::IPPROTO_IP => matches!(
            optname,
            wsa_const::IP_ADD_MEMBERSHIP
                | wsa_const::IP_ADD_SOURCE_MEMBERSHIP
                | wsa_const::MCAST_JOIN_GROUP
                | wsa_const::MCAST_JOIN_SOURCE_GROUP
        ),
        wsa_const::IPPROTO_IPV6 => matches!(
            optname,
            wsa_const::IPV6_ADD_MEMBERSHIP
                | wsa_const::MCAST_JOIN_GROUP
                | wsa_const::MCAST_JOIN_SOURCE_GROUP
        ),
        _ => false,
    }
}

pub extern "system" fn setsockopt(
    sock: SocketHandle,
    level: i32,
    optname: i32,
    optval: *const c_char,
    optlen: i32,
) -> i32 {
    if is_blocked_multicast_sockopt(level, optname) {
        record_guard_event(
            GuardEvent::MulticastBlocked,
            format!("level={level} opt={optname}"),
        );
        set_wsa_error(wsa_const::ERR_ACCESS);
        return wsa_const::ERR_SOCKET;
    }
    let forward = host!(
        "ws2_32.dll",
        "setsockopt": extern "system" fn(SocketHandle, i32, i32, *const c_char, i32) -> i32
    );
    forward(sock, level, optname, optval, optlen)
}

pub extern "system" fn bind(sock: SocketHandle, sockaddr: *const u8, addrlen: i32) -> i32 {
    let parsed = decode_sockaddr(sockaddr, addrlen);
    let Some(endpoint) = parsed.filter(|ep| is_local_loopback(ep.ip()) || ep.ip().is_unspecified())
    else {
        record_guard_event(GuardEvent::BindBlocked, describe_endpoint(parsed));
        set_wsa_error(wsa_const::ERR_ADDR_NOT_AVAIL);
        return wsa_const::ERR_SOCKET;
    };

    let host_bind =
        host!("ws2_32.dll", "bind": extern "system" fn(SocketHandle, *const u8, i32) -> i32);
    if endpoint.ip().is_unspecified() {
        record_guard_event(GuardEvent::WildcardBindRewritten, endpoint.to_string());
        bind_rewritten_loopback(sock, sockaddr, addrlen, endpoint, host_bind)
    } else {
        host_bind(sock, sockaddr, addrlen)
    }
}

// === Winsock Forward & Reverse Name Resolution Exports ===

pub extern "system" fn getaddrinfo(
    nodename: *const c_char,
    servname: *const c_char,
    hints_ptr: *const c_void,
    out_list: *mut *mut c_void,
) -> i32 {
    if !HostPolicy::DnsLookup.enforce(read_ansi(nodename)) {
        return wsa_const::ERR_HOST_NOT_FOUND;
    }
    let forward = host!(
        "ws2_32.dll",
        "getaddrinfo": extern "system" fn(*const c_char, *const c_char, *const c_void, *mut *mut c_void) -> i32
    );
    forward(nodename, servname, hints_ptr, out_list)
}

pub extern "system" fn GetAddrInfoW(
    nodename: *const u16,
    servname: *const u16,
    hints_ptr: *const c_void,
    out_list: *mut *mut c_void,
) -> i32 {
    if !HostPolicy::DnsLookup.enforce(read_wide(nodename)) {
        return wsa_const::ERR_HOST_NOT_FOUND;
    }
    let forward = host!(
        "ws2_32.dll",
        "GetAddrInfoW": extern "system" fn(*const u16, *const u16, *const c_void, *mut *mut c_void) -> i32
    );
    forward(nodename, servname, hints_ptr, out_list)
}

pub extern "system" fn GetAddrInfoExA(
    host_name: *const c_char,
    serv_name: *const c_char,
    ns_id: u32,
    nsp_guid: *const c_void,
    hints_ptr: *const c_void,
    out_list: *mut *mut c_void,
    timeout_ptr: *const c_void,
    ovl: *mut c_void,
    comp_fn: *const c_void,
    cancel_handle: *mut RawHandle,
) -> i32 {
    if !HostPolicy::DnsLookup.enforce(read_ansi(host_name)) {
        return wsa_const::ERR_HOST_NOT_FOUND;
    }
    let forward = host!(
        "ws2_32.dll",
        "GetAddrInfoExA": extern "system" fn(
            *const c_char, *const c_char, u32, *const c_void, *const c_void, *mut *mut c_void, *const c_void, *mut c_void, *const c_void, *mut RawHandle
        ) -> i32
    );
    forward(
        host_name,
        serv_name,
        ns_id,
        nsp_guid,
        hints_ptr,
        out_list,
        timeout_ptr,
        ovl,
        comp_fn,
        cancel_handle,
    )
}

pub extern "system" fn GetAddrInfoExW(
    host_name: *const u16,
    serv_name: *const u16,
    ns_id: u32,
    nsp_guid: *const c_void,
    hints_ptr: *const c_void,
    out_list: *mut *mut c_void,
    timeout_ptr: *const c_void,
    ovl: *mut c_void,
    comp_fn: *const c_void,
    cancel_handle: *mut RawHandle,
) -> i32 {
    if !HostPolicy::DnsLookup.enforce(read_wide(host_name)) {
        return wsa_const::ERR_HOST_NOT_FOUND;
    }
    let forward = host!(
        "ws2_32.dll",
        "GetAddrInfoExW": extern "system" fn(
            *const u16, *const u16, u32, *const c_void, *const c_void, *mut *mut c_void, *const c_void, *mut c_void, *const c_void, *mut RawHandle
        ) -> i32
    );
    forward(
        host_name,
        serv_name,
        ns_id,
        nsp_guid,
        hints_ptr,
        out_list,
        timeout_ptr,
        ovl,
        comp_fn,
        cancel_handle,
    )
}

pub extern "system" fn gethostbyname(host_name: *const c_char) -> *mut c_void {
    if !HostPolicy::Ipv4DnsLookup.enforce(read_ansi(host_name)) {
        return null_mut();
    }
    let forward =
        host!("ws2_32.dll", "gethostbyname": extern "system" fn(*const c_char) -> *mut c_void);
    forward(host_name)
}

pub extern "system" fn WSAAsyncGetHostByName(
    hwnd: RawHandle,
    wmsg: u32,
    host_name: *const c_char,
    out_buf: *mut c_char,
    out_buf_len: i32,
) -> RawHandle {
    if !HostPolicy::Ipv4DnsLookup.enforce(read_ansi(host_name)) {
        return null_mut();
    }
    let forward = host!(
        "ws2_32.dll",
        "WSAAsyncGetHostByName": extern "system" fn(RawHandle, u32, *const c_char, *mut c_char, i32) -> RawHandle
    );
    forward(hwnd, wmsg, host_name, out_buf, out_buf_len)
}

pub extern "system" fn WSALookupServiceBeginA(
    _query_set: *const c_void,
    _ctrl_flags: u32,
    _out_lookup: *mut RawHandle,
) -> i32 {
    record_guard_event(GuardEvent::NamespaceBlocked, String::from("any"));
    set_wsa_error(wsa_const::ERR_SERVICE_NOT_FOUND);
    wsa_const::ERR_SOCKET
}

pub extern "system" fn WSALookupServiceBeginW(
    query_set: *const c_void,
    ctrl_flags: u32,
    out_lookup: *mut RawHandle,
) -> i32 {
    WSALookupServiceBeginA(query_set, ctrl_flags, out_lookup)
}

pub extern "system" fn gethostbyaddr(
    addr_bytes: *const c_char,
    addr_len: i32,
    addr_family: i32,
) -> *mut c_void {
    if !allow_reverse_lookup(decode_raw_ip(addr_bytes, addr_len, addr_family)) {
        set_wsa_error(wsa_const::ERR_HOST_NOT_FOUND);
        return null_mut();
    }
    let forward = host!(
        "ws2_32.dll",
        "gethostbyaddr": extern "system" fn(*const c_char, i32, i32) -> *mut c_void
    );
    forward(addr_bytes, addr_len, addr_family)
}

pub extern "system" fn WSAAsyncGetHostByAddr(
    hwnd: RawHandle,
    wmsg: u32,
    addr_bytes: *const c_char,
    addr_len: i32,
    addr_family: i32,
    out_buf: *mut c_char,
    out_buf_len: i32,
) -> RawHandle {
    if !allow_reverse_lookup(decode_raw_ip(addr_bytes, addr_len, addr_family)) {
        set_wsa_error(wsa_const::ERR_HOST_NOT_FOUND);
        return null_mut();
    }
    let forward = host!(
        "ws2_32.dll",
        "WSAAsyncGetHostByAddr": extern "system" fn(
            RawHandle, u32, *const c_char, i32, i32, *mut c_char, i32
        ) -> RawHandle
    );
    forward(
        hwnd,
        wmsg,
        addr_bytes,
        addr_len,
        addr_family,
        out_buf,
        out_buf_len,
    )
}

pub extern "system" fn getnameinfo(
    sockaddr: *const u8,
    addrlen: i32,
    host_buf: *mut c_char,
    host_len: u32,
    serv_buf: *mut c_char,
    serv_len: u32,
    ni_flags: i32,
) -> i32 {
    let Some(filtered_flags) =
        sanitize_nameinfo_flags(sockaddr, addrlen, !host_buf.is_null(), ni_flags)
    else {
        return wsa_const::ERR_HOST_NOT_FOUND;
    };
    let forward = host!(
        "ws2_32.dll",
        "getnameinfo": extern "system" fn(*const u8, i32, *mut c_char, u32, *mut c_char, u32, i32) -> i32
    );
    forward(
        sockaddr,
        addrlen,
        host_buf,
        host_len,
        serv_buf,
        serv_len,
        filtered_flags,
    )
}

pub extern "system" fn GetNameInfoW(
    sockaddr: *const u8,
    addrlen: i32,
    host_buf: *mut u16,
    host_len: u32,
    serv_buf: *mut u16,
    serv_len: u32,
    ni_flags: i32,
) -> i32 {
    let Some(filtered_flags) =
        sanitize_nameinfo_flags(sockaddr, addrlen, !host_buf.is_null(), ni_flags)
    else {
        return wsa_const::ERR_HOST_NOT_FOUND;
    };
    let forward = host!(
        "ws2_32.dll",
        "GetNameInfoW": extern "system" fn(*const u8, i32, *mut u16, u32, *mut u16, u32, i32) -> i32
    );
    forward(
        sockaddr,
        addrlen,
        host_buf,
        host_len,
        serv_buf,
        serv_len,
        filtered_flags,
    )
}

// === WinHTTP Offline Guards ===

pub extern "system" fn WinHttpConnect(
    session_handle: RawHandle,
    server_name: *const u16,
    server_port: u16,
    reserved_word: u32,
) -> RawHandle {
    if let Some(host_str) = read_wide(server_name) {
        if HostPolicy::EndpointConnect.validate(&host_str).is_err() {
            record_guard_event(
                GuardEvent::HttpConnectBlocked,
                format!("{host_str}:{server_port}"),
            );
            // SAFETY: Win32 thread-local last-error setter with no pointer arguments.
            unsafe { SetLastError(winhttp_const::ERR_CANNOT_CONNECT) };
            return null_mut();
        }
    }
    let forward = host!(
        "winhttp.dll",
        "WinHttpConnect": extern "system" fn(RawHandle, *const u16, u16, u32) -> RawHandle
    );
    forward(session_handle, server_name, server_port, reserved_word)
}

pub extern "system" fn WinHttpOpen(
    user_agent: *const u16,
    access_type: u32,
    _proxy_name: *const u16,
    _proxy_bypass: *const u16,
    open_flags: u32,
) -> RawHandle {
    if access_type != winhttp_const::ACCESS_NO_PROXY {
        record_guard_event(
            GuardEvent::HttpProxyIgnored,
            format!("access type {access_type}"),
        );
    }
    let forward = host!(
        "winhttp.dll",
        "WinHttpOpen": extern "system" fn(*const u16, u32, *const u16, *const u16, u32) -> RawHandle
    );
    forward(
        user_agent,
        winhttp_const::ACCESS_NO_PROXY,
        null(),
        null(),
        open_flags,
    )
}

pub extern "system" fn WinHttpSetOption(
    session_or_req: RawHandle,
    opt_id: u32,
    opt_buf: *const c_void,
    opt_len: u32,
) -> i32 {
    if opt_id == winhttp_const::OPT_PROXY {
        record_guard_event(
            GuardEvent::HttpProxyIgnored,
            String::from("WINHTTP_OPTION_PROXY"),
        );
        return 1;
    }
    let forward = host!(
        "winhttp.dll",
        "WinHttpSetOption": extern "system" fn(RawHandle, u32, *const c_void, u32) -> i32
    );
    forward(session_or_req, opt_id, opt_buf, opt_len)
}

fn deny_auto_proxy() -> u32 {
    record_guard_event(GuardEvent::HttpAutoProxyBlocked, String::from("WPAD/PAC"));
    winhttp_const::ERR_AUTODETECT_FAILED
}

pub extern "system" fn WinHttpDetectAutoProxyConfigUrl(
    _detect_flags: u32,
    _out_auto_config_url: *mut *mut u16,
) -> i32 {
    // SAFETY: Win32 thread-local last-error setter with no pointer arguments.
    unsafe { SetLastError(deny_auto_proxy()) };
    0
}

pub extern "system" fn WinHttpGetProxyForUrl(
    _session_handle: RawHandle,
    _target_url: *const u16,
    _autoproxy_opts: *const c_void,
    _out_proxy_info: *mut c_void,
) -> i32 {
    // SAFETY: Win32 thread-local last-error setter with no pointer arguments.
    unsafe { SetLastError(deny_auto_proxy()) };
    0
}

pub extern "system" fn WinHttpGetProxyForUrlEx(
    _resolver_handle: RawHandle,
    _target_url: *const u16,
    _autoproxy_opts: *const c_void,
    _ctx_token: usize,
) -> u32 {
    deny_auto_proxy()
}

pub extern "system" fn WinHttpGetProxyForUrlEx2(
    _resolver_handle: RawHandle,
    _target_url: *const u16,
    _autoproxy_opts: *const c_void,
    _iface_sel_len: u32,
    _iface_sel_ptr: *const u8,
    _ctx_token: usize,
) -> u32 {
    deny_auto_proxy()
}

pub extern "system" fn WinHttpGetProxySettingsEx(
    _resolver_handle: RawHandle,
    _settings_type: i32,
    _settings_params: *const c_void,
    _ctx_token: usize,
) -> u32 {
    deny_auto_proxy()
}

// === Defense-in-Depth Offline Stubs (`iphlpapi.dll`, `mfreadwrite.dll`, `crypt32.dll`) ===

pub extern "system" fn IcmpSendEcho(
    _icmp_handle: RawHandle,
    dest_addr: u32,
    _req_data: *const c_void,
    _req_size: u16,
    _req_opts: *const c_void,
    _reply_buf: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    record_guard_event(
        GuardEvent::IcmpArpBlocked,
        format!("IcmpSendEcho({dest_addr:#x})"),
    );
    // SAFETY: Sets current thread's Win32 last-error code.
    unsafe { SetLastError(offline_const::ERROR_NETWORK_UNREACHABLE) };
    0
}

pub extern "system" fn IcmpSendEcho2(
    _icmp_handle: RawHandle,
    _event: RawHandle,
    _apc_routine: *const c_void,
    _apc_ctx: *const c_void,
    dest_addr: u32,
    _req_data: *const c_void,
    _req_size: u16,
    _req_opts: *const c_void,
    _reply_buf: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    record_guard_event(
        GuardEvent::IcmpArpBlocked,
        format!("IcmpSendEcho2({dest_addr:#x})"),
    );
    // SAFETY: Sets current thread's Win32 last-error code.
    unsafe { SetLastError(offline_const::ERROR_NETWORK_UNREACHABLE) };
    0
}

pub extern "system" fn IcmpSendEcho2Ex(
    _icmp_handle: RawHandle,
    _event: RawHandle,
    _apc_routine: *const c_void,
    _apc_ctx: *const c_void,
    _src_addr: u32,
    dest_addr: u32,
    _req_data: *const c_void,
    _req_size: u16,
    _req_opts: *const c_void,
    _reply_buf: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    record_guard_event(
        GuardEvent::IcmpArpBlocked,
        format!("IcmpSendEcho2Ex({dest_addr:#x})"),
    );
    // SAFETY: Sets current thread's Win32 last-error code.
    unsafe { SetLastError(offline_const::ERROR_NETWORK_UNREACHABLE) };
    0
}

pub extern "system" fn Icmp6SendEcho2(
    _icmp_handle: RawHandle,
    _event: RawHandle,
    _apc_routine: *const c_void,
    _apc_ctx: *const c_void,
    _src_addr: *const c_void,
    _dest_addr: *const c_void,
    _req_data: *const c_void,
    _req_size: u16,
    _req_opts: *const c_void,
    _reply_buf: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    record_guard_event(GuardEvent::IcmpArpBlocked, String::from("Icmp6SendEcho2"));
    // SAFETY: Sets current thread's Win32 last-error code.
    unsafe { SetLastError(offline_const::ERROR_NETWORK_UNREACHABLE) };
    0
}

pub extern "system" fn SendARP(
    dest_ip: u32,
    _src_ip: u32,
    _mac_addr: *mut c_void,
    phy_addr_len: *mut u32,
) -> u32 {
    record_guard_event(GuardEvent::IcmpArpBlocked, format!("SendARP({dest_ip:#x})"));
    if !phy_addr_len.is_null() {
        // SAFETY: Caller supplies a writable output length pointer.
        unsafe { *phy_addr_len = 0 };
    }
    offline_const::ERROR_NETWORK_UNREACHABLE
}

pub extern "system" fn MFCreateSourceReaderFromURL(
    url: *const u16,
    _attrs: *mut c_void,
    out_reader: *mut *mut c_void,
) -> i32 {
    if !out_reader.is_null() {
        // SAFETY: Caller supplies a writable COM output pointer.
        unsafe { *out_reader = null_mut() };
    }
    let target = read_wide(url).unwrap_or_else(|| String::from("<null>"));
    record_guard_event(GuardEvent::MediaUrlBlocked, target);
    offline_const::MF_E_UNSUPPORTED_SCHEME
}

pub extern "system" fn CryptRetrieveObjectByUrlW(
    url: *const u16,
    _obj_oid: *const c_char,
    _flags: u32,
    _timeout: u32,
    out_obj: *mut *mut c_void,
    _async_handle: RawHandle,
    _creds: *const c_void,
    _verify_ctx: *mut c_void,
    _aux_info: *mut c_void,
) -> i32 {
    if !out_obj.is_null() {
        // SAFETY: Caller supplies a writable output pointer.
        unsafe { *out_obj = null_mut() };
    }
    let target = read_wide(url).unwrap_or_else(|| String::from("<null>"));
    record_guard_event(GuardEvent::CryptUrlBlocked, target);
    // SAFETY: Sets current thread's Win32 last-error code.
    unsafe { SetLastError(offline_const::ERROR_NETWORK_UNREACHABLE) };
    0
}

pub extern "system" fn CryptRetrieveObjectByUrlA(
    url: *const c_char,
    _obj_oid: *const c_char,
    _flags: u32,
    _timeout: u32,
    out_obj: *mut *mut c_void,
    _async_handle: RawHandle,
    _creds: *const c_void,
    _verify_ctx: *mut c_void,
    _aux_info: *mut c_void,
) -> i32 {
    if !out_obj.is_null() {
        // SAFETY: Caller supplies a writable output pointer.
        unsafe { *out_obj = null_mut() };
    }
    let target = read_ansi(url).unwrap_or_else(|| String::from("<null>"));
    record_guard_event(GuardEvent::CryptUrlBlocked, target);
    // SAFETY: Sets current thread's Win32 last-error code.
    unsafe { SetLastError(offline_const::ERROR_NETWORK_UNREACHABLE) };
    0
}

fn build_winsock_exports() -> Vec<HleExport> {
    let mut table = Vec::with_capacity(32);
    // Socket connects, binds, datagrams, sockopts, and ioctl controls (plus Winsock 1.1 ordinals).
    table.push(hle_export!(bind));
    table.push(HleExport {
        name: "#2",
        address: bind as *const () as usize,
    });
    table.push(hle_export!(connect));
    table.push(HleExport {
        name: "#4",
        address: connect as *const () as usize,
    });
    table.push(hle_export!(sendto));
    table.push(HleExport {
        name: "#20",
        address: sendto as *const () as usize,
    });
    table.push(hle_export!(setsockopt));
    table.push(HleExport {
        name: "#21",
        address: setsockopt as *const () as usize,
    });
    table.extend([
        hle_export!(WSAIoctl),
        hle_export!(WSAConnect),
        hle_export!(WSAJoinLeaf),
        hle_export!(WSAConnectByList),
        hle_export!(WSASendMsg),
        hle_export!(WSAConnectByNameA),
        hle_export!(WSASendTo),
        hle_export!(WSAConnectByNameW),
    ]);
    // Forward & reverse resolution exports (plus Winsock 1.1 ordinals).
    table.push(hle_export!(gethostbyaddr));
    table.push(HleExport {
        name: "#51",
        address: gethostbyaddr as *const () as usize,
    });
    table.push(hle_export!(gethostbyname));
    table.push(HleExport {
        name: "#52",
        address: gethostbyname as *const () as usize,
    });
    table.push(hle_export!(WSAAsyncGetHostByAddr));
    table.push(HleExport {
        name: "#102",
        address: WSAAsyncGetHostByAddr as *const () as usize,
    });
    table.push(hle_export!(WSAAsyncGetHostByName));
    table.push(HleExport {
        name: "#103",
        address: WSAAsyncGetHostByName as *const () as usize,
    });
    table.extend([
        hle_export!(getaddrinfo),
        hle_export!(GetAddrInfoW),
        hle_export!(GetAddrInfoExA),
        hle_export!(GetAddrInfoExW),
        hle_export!(WSALookupServiceBeginA),
        hle_export!(WSALookupServiceBeginW),
        hle_export!(getnameinfo),
        hle_export!(GetNameInfoW),
    ]);
    table
}

fn build_winhttp_exports() -> [HleExport; 8] {
    [
        hle_export!(WinHttpOpen),
        hle_export!(WinHttpSetOption),
        hle_export!(WinHttpGetProxyForUrl),
        hle_export!(WinHttpGetProxyForUrlEx),
        hle_export!(WinHttpConnect),
        hle_export!(WinHttpGetProxyForUrlEx2),
        hle_export!(WinHttpDetectAutoProxyConfigUrl),
        hle_export!(WinHttpGetProxySettingsEx),
    ]
}

fn build_defense_in_depth_exports() -> [HleExport; 8] {
    [
        hle_export!(IcmpSendEcho),
        hle_export!(IcmpSendEcho2),
        hle_export!(IcmpSendEcho2Ex),
        hle_export!(Icmp6SendEcho2),
        hle_export!(SendARP),
        hle_export!(MFCreateSourceReaderFromURL),
        hle_export!(CryptRetrieveObjectByUrlW),
        hle_export!(CryptRetrieveObjectByUrlA),
    ]
}

pub(crate) fn module() -> HleModule {
    let mut exports = build_winsock_exports();
    exports.extend(build_winhttp_exports());
    exports.extend(build_defense_in_depth_exports());
    HleModule {
        name: "net",
        dlls: &[
            "ws2_32.dll",
            "winhttp.dll",
            "iphlpapi.dll",
            "mfreadwrite.dll",
            "crypt32.dll",
        ],
        exports,
    }
}

#[cfg(test)]
mod offline_contract {
    use super::*;

    #[test]
    fn host_policy_separates_dns_lookup_and_connect_errors() {
        let matrix = [
            ("", Err(wsa_const::ERR_HOST_NOT_FOUND), Ok(())),
            (
                "example.invalid",
                Err(wsa_const::ERR_HOST_NOT_FOUND),
                Err(wsa_const::ERR_HOST_NOT_FOUND),
            ),
            ("192.0.2.1", Err(wsa_const::ERR_NET_UNREACH), Ok(())),
            ("2001:db8::1", Err(wsa_const::ERR_NET_UNREACH), Ok(())),
            (
                "[2001:db8::1]",
                Err(wsa_const::ERR_HOST_NOT_FOUND),
                Err(wsa_const::ERR_HOST_NOT_FOUND),
            ),
            ("[::1]", Ok(()), Err(wsa_const::ERR_HOST_NOT_FOUND)),
            (
                "[::1",
                Err(wsa_const::ERR_HOST_NOT_FOUND),
                Err(wsa_const::ERR_HOST_NOT_FOUND),
            ),
        ];
        for (host, want_connect, want_lookup) in matrix {
            assert_eq!(HostPolicy::EndpointConnect.validate(host), want_connect);
            assert_eq!(HostPolicy::DnsLookup.validate(host), want_lookup);
        }
    }

    #[test]
    fn ioctl_guard_handles_aliased_buffers_and_rejects_async_or_multi_queries() {
        let mut last_err = 0i32;
        let mut out_ptr: *const () = null();
        let mut returned = 0u32;

        // Multi-pointer query (RIO) must fail immediately.
        let rio_req = IoctlInvocation {
            sock: 0,
            ctrl_code: wsa_const::IOCTL_MULTI_EXT_FN_PTR,
            in_buf: null(),
            in_len: 0,
            out_buf: null_mut(),
            out_len: 0,
            bytes_out: &mut returned,
            ovl: null_mut(),
            comp_fn: null(),
        };
        let rc = execute_guarded_ioctl(
            rio_req,
            |_| panic!("provider must not be invoked for RIO"),
            |err| last_err = err,
        );
        assert_eq!(
            (rc, last_err),
            (wsa_const::ERR_SOCKET, wsa_const::ERR_INVALID)
        );

        // Async/overlapped guarded extension query must fail before invoking provider.
        let mut fake_overlapped = 1u8;
        last_err = 0;
        let async_req = IoctlInvocation {
            sock: 0,
            ctrl_code: wsa_const::IOCTL_EXT_FN_PTR,
            in_buf: ptr::from_ref(&GUID_CONNECTEX).cast(),
            in_len: size_of::<WsaGuid>() as u32,
            out_buf: ptr::from_mut(&mut out_ptr).cast(),
            out_len: size_of::<*const ()>() as u32,
            bytes_out: &mut returned,
            ovl: ptr::from_mut(&mut fake_overlapped).cast(),
            comp_fn: null(),
        };
        let rc = execute_guarded_ioctl(
            async_req,
            |_| panic!("provider must not be invoked for async ConnectEx"),
            |err| last_err = err,
        );
        assert_eq!(
            (rc, last_err),
            (wsa_const::ERR_SOCKET, wsa_const::ERR_INVALID)
        );
        assert!(out_ptr.is_null());

        // Synchronous aliased input/output query: provider clobbers the GUID buffer
        // with a raw pointer, and our guard still substitutes `guarded_connect_ex`.
        let mut aliased = [0u8; size_of::<WsaGuid>()];
        // SAFETY: Copy `GUID_CONNECTEX` bytes into scratch buffer.
        unsafe {
            ptr::copy_nonoverlapping(
                ptr::from_ref(&GUID_CONNECTEX).cast::<u8>(),
                aliased.as_mut_ptr(),
                size_of::<WsaGuid>(),
            );
        }
        let sentinel_raw = 0x1234_5678usize as *const ();
        let aliased_req = IoctlInvocation {
            sock: 0,
            ctrl_code: wsa_const::IOCTL_EXT_FN_PTR,
            in_buf: aliased.as_ptr().cast(),
            in_len: aliased.len() as u32,
            out_buf: aliased.as_mut_ptr().cast(),
            out_len: size_of::<*const ()>() as u32,
            bytes_out: &mut returned,
            ovl: null_mut(),
            comp_fn: null(),
        };
        let rc = execute_guarded_ioctl(
            aliased_req,
            |req| {
                // SAFETY: Mock provider overwrites the aliased output buffer.
                unsafe {
                    req.out_buf
                        .cast::<*const ()>()
                        .write_unaligned(sentinel_raw)
                };
                0
            },
            |_| panic!("unexpected error"),
        );
        assert_eq!(rc, 0);
        // SAFETY: Read replaced pointer back from aliased buffer.
        let installed = unsafe { aliased.as_ptr().cast::<*const ()>().read_unaligned() };
        assert_eq!(installed, guarded_connect_ex as *const ());

        assert_eq!(
            guarded_extension_target(ptr::from_ref(&GUID_WSASENDMSG).cast(), 16),
            Some(WSASendMsg as *const ())
        );
        assert!(guarded_extension_target(ptr::from_ref(&GUID_CONNECTEX).cast(), 15).is_none());
    }

    #[test]
    fn winhttp_proxy_controls_stay_strictly_offline() {
        assert_eq!(
            WinHttpSetOption(null_mut(), winhttp_const::OPT_PROXY, null(), 0),
            1
        );
        assert_eq!(
            WinHttpGetProxyForUrlEx(null_mut(), null(), null(), 0),
            winhttp_const::ERR_AUTODETECT_FAILED
        );
        assert_eq!(
            WinHttpGetProxyForUrlEx2(null_mut(), null(), null(), 0, null(), 0),
            winhttp_const::ERR_AUTODETECT_FAILED
        );
        assert_eq!(
            WinHttpGetProxySettingsEx(null_mut(), 0, null(), 0),
            winhttp_const::ERR_AUTODETECT_FAILED
        );
    }

    #[test]
    fn wildcard_bind_rewrites_to_loopback_preserving_port_and_tail() {
        extern "system" fn verify(_: SocketHandle, ptr: *const u8, len: i32) -> i32 {
            let Some(ep) = decode_sockaddr(ptr, len) else {
                return 0;
            };
            let tail = read_bytes::<1>(ptr, len, len as usize - 1);
            i32::from(ep.ip().is_loopback() && ep.port() == 42 && tail == Some([0xbb]))
        }

        for (family, len) in [
            (wsa_const::FAMILY_IPV4, 16),
            (wsa_const::FAMILY_IPV6, 28),
            (wsa_const::FAMILY_IPV6, 32),
        ] {
            let mut raw = [0u8; 32];
            raw[0] = family as u8;
            raw[3] = 42;
            raw[len as usize - 1] = 0xbb;
            let snapshot = raw;
            let parsed = decode_sockaddr(raw.as_ptr(), len).unwrap();
            assert_eq!(
                bind_rewritten_loopback(0, raw.as_ptr(), len, parsed, verify),
                1
            );
            assert_eq!(raw, snapshot);
        }
    }

    #[test]
    fn sockaddr_and_nameinfo_keep_all_traffic_local() {
        for allowed in [
            "localhost",
            "LOCALHOST",
            "127.9.8.7",
            "[::1]",
            "::ffff:127.0.0.1",
        ] {
            assert!(HostPolicy::EndpointConnect.validate(allowed).is_ok());
        }
        for denied in [
            "",
            "localhost.invalid",
            "192.0.2.1",
            "::",
            "[::ffff:192.0.2.1]",
        ] {
            assert!(HostPolicy::EndpointConnect.validate(denied).is_err());
        }

        let mut sa = [0u8; 28];
        sa[..8].copy_from_slice(&[2, 0, 0x12, 0x34, 192, 0, 2, 1]);
        assert_eq!(decode_sockaddr(sa.as_ptr(), 15), None);
        assert_eq!(
            decode_sockaddr(sa.as_ptr(), 16),
            Some(([192, 0, 2, 1], 0x1234).into())
        );
        assert_eq!(
            sanitize_nameinfo_flags(sa.as_ptr(), 16, true, 0),
            Some(wsa_const::FLAG_NUMERIC_HOST)
        );
        assert_eq!(
            sanitize_nameinfo_flags(sa.as_ptr(), 16, false, wsa_const::FLAG_NAME_REQD),
            Some(wsa_const::FLAG_NAME_REQD)
        );

        sa[0] = wsa_const::FAMILY_IPV6 as u8;
        sa[23] = 1;
        assert_eq!(decode_sockaddr(sa.as_ptr(), 27), None);
        assert!(is_local_loopback(
            decode_sockaddr(sa.as_ptr(), 28).unwrap().ip()
        ));
        let ip_ptr = sa[8..].as_ptr().cast();
        assert_eq!(
            decode_raw_ip(ip_ptr, 15, i32::from(wsa_const::FAMILY_IPV6)),
            None
        );
        assert!(is_local_loopback(
            decode_raw_ip(ip_ptr, 16, i32::from(wsa_const::FAMILY_IPV6)).unwrap()
        ));
        assert_eq!(module().exports.len(), 48);
    }

    #[test]
    fn legacy_ipv4_dns_rejects_ipv6_literals_to_prevent_llmnr_leak() {
        for allowed in ["", "localhost", "LOCALHOST", "127.0.0.1", "192.0.2.1"] {
            assert_eq!(
                HostPolicy::Ipv4DnsLookup.validate(allowed),
                Ok(()),
                "{allowed}"
            );
        }
        for rejected in ["::1", "2001:db8::1", "::ffff:127.0.0.1", "example.invalid"] {
            assert_eq!(
                HostPolicy::Ipv4DnsLookup.validate(rejected),
                Err(wsa_const::ERR_HOST_NOT_FOUND),
                "{rejected}"
            );
        }
        let ipv6 = std::ffi::CString::new("2001:db8::1").unwrap();
        assert!(gethostbyname(ipv6.as_ptr()).is_null());
        assert!(WSAAsyncGetHostByName(null_mut(), 0, ipv6.as_ptr(), null_mut(), 0).is_null());
    }

    #[test]
    fn setsockopt_blocks_multicast_membership_joins() {
        assert!(is_blocked_multicast_sockopt(
            wsa_const::IPPROTO_IP,
            wsa_const::IP_ADD_MEMBERSHIP
        ));
        assert!(is_blocked_multicast_sockopt(
            wsa_const::IPPROTO_IP,
            wsa_const::IP_ADD_SOURCE_MEMBERSHIP
        ));
        assert!(is_blocked_multicast_sockopt(
            wsa_const::IPPROTO_IPV6,
            wsa_const::IPV6_ADD_MEMBERSHIP
        ));
        assert!(is_blocked_multicast_sockopt(
            wsa_const::IPPROTO_IPV6,
            wsa_const::MCAST_JOIN_GROUP
        ));
        assert!(!is_blocked_multicast_sockopt(0xFFFF, 0x0004)); // SOL_SOCKET / SO_REUSEADDR
        assert_eq!(
            setsockopt(
                0,
                wsa_const::IPPROTO_IP,
                wsa_const::IP_ADD_MEMBERSHIP,
                null(),
                0
            ),
            wsa_const::ERR_SOCKET
        );
    }

    #[test]
    fn defense_in_depth_stubs_block_icmp_arp_media_and_crypt_urls() {
        assert_eq!(
            IcmpSendEcho(
                null_mut(),
                0x0808_0808,
                null(),
                0,
                null(),
                null_mut(),
                0,
                100
            ),
            0
        );
        assert_eq!(
            IcmpSendEcho2(
                null_mut(),
                null_mut(),
                null(),
                null(),
                0x0808_0808,
                null(),
                0,
                null(),
                null_mut(),
                0,
                100
            ),
            0
        );
        assert_eq!(
            IcmpSendEcho2Ex(
                null_mut(),
                null_mut(),
                null(),
                null(),
                0,
                0x0808_0808,
                null(),
                0,
                null(),
                null_mut(),
                0,
                100
            ),
            0
        );
        assert_eq!(
            Icmp6SendEcho2(
                null_mut(),
                null_mut(),
                null(),
                null(),
                null(),
                null(),
                null(),
                0,
                null(),
                null_mut(),
                0,
                100
            ),
            0
        );
        let mut mac_len = 6u32;
        assert_eq!(
            SendARP(0x0102_0304, 0, null_mut(), &mut mac_len),
            offline_const::ERROR_NETWORK_UNREACHABLE
        );
        assert_eq!(mac_len, 0);

        let mut reader: *mut c_void = 0x1usize as *mut c_void;
        assert_eq!(
            MFCreateSourceReaderFromURL(null(), null_mut(), &mut reader),
            offline_const::MF_E_UNSUPPORTED_SCHEME
        );
        assert!(reader.is_null());

        let mut obj: *mut c_void = 0x1usize as *mut c_void;
        assert_eq!(
            CryptRetrieveObjectByUrlW(
                null(),
                null(),
                0,
                0,
                &mut obj,
                null_mut(),
                null(),
                null_mut(),
                null_mut()
            ),
            0
        );
        assert!(obj.is_null());
        assert_eq!(
            CryptRetrieveObjectByUrlA(
                null(),
                null(),
                0,
                0,
                &mut obj,
                null_mut(),
                null(),
                null_mut(),
                null_mut()
            ),
            0
        );

        // Verify registry routes all defense-in-depth dynamic GetProcAddress queries.
        for (dll, sym) in [
            ("iphlpapi.dll", "IcmpSendEcho"),
            ("iphlpapi.dll", "IcmpSendEcho2"),
            ("iphlpapi.dll", "IcmpSendEcho2Ex"),
            ("iphlpapi.dll", "Icmp6SendEcho2"),
            ("iphlpapi.dll", "SendARP"),
            ("mfreadwrite.dll", "MFCreateSourceReaderFromURL"),
            ("crypt32.dll", "CryptRetrieveObjectByUrlW"),
            ("crypt32.dll", "CryptRetrieveObjectByUrlA"),
            ("ws2_32.dll", "setsockopt"),
            ("ws2_32.dll", "#21"),
        ] {
            assert!(
                crate::registry::lookup(dll, sym).is_some(),
                "expected HLE lookup for {dll}!{sym}"
            );
        }
    }
}
