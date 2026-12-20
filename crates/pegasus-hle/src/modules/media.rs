//! Local-only Media Foundation `IMFSourceResolver` proxy (`mfplat.dll`).
//!
//! Desktop Media Foundation passes through from the host, except `MFCreateSourceResolver`:
//! the host resolver can open `http://`, `rtsp://`, and UNC network endpoints directly,
//! bypassing `modules::net`. This proxy wraps the host `IMFSourceResolver`, rejects all
//! non-local URLs with `MF_E_UNSUPPORTED_SCHEME`, rewrites virtual console drive paths via
//! `modules::files::translate`, and forwards stream and async completion methods intact.

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicU32, Ordering},
};

use super::files;
use super::xgameruntime::{Guid, HRESULT, S_OK};
use crate::{HleModule, hle_export};

const HR_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const HR_POINTER: HRESULT = 0x8000_4003_u32 as i32;
/// `MF_E_UNSUPPORTED_SCHEME` returned by Media Foundation for rejected URL schemes.
const MF_E_UNSUPPORTED_SCHEME: HRESULT = 0xC00D_36C3_u32 as i32;

const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
const IID_IMF_SOURCE_RESOLVER: Guid = Guid::new(
    0xFBE5_A32D,
    0xA497,
    0x4B61,
    [0xBB, 0x85, 0x97, 0xB1, 0xA8, 0x48, 0xA6, 0xE3],
);

// === Local-only URL policy ===

#[derive(Debug, PartialEq, Eq)]
enum UrlVerdict {
    Allow(Vec<u16>),
    Reject { scheme: String, authority: String },
}

#[inline]
fn starts_with_drive_letter(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

#[inline]
fn extract_authority_host(rest: &str) -> String {
    rest.split(['/', '\\']).next().unwrap_or("").to_owned()
}

fn append_nul_utf16(units: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(units.len() + 1);
    out.extend_from_slice(units);
    out.push(0);
    out
}

fn split_uri_scheme(text: &str) -> Option<(&str, &str)> {
    let (scheme, remainder) = text.split_once(':')?;
    let valid_scheme = scheme.len() > 1
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
    valid_scheme.then_some((scheme, remainder))
}

fn decode_percent_escapes(encoded: &str) -> String {
    let raw = encoded.as_bytes();
    let mut decoded = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < raw.len() {
        if raw[idx] == b'%'
            && let Some(hex_slice) = raw.get(idx + 1..idx + 3)
            && let Ok(hex_str) = std::str::from_utf8(hex_slice)
            && let Ok(byte_val) = u8::from_str_radix(hex_str, 16)
        {
            decoded.push(byte_val);
            idx += 3;
            continue;
        }
        decoded.push(raw[idx]);
        idx += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Evaluates whether a Media Foundation URL targets a local file and, if so,
/// translates any mounted virtual drive letter to its host folder path.
fn evaluate_media_url(wide_url: &[u16]) -> UrlVerdict {
    let text = String::from_utf16_lossy(wide_url);

    let local_drive_path = if let Some(after_verbatim) = text.strip_prefix(r"\\?\") {
        if !starts_with_drive_letter(after_verbatim) {
            let unc_tail = after_verbatim.trim_start_matches("UNC\\");
            return UrlVerdict::Reject {
                scheme: String::from("unc"),
                authority: extract_authority_host(unc_tail),
            };
        }
        text
    } else if let Some(unc_tail) = text.strip_prefix(r"\\").or_else(|| text.strip_prefix("//")) {
        return UrlVerdict::Reject {
            scheme: String::from("unc"),
            authority: extract_authority_host(unc_tail),
        };
    } else if starts_with_drive_letter(&text) {
        text
    } else if let Some((raw_scheme, rest)) = split_uri_scheme(&text) {
        let scheme = raw_scheme.to_ascii_lowercase();
        let after_slashes = rest.strip_prefix("//");
        if scheme != "file" {
            return UrlVerdict::Reject {
                scheme,
                authority: after_slashes
                    .map(extract_authority_host)
                    .unwrap_or_default(),
            };
        }
        let body = match after_slashes {
            Some(authority_and_path) => {
                let host = extract_authority_host(authority_and_path);
                if !host.is_empty() && !host.eq_ignore_ascii_case("localhost") {
                    return UrlVerdict::Reject {
                        scheme,
                        authority: host,
                    };
                }
                &authority_and_path[host.len()..]
            }
            None => rest,
        };
        let normalized =
            decode_percent_escapes(body.trim_start_matches(['/', '\\'])).replace('/', "\\");
        if !starts_with_drive_letter(&normalized) {
            return UrlVerdict::Allow(append_nul_utf16(wide_url));
        }
        normalized
    } else {
        // Relative file path: hand directly to host Media Foundation.
        return UrlVerdict::Allow(append_nul_utf16(wide_url));
    };

    let utf16: Vec<u16> = local_drive_path.encode_utf16().collect();
    let final_zpath = files::translate(&utf16).unwrap_or_else(|| append_nul_utf16(&utf16));
    UrlVerdict::Allow(final_zpath)
}

fn validate_wide_url(raw_url: *const u16) -> Result<Vec<u16>, HRESULT> {
    if raw_url.is_null() {
        return Err(HR_POINTER);
    }
    // SAFETY: COM caller provides a NUL-terminated UTF-16 URL string.
    let wide_slice = unsafe {
        let mut len = 0usize;
        while *raw_url.add(len) != 0 {
            len += 1;
        }
        std::slice::from_raw_parts(raw_url, len)
    };
    match evaluate_media_url(wide_slice) {
        UrlVerdict::Allow(resolved) => Ok(resolved),
        UrlVerdict::Reject { scheme, authority } => {
            log_blocked_url_once(&scheme, &authority);
            Err(MF_E_UNSUPPORTED_SCHEME)
        }
    }
}

fn log_blocked_url_once(scheme: &str, authority: &str) {
    static SEEN_BLOCKS: Mutex<Option<HashSet<(String, String)>>> = Mutex::new(None);
    let mut guard = SEEN_BLOCKS.lock().unwrap_or_else(|p| p.into_inner());
    let set = guard.get_or_insert_with(HashSet::new);
    if set.insert((scheme.to_owned(), authority.to_owned())) {
        tracing::warn!(
            scheme,
            host = authority,
            "media: blocked non-local IMFSourceResolver URL"
        );
    }
}

// === Proxy COM Object & Host Vtable Forwarding ===

type ComPtr = *mut c_void;

/// Raw host `IMFSourceResolver` COM interface pointer layout.
#[repr(C)]
struct HostResolverRaw {
    vtbl: *const usize,
}

impl HostResolverRaw {
    /// Reads function pointer at vtable slot `index` from a live host COM object.
    ///
    /// # Safety
    /// `ptr` must point to a valid `IMFSourceResolver`, and `F` must match slot `index`'s ABI.
    #[inline]
    unsafe fn slot<F: Copy>(ptr: *mut Self, index: usize) -> F {
        // SAFETY: Caller guarantees `ptr` is valid and `F` matches vtable entry `index`.
        unsafe { std::mem::transmute_copy(&*(*ptr).vtbl.add(index)) }
    }
}

#[repr(C)]
struct ResolverVtable {
    query_interface: extern "system" fn(*mut Resolver, *const Guid, *mut ComPtr) -> HRESULT,
    add_ref: extern "system" fn(*mut Resolver) -> u32,
    release: extern "system" fn(*mut Resolver) -> u32,
    create_object_from_url: extern "system" fn(
        *mut Resolver,
        *const u16,
        u32,
        ComPtr,
        *mut u32,
        *mut ComPtr,
    ) -> HRESULT,
    create_object_from_byte_stream: extern "system" fn(
        *mut Resolver,
        ComPtr,
        *const u16,
        u32,
        ComPtr,
        *mut u32,
        *mut ComPtr,
    ) -> HRESULT,
    begin_create_object_from_url: extern "system" fn(
        *mut Resolver,
        *const u16,
        u32,
        ComPtr,
        *mut ComPtr,
        ComPtr,
        ComPtr,
    ) -> HRESULT,
    end_create_object_from_url:
        extern "system" fn(*mut Resolver, ComPtr, *mut u32, *mut ComPtr) -> HRESULT,
    begin_create_object_from_byte_stream: extern "system" fn(
        *mut Resolver,
        ComPtr,
        *const u16,
        u32,
        ComPtr,
        *mut ComPtr,
        ComPtr,
        ComPtr,
    ) -> HRESULT,
    end_create_object_from_byte_stream:
        extern "system" fn(*mut Resolver, ComPtr, *mut u32, *mut ComPtr) -> HRESULT,
    cancel_object_creation: extern "system" fn(*mut Resolver, ComPtr) -> HRESULT,
}

/// Guarded `IMFSourceResolver` COM proxy returned to title code.
#[repr(C)]
pub struct Resolver {
    vtbl: &'static ResolverVtable,
    inner: *mut HostResolverRaw,
    ref_count: AtomicU32,
}

static RESOLVER_VTABLE: ResolverVtable = ResolverVtable {
    query_interface: proxy_query_interface,
    add_ref: proxy_add_ref,
    release: proxy_release,
    create_object_from_url: proxy_create_from_url,
    create_object_from_byte_stream: proxy_create_from_stream,
    begin_create_object_from_url: proxy_begin_from_url,
    end_create_object_from_url: proxy_end_from_url,
    begin_create_object_from_byte_stream: proxy_begin_from_stream,
    end_create_object_from_byte_stream: proxy_end_from_stream,
    cancel_object_creation: proxy_cancel,
};

#[inline]
fn inner_resolver(proxy: *mut Resolver) -> *mut HostResolverRaw {
    // SAFETY: `proxy` is a live `Resolver` allocated by `MFCreateSourceResolver`.
    unsafe { (*proxy).inner }
}

extern "system" fn proxy_query_interface(
    this: *mut Resolver,
    iid: *const Guid,
    out_iface: *mut ComPtr,
) -> HRESULT {
    if iid.is_null() || out_iface.is_null() {
        return HR_POINTER;
    }
    // SAFETY: `iid` and `out_iface` are verified non-null above.
    let requested = unsafe { *iid };
    if requested == IID_IUNKNOWN || requested == IID_IMF_SOURCE_RESOLVER {
        proxy_add_ref(this);
        // SAFETY: `out_iface` verified non-null.
        unsafe { out_iface.write(this.cast()) };
        return S_OK;
    }
    // Never leak the unguarded inner host COM object through unknown interfaces.
    // SAFETY: `out_iface` verified non-null.
    unsafe { out_iface.write(std::ptr::null_mut()) };
    HR_NOINTERFACE
}

extern "system" fn proxy_add_ref(this: *mut Resolver) -> u32 {
    // SAFETY: `this` is a valid COM proxy held by the caller.
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "system" fn proxy_release(this: *mut Resolver) -> u32 {
    // SAFETY: `this` is a valid COM proxy held by the caller.
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::AcqRel) };
    let remaining = prev - 1;
    if remaining == 0 {
        // SAFETY: Last reference released; reclaim proxy box and release inner host resolver.
        let owned = unsafe { Box::from_raw(this) };
        let release_fn: extern "system" fn(*mut HostResolverRaw) -> u32 =
            unsafe { HostResolverRaw::slot(owned.inner, 2) };
        release_fn(owned.inner);
    }
    remaining
}

extern "system" fn proxy_create_from_url(
    this: *mut Resolver,
    url: *const u16,
    flags: u32,
    props: ComPtr,
    out_obj_type: *mut u32,
    out_object: *mut ComPtr,
) -> HRESULT {
    let resolved_url = match validate_wide_url(url) {
        Ok(path) => path,
        Err(hr) => {
            if !out_object.is_null() {
                // SAFETY: Caller provided writable output COM pointer slot.
                unsafe { out_object.write(std::ptr::null_mut()) };
            }
            return hr;
        }
    };
    let inner = inner_resolver(this);
    type CreateFromUrlFn = extern "system" fn(
        *mut HostResolverRaw,
        *const u16,
        u32,
        ComPtr,
        *mut u32,
        *mut ComPtr,
    ) -> HRESULT;
    // SAFETY: Slot 3 is `IMFSourceResolver::CreateObjectFromURL`.
    let call: CreateFromUrlFn = unsafe { HostResolverRaw::slot(inner, 3) };
    call(
        inner,
        resolved_url.as_ptr(),
        flags,
        props,
        out_obj_type,
        out_object,
    )
}

extern "system" fn proxy_create_from_stream(
    this: *mut Resolver,
    byte_stream: ComPtr,
    url_hint: *const u16,
    flags: u32,
    props: ComPtr,
    out_obj_type: *mut u32,
    out_object: *mut ComPtr,
) -> HRESULT {
    let inner = inner_resolver(this);
    type CreateFromStreamFn = extern "system" fn(
        *mut HostResolverRaw,
        ComPtr,
        *const u16,
        u32,
        ComPtr,
        *mut u32,
        *mut ComPtr,
    ) -> HRESULT;
    // SAFETY: Slot 4 is `IMFSourceResolver::CreateObjectFromByteStream`.
    let call: CreateFromStreamFn = unsafe { HostResolverRaw::slot(inner, 4) };
    call(
        inner,
        byte_stream,
        url_hint,
        flags,
        props,
        out_obj_type,
        out_object,
    )
}

extern "system" fn proxy_begin_from_url(
    this: *mut Resolver,
    url: *const u16,
    flags: u32,
    props: ComPtr,
    out_cancel_cookie: *mut ComPtr,
    callback: ComPtr,
    state: ComPtr,
) -> HRESULT {
    let resolved_url = match validate_wide_url(url) {
        Ok(path) => path,
        Err(hr) => return hr,
    };
    let inner = inner_resolver(this);
    type BeginFromUrlFn = extern "system" fn(
        *mut HostResolverRaw,
        *const u16,
        u32,
        ComPtr,
        *mut ComPtr,
        ComPtr,
        ComPtr,
    ) -> HRESULT;
    // SAFETY: Slot 5 is `IMFSourceResolver::BeginCreateObjectFromURL`.
    let call: BeginFromUrlFn = unsafe { HostResolverRaw::slot(inner, 5) };
    call(
        inner,
        resolved_url.as_ptr(),
        flags,
        props,
        out_cancel_cookie,
        callback,
        state,
    )
}

extern "system" fn proxy_end_from_url(
    this: *mut Resolver,
    async_result: ComPtr,
    out_obj_type: *mut u32,
    out_object: *mut ComPtr,
) -> HRESULT {
    let inner = inner_resolver(this);
    type EndFromUrlFn =
        extern "system" fn(*mut HostResolverRaw, ComPtr, *mut u32, *mut ComPtr) -> HRESULT;
    // SAFETY: Slot 6 is `IMFSourceResolver::EndCreateObjectFromURL`.
    let call: EndFromUrlFn = unsafe { HostResolverRaw::slot(inner, 6) };
    call(inner, async_result, out_obj_type, out_object)
}

#[allow(clippy::too_many_arguments)]
extern "system" fn proxy_begin_from_stream(
    this: *mut Resolver,
    byte_stream: ComPtr,
    url_hint: *const u16,
    flags: u32,
    props: ComPtr,
    out_cancel_cookie: *mut ComPtr,
    callback: ComPtr,
    state: ComPtr,
) -> HRESULT {
    let inner = inner_resolver(this);
    type BeginFromStreamFn = extern "system" fn(
        *mut HostResolverRaw,
        ComPtr,
        *const u16,
        u32,
        ComPtr,
        *mut ComPtr,
        ComPtr,
        ComPtr,
    ) -> HRESULT;
    // SAFETY: Slot 7 is `IMFSourceResolver::BeginCreateObjectFromByteStream`.
    let call: BeginFromStreamFn = unsafe { HostResolverRaw::slot(inner, 7) };
    call(
        inner,
        byte_stream,
        url_hint,
        flags,
        props,
        out_cancel_cookie,
        callback,
        state,
    )
}

extern "system" fn proxy_end_from_stream(
    this: *mut Resolver,
    async_result: ComPtr,
    out_obj_type: *mut u32,
    out_object: *mut ComPtr,
) -> HRESULT {
    let inner = inner_resolver(this);
    type EndFromStreamFn =
        extern "system" fn(*mut HostResolverRaw, ComPtr, *mut u32, *mut ComPtr) -> HRESULT;
    // SAFETY: Slot 8 is `IMFSourceResolver::EndCreateObjectFromByteStream`.
    let call: EndFromStreamFn = unsafe { HostResolverRaw::slot(inner, 8) };
    call(inner, async_result, out_obj_type, out_object)
}

extern "system" fn proxy_cancel(this: *mut Resolver, cancel_cookie: ComPtr) -> HRESULT {
    let inner = inner_resolver(this);
    type CancelFn = extern "system" fn(*mut HostResolverRaw, ComPtr) -> HRESULT;
    // SAFETY: Slot 9 is `IMFSourceResolver::CancelObjectCreation`.
    let call: CancelFn = unsafe { HostResolverRaw::slot(inner, 9) };
    call(inner, cancel_cookie)
}

/// Exported `MFCreateSourceResolver` returning our local-only proxy around the host resolver.
pub extern "system" fn MFCreateSourceResolver(out_resolver: *mut *mut Resolver) -> HRESULT {
    if out_resolver.is_null() {
        return HR_POINTER;
    }
    static HOST_CREATE_FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(fn_addr) = *HOST_CREATE_FN
        .get_or_init(|| crate::host::function("mfplat.dll", "MFCreateSourceResolver"))
    else {
        return MF_E_UNSUPPORTED_SCHEME;
    };
    type HostCreateFn = extern "system" fn(*mut *mut HostResolverRaw) -> HRESULT;
    // SAFETY: Resolved from System32 `mfplat.dll!MFCreateSourceResolver`.
    let create_host: HostCreateFn = unsafe { std::mem::transmute(fn_addr) };

    let mut raw_inner: *mut HostResolverRaw = std::ptr::null_mut();
    let hr = create_host(&mut raw_inner);
    if hr < 0 || raw_inner.is_null() {
        return hr;
    }

    let boxed = Box::new(Resolver {
        vtbl: &RESOLVER_VTABLE,
        inner: raw_inner,
        ref_count: AtomicU32::new(1),
    });
    // SAFETY: `out_resolver` verified non-null above.
    unsafe { out_resolver.write(Box::into_raw(boxed)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    const MF_DLLS: &[&str] = &["mfplat.dll"];
    let exports = vec![hle_export!(MFCreateSourceResolver)];
    HleModule {
        name: "media",
        dlls: MF_DLLS,
        exports,
    }
}

#[cfg(test)]
mod media_url_tests {
    use super::{UrlVerdict, decode_percent_escapes, evaluate_media_url};

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().collect()
    }

    fn decode_zwide(units: &[u16]) -> String {
        assert_eq!(units.last().copied(), Some(0));
        String::from_utf16_lossy(&units[..units.len() - 1])
    }

    #[test]
    fn percent_decoder_expands_valid_hex_and_preserves_literals() {
        assert_eq!(decode_percent_escapes("hello%20world%21"), "hello world!");
        assert_eq!(decode_percent_escapes("100%ZZ%2"), "100%ZZ%2");
    }

    #[test]
    fn url_policy_blocks_network_and_unc_and_allows_local_paths() {
        assert_eq!(
            evaluate_media_url(&wide("https://example.invalid/stream.mp4")),
            UrlVerdict::Reject {
                scheme: String::from("https"),
                authority: String::from("example.invalid"),
            }
        );
        assert_eq!(
            evaluate_media_url(&wide("rtsp://media.local/live")),
            UrlVerdict::Reject {
                scheme: String::from("rtsp"),
                authority: String::from("media.local"),
            }
        );
        assert_eq!(
            evaluate_media_url(&wide(r"\\fileserver\share\clip.mp4")),
            UrlVerdict::Reject {
                scheme: String::from("unc"),
                authority: String::from("fileserver"),
            }
        );
        assert_eq!(
            evaluate_media_url(&wide(r"\\?\UNC\fileserver\share\clip.mp4")),
            UrlVerdict::Reject {
                scheme: String::from("unc"),
                authority: String::from("fileserver"),
            }
        );
        assert_eq!(
            evaluate_media_url(&wide("file://remotehost/c$/clip.mp4")),
            UrlVerdict::Reject {
                scheme: String::from("file"),
                authority: String::from("remotehost"),
            }
        );

        let UrlVerdict::Allow(local_file) =
            evaluate_media_url(&wide("file://localhost/C:/Media/Intro%20Clip.mp4"))
        else {
            panic!("expected localhost file URI to be allowed");
        };
        assert_eq!(decode_zwide(&local_file), r"C:\Media\Intro Clip.mp4");

        let UrlVerdict::Allow(relative) = evaluate_media_url(&wide(r"movies\logo.bk2")) else {
            panic!("expected relative path to be allowed");
        };
        assert_eq!(decode_zwide(&relative), r"movies\logo.bk2");
    }
}
