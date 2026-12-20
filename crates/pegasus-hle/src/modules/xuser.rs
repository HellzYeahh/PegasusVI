//! Offline `XUser` runtime provider.
//!
//! Exposes a single signed-in adult local account (`"Player"`) with all
//! privileges granted, no associated input devices, and strictly offline token
//! requests returning `E_GAMEUSER_FAILED_TO_GET_TOKEN`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::ptr;

use super::xasync::{self, AsyncBlock, ProviderData};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, VtableBuilder, put, put_string, text, token,
};

/// Main user provider GUID.
pub const PROVIDER: Guid = Guid::from_groups(
    0x01ac_d177,
    0x91f9,
    0x4763,
    0xa38e,
    [0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0],
);

/// Standard `XUser` interface GUID.
pub const IID: Guid = Guid::from_groups(
    0xeb9b_f948,
    0x18dc,
    0x4d82,
    0xbbcc,
    [0x40, 0xe0, 0xa8, 0x09, 0xc4, 0xc0],
);

/// Dedicated gamertag component interface GUID.
pub const GAMERTAG_IID: Guid = Guid::from_groups(
    0xcef4_fac0,
    0x7676,
    0x4a94,
    0xa119,
    [0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74],
);

/// User device/audio association provider GUID.
pub const DEVICE_PROVIDER: Guid = Guid::from_groups(
    0x7d82_4997,
    0x10dc,
    0x45ab,
    0x86b7,
    [0x27, 0x37, 0x76, 0x7c, 0x0b, 0xf1],
);

/// User device association interface GUID.
pub const DEVICE_IID: Guid = Guid::from_groups(
    0x0cc6_a956,
    0xe7e1,
    0x4fdf,
    0x9341,
    [0x9d, 0x5d, 0xa6, 0x49, 0xeb, 0xc8],
);

/// `E_GAMEUSER_USER_NOT_FOUND`.
pub const USER_NOT_FOUND: HRESULT = 0x8924_5104_u32 as i32;

/// `E_GAMEUSER_FAILED_TO_GET_TOKEN`: Xbox Live token acquisition unavailable offline.
pub const FAILED_TO_GET_TOKEN: HRESULT = 0x8924_5111_u32 as i32;

pub const XUID: u64 = 0x0009_0000_0000_0001;
pub const LOCAL_ID: u64 = 1;

const DEFAULT_GAMERTAG: &str = "Player";
const USER_STATE_SIGNED_IN: u32 = 0;
const AGE_GROUP_ADULT: u32 = 3;
const GAMERTAG_MODERN_SUFFIX: u32 = 2;

/// Opaque user handle target; static address acts as the sole local user handle.
pub struct User;
type UserHandle = *const User;
type This = *const Object;

struct LocalAccount {
    sentinel: User,
    xuid: u64,
    local_id: u64,
    gamertag: &'static str,
    is_guest: bool,
    sign_in_state: u32,
    age_group: u32,
}

static LOCAL_ACCOUNT: LocalAccount = LocalAccount {
    sentinel: User,
    xuid: XUID,
    local_id: LOCAL_ID,
    gamertag: DEFAULT_GAMERTAG,
    is_guest: false,
    sign_in_state: USER_STATE_SIGNED_IN,
    age_group: AGE_GROUP_ADULT,
};

impl LocalAccount {
    fn handle(&'static self) -> UserHandle {
        ptr::from_ref(&self.sentinel)
    }

    fn resolve_id(&'static self, query: u64, expected: u64, out: *mut UserHandle) -> HRESULT {
        if query != expected {
            return USER_NOT_FOUND;
        }
        put(out, self.handle())
    }

    fn gamertag_component(&self, component: u32) -> &'static str {
        if component == GAMERTAG_MODERN_SUFFIX {
            ""
        } else {
            self.gamertag
        }
    }
}

/// Async provider descriptors routed through `XAsyncBegin` so manual
/// `XTaskQueue` dispatch and block reuse work identically to the console runtime.
#[repr(u8)]
enum UserAsyncAction {
    AddUser,
    ResolvePrivilege,
    FetchToken,
}

static ACTION_ADD: UserAsyncAction = UserAsyncAction::AddUser;
static ACTION_RESOLVE: UserAsyncAction = UserAsyncAction::ResolvePrivilege;
static ACTION_TOKEN: UserAsyncAction = UserAsyncAction::FetchToken;

impl UserAsyncAction {
    fn identity(&'static self) -> *const c_void {
        ptr::from_ref(self).cast()
    }

    fn begin(&'static self, block: *mut AsyncBlock) -> HRESULT {
        let id = self.identity();
        xasync::XAsyncBegin(
            block,
            id.cast_mut(),
            id,
            ptr::null(),
            Some(Self::provider_callback),
        )
    }

    extern "system" fn provider_callback(op: u32, raw_data: *const ProviderData) -> HRESULT {
        const OP_BEGIN: u32 = 0;
        const OP_GET_RESULT: u32 = 2;

        // SAFETY: `XAsync` invokes the callback with a live `ProviderData` carrying
        // the static `&UserAsyncAction` pointer registered in `begin`.
        let data = unsafe { &*raw_data };
        let action = unsafe { &*data.context.cast::<Self>() };

        match (op, action) {
            (OP_BEGIN, Self::AddUser) => {
                xasync::XAsyncComplete(data.block, S_OK, size_of::<UserHandle>());
                S_OK
            }
            (OP_BEGIN, Self::ResolvePrivilege) => {
                xasync::XAsyncComplete(data.block, S_OK, 0);
                S_OK
            }
            (OP_BEGIN, Self::FetchToken) => {
                xasync::XAsyncComplete(data.block, FAILED_TO_GET_TOKEN, 0);
                S_OK
            }
            (OP_GET_RESULT, Self::AddUser) => {
                put(data.buffer.cast::<UserHandle>(), LOCAL_ACCOUNT.handle())
            }
            _ => S_OK,
        }
    }
}

extern "system" fn duplicate_handle(
    _: This,
    _user: UserHandle,
    out_user: *mut UserHandle,
) -> HRESULT {
    put(out_user, LOCAL_ACCOUNT.handle())
}

extern "system" fn close_handle(_: This, _user: UserHandle) {}

extern "system" fn compare_handles(_: This, lhs: UserHandle, rhs: UserHandle) -> i32 {
    i32::from(lhs != rhs)
}

extern "system" fn add_user_async(_: This, options: u32, block: *mut AsyncBlock) -> HRESULT {
    tracing::debug!(
        options,
        "xuser XUserAddAsync returning offline local profile"
    );
    ACTION_ADD.begin(block)
}

extern "system" fn add_user_result(
    _: This,
    block: *mut AsyncBlock,
    out_user: *mut UserHandle,
) -> HRESULT {
    xasync::result(block, ACTION_ADD.identity(), out_user)
}

extern "system" fn get_local_id(_: This, _user: UserHandle, out_id: *mut u64) -> HRESULT {
    put(out_id, LOCAL_ACCOUNT.local_id)
}

extern "system" fn find_by_local_id(_: This, local_id: u64, out_user: *mut UserHandle) -> HRESULT {
    LOCAL_ACCOUNT.resolve_id(local_id, LOCAL_ACCOUNT.local_id, out_user)
}

extern "system" fn get_xuid(_: This, _user: UserHandle, out_xuid: *mut u64) -> HRESULT {
    put(out_xuid, LOCAL_ACCOUNT.xuid)
}

extern "system" fn find_by_xuid(_: This, xuid: u64, out_user: *mut UserHandle) -> HRESULT {
    LOCAL_ACCOUNT.resolve_id(xuid, LOCAL_ACCOUNT.xuid, out_user)
}

extern "system" fn get_is_guest(_: This, _user: UserHandle, out_guest: *mut bool) -> HRESULT {
    put(out_guest, LOCAL_ACCOUNT.is_guest)
}

extern "system" fn get_state(_: This, _user: UserHandle, out_state: *mut u32) -> HRESULT {
    put(out_state, LOCAL_ACCOUNT.sign_in_state)
}

extern "system" fn get_gamertag(
    _: This,
    _user: UserHandle,
    component: u32,
    buffer_size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    put_string(
        LOCAL_ACCOUNT.gamertag_component(component),
        buffer_size,
        buffer,
        used,
    )
}

extern "system" fn get_age_group(_: This, _user: UserHandle, out_age: *mut u32) -> HRESULT {
    put(out_age, LOCAL_ACCOUNT.age_group)
}

extern "system" fn check_privilege(
    _: This,
    _user: UserHandle,
    _options: u32,
    _privilege: u32,
    out_has_privilege: *mut bool,
    out_deny_reason: *mut u32,
) -> HRESULT {
    let _ = put(out_deny_reason, 0);
    put(out_has_privilege, true)
}

extern "system" fn resolve_privilege_async(
    _: This,
    _user: UserHandle,
    _options: u32,
    _privilege: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    ACTION_RESOLVE.begin(block)
}

extern "system" fn resolve_privilege_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::result::<()>(block, ACTION_RESOLVE.identity(), ptr::null_mut())
}

#[allow(clippy::too_many_arguments)]
extern "system" fn get_token_and_signature_async(
    _: This,
    _user: UserHandle,
    _req_options: u32,
    _verb: *const c_char,
    target_url: *const c_char,
    _num_headers: usize,
    _header_list: *const c_void,
    _payload_len: usize,
    _payload_ptr: *const c_void,
    async_block: *mut AsyncBlock,
) -> HRESULT {
    let endpoint = text(target_url).unwrap_or_default();
    tracing::debug!(url = %endpoint, "xuser token and signature rejected offline");
    ACTION_TOKEN.begin(async_block)
}

extern "system" fn get_token_and_signature_size(
    _: This,
    block: *mut AsyncBlock,
    out_size: *mut usize,
) -> HRESULT {
    xasync::XAsyncGetResultSize(block, out_size)
}

extern "system" fn get_token_and_signature_result(
    _: This,
    block: *mut AsyncBlock,
    buffer_size: usize,
    buffer: *mut c_void,
    _out_result: *mut *const c_void,
    out_used: *mut usize,
) -> HRESULT {
    xasync::XAsyncGetResult(
        block,
        ACTION_TOKEN.identity(),
        buffer_size,
        buffer,
        out_used,
    )
}

extern "system" fn register_user_event(
    _: This,
    _queue: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out_token: *mut u64,
) -> HRESULT {
    put(out_token, token())
}

extern "system" fn unregister_user_event(_: This, _token: u64, _wait: bool) -> bool {
    true
}

extern "system" fn find_for_device(
    _: This,
    _device_id: *const c_void,
    _out_user: *mut UserHandle,
) -> HRESULT {
    USER_NOT_FOUND
}

static VTABLE: Methods<35> = VtableBuilder::<35>::with_iunknown()
    .bind(0x18, duplicate_handle as *const ())
    .bind(0x20, close_handle as *const ())
    .bind(0x28, compare_handles as *const ())
    .bind(0x38, add_user_async as *const ())
    .bind(0x40, add_user_result as *const ())
    .bind(0x48, get_local_id as *const ())
    .bind(0x50, find_by_local_id as *const ())
    .bind(0x58, get_xuid as *const ())
    .bind(0x60, find_by_xuid as *const ())
    .bind(0x68, get_is_guest as *const ())
    .bind(0x70, get_state as *const ())
    .bind(0x78, get_gamertag as *const ())
    .bind(0x98, get_age_group as *const ())
    .bind(0xa0, check_privilege as *const ())
    .bind(0xa8, resolve_privilege_async as *const ())
    .bind(0xb0, resolve_privilege_result as *const ())
    .bind(0xb8, get_token_and_signature_async as *const ())
    .bind(0xc0, get_token_and_signature_size as *const ())
    .bind(0xc8, get_token_and_signature_result as *const ())
    .bind(0x108, register_user_event as *const ())
    .bind(0x110, unregister_user_event as *const ())
    .finish();
pub static OBJECT: Object = Object::new("user", &VTABLE);

static GAMERTAG_VTABLE: Methods<4> = VtableBuilder::<4>::with_iunknown()
    .bind(0x18, get_gamertag as *const ())
    .finish();
pub static GAMERTAG_OBJECT: Object = Object::new("user gamertag", &GAMERTAG_VTABLE);

static DEVICE_VTABLE: Methods<6> = VtableBuilder::<6>::with_iunknown()
    .bind(0x18, find_for_device as *const ())
    .bind(0x20, register_user_event as *const ())
    .bind(0x28, unregister_user_event as *const ())
    .finish();
pub static DEVICE_OBJECT: Object = Object::new("user devices", &DEVICE_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (DEVICE_PROVIDER, DEVICE_IID, &DEVICE_OBJECT),
    (PROVIDER, GAMERTAG_IID, &GAMERTAG_OBJECT),
    (PROVIDER, IID, &OBJECT),
    (PROVIDER, PROVIDER, &OBJECT),
];

#[cfg(test)]
mod offline_contract {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn local_account_lookup_gamertag_and_privileges() {
        let mut handle = null();
        assert_eq!(find_by_xuid(null(), XUID, &mut handle), S_OK);
        assert_eq!(handle, LOCAL_ACCOUNT.handle());
        assert_eq!(compare_handles(null(), handle, handle), 0);

        let retained = handle;
        assert_eq!(find_by_local_id(null(), XUID, &mut handle), USER_NOT_FOUND);
        assert_eq!(find_for_device(null(), null(), &mut handle), USER_NOT_FOUND);
        assert_eq!(handle, retained);
        assert_eq!(find_by_xuid(null(), XUID, null_mut()), xasync::E_INVALIDARG);

        let mut deny_reason = 77u32;
        assert_eq!(
            check_privilege(null(), handle, 0, 1, null_mut(), &mut deny_reason),
            xasync::E_INVALIDARG
        );
        assert_eq!(deny_reason, 0);

        let mut buf = [0xaau8; 8];
        let mut used = 42usize;
        for (component, want) in [
            (0u32, b"Player\0".as_slice()),
            (2, b"\0".as_slice()),
            (99, b"Player\0".as_slice()),
        ] {
            buf.fill(0xaa);
            let need = want.len();
            assert_eq!(
                get_gamertag(
                    null(),
                    handle,
                    component,
                    need - 1,
                    buf.as_mut_ptr(),
                    &mut used
                ),
                xasync::E_NOT_SUFFICIENT_BUFFER
            );
            assert_eq!(buf, [0xaa; 8]);
            assert_eq!(
                get_gamertag(null(), handle, component, need, buf.as_mut_ptr(), &mut used),
                S_OK
            );
            assert_eq!(used, need);
            assert_eq!(&buf[..need], want);
            assert_eq!(buf[need], 0xaa);
        }
    }

    #[test]
    fn manual_task_queue_completion_and_offline_token_denial() {
        extern "system" fn on_done(block: *mut AsyncBlock) {
            let status = xasync::XAsyncGetStatus(block, false);
            // SAFETY: Manual queue dispatches synchronously while `observed` is on stack.
            unsafe { (*block).context.cast::<HRESULT>().write(status) };
        }

        let mut observed = xasync::E_PENDING;
        let mut queue = null();
        assert_eq!(xasync::XTaskQueueCreate(0, 0, &mut queue), S_OK);
        let mut block = AsyncBlock {
            queue,
            context: ptr::from_mut(&mut observed).cast(),
            callback: Some(on_done),
            internal: [0; 4],
        };

        assert_eq!(add_user_async(null(), u32::MAX, &mut block), S_OK);
        assert_eq!(observed, xasync::E_PENDING);
        assert!(xasync::XTaskQueueDispatch(queue, 1, 0));
        assert_eq!(observed, S_OK);
        assert_eq!(add_user_async(null(), 0, &mut block), xasync::E_INVALIDARG);
        assert_eq!(
            add_user_result(null(), &mut block, null_mut()),
            xasync::E_NOT_SUFFICIENT_BUFFER
        );

        let mut handle = null();
        assert_eq!(add_user_result(null(), &mut block, &mut handle), S_OK);
        assert_eq!(handle, LOCAL_ACCOUNT.handle());
        assert_eq!(
            add_user_result(null(), &mut block, &mut handle),
            xasync::E_ILLEGAL_METHOD_CALL
        );

        assert_eq!(
            get_token_and_signature_async(
                null(),
                handle,
                0,
                null(),
                null(),
                0,
                null(),
                0,
                null(),
                &mut block
            ),
            S_OK
        );
        assert!(xasync::XTaskQueueDispatch(queue, 1, 0));
        assert_eq!(observed, FAILED_TO_GET_TOKEN);

        let mut used = 88usize;
        assert_eq!(
            get_token_and_signature_size(null(), &mut block, &mut used),
            FAILED_TO_GET_TOKEN
        );
        assert_eq!(
            get_token_and_signature_result(
                null(),
                &mut block,
                0,
                null_mut(),
                null_mut(),
                &mut used
            ),
            FAILED_TO_GET_TOKEN
        );
        assert_eq!(used, 88);
        assert!(!xasync::XTaskQueueDispatch(queue, 1, 0));

        block.callback = None;
        assert_eq!(
            resolve_privilege_async(null(), handle, 0, 1, &mut block),
            S_OK
        );
        assert_eq!(resolve_privilege_result(null(), &mut block), S_OK);
        xasync::XTaskQueueCloseHandle(queue);
    }
}
