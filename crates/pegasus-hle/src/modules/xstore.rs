//! Offline `XStore` runtime provider.
//!
//! Grants an active local full-game license for the title itself, reports an
//! empty add-on entitlement set, and fails all online store/catalog/commerce
//! requests with `E_GAMESTORE_NETWORK_ERROR`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::mem::offset_of;
use std::ptr;

use super::xasync::{self, AsyncBlock, E_ILLEGAL_METHOD_CALL};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, VtableBuilder, put, put_string, text, token,
};
use super::xpackage;
use crate::runtime;

pub const PROVIDER: Guid = Guid::from_groups(
    0x0dd1_12ac,
    0x7c24,
    0x448c,
    0xb92b,
    [0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c],
);

/// Retail 2026 store interface GUID.
pub const IID_2026: Guid = Guid::from_groups(
    0xb09d_803c,
    0x2414,
    0x4a05,
    0x82c6,
    [0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44],
);

/// Extended store interface GUID including durables licensing (`0x238`, `0x240`).
pub const DURABLES_IID: Guid = Guid::from_groups(
    0x2d42_fea5,
    0xe71d,
    0x4b76,
    0x97cd,
    [0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d],
);

/// `E_GAMESTORE_NETWORK_ERROR`: store service unreachable offline.
pub const NETWORK_ERROR: HRESULT = 0x8924_5301_u32 as i32;

type This = *const Object;
type StoreHandle = *const c_void;

/// Opaque immutable sentinel handles returned to the title (never dereferenced).
#[repr(u8)]
enum StoreSentinel {
    Context,
    EmptyProductQuery,
    ActiveLicense,
    InactiveLicense,
}

static HANDLE_CONTEXT: StoreSentinel = StoreSentinel::Context;
static HANDLE_EMPTY_QUERY: StoreSentinel = StoreSentinel::EmptyProductQuery;
static HANDLE_LICENSE_VALID: StoreSentinel = StoreSentinel::ActiveLicense;
static HANDLE_LICENSE_INVALID: StoreSentinel = StoreSentinel::InactiveLicense;

impl StoreSentinel {
    fn as_raw(&'static self) -> StoreHandle {
        ptr::from_ref(self).cast()
    }
}

#[repr(u8)]
enum StoreAsyncTag {
    OfflineFailure,
    ProductQuery,
    PackageLicense,
    GameLicense,
}

static TAG_OFFLINE: StoreAsyncTag = StoreAsyncTag::OfflineFailure;
static TAG_QUERY: StoreAsyncTag = StoreAsyncTag::ProductQuery;
static TAG_LICENSE: StoreAsyncTag = StoreAsyncTag::PackageLicense;
static TAG_GAME_LICENSE: StoreAsyncTag = StoreAsyncTag::GameLicense;

impl StoreAsyncTag {
    fn ptr(&'static self) -> *const c_void {
        ptr::from_ref(self).cast()
    }
}

fn finish_with_handle(
    block: *mut AsyncBlock,
    tag: &'static StoreAsyncTag,
    sentinel: &'static StoreSentinel,
) -> HRESULT {
    xasync::finished_with(block, tag.ptr(), Ok(xasync::bytes(sentinel.as_raw())))
}

fn reject_offline(block: *mut AsyncBlock, operation: &'static str) -> HRESULT {
    tracing::debug!(op = operation, "xstore query rejected offline");
    xasync::finished(block, TAG_OFFLINE.ptr(), NETWORK_ERROR)
}

/// Binary-compatible `XStoreGameLicense` (`104` bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct GameLicense {
    pub sku_id: [u8; 18],
    pub active: bool,
    pub trial_owned_by_user: bool,
    pub disc_license: bool,
    pub trial: bool,
    pub trial_remaining_secs: u32,
    pub trial_uid: [u8; 64],
    pub expiration_time: i64,
}
const _: () = assert!(size_of::<GameLicense>() == 104);
const _: () = assert!(offset_of!(GameLicense, active) == 18);

impl GameLicense {
    /// Serializes an active full-game license directly into a zero-filled wire
    /// buffer so no uninitialized padding bytes are ever exposed to the title.
    fn serialize_active(store_id: &str) -> Vec<u8> {
        let mut wire = vec![0u8; size_of::<Self>()];
        let sku_capacity = offset_of!(Self, active) - 1;
        let suffix = b"/0010";
        for (dst, byte) in wire[..sku_capacity]
            .iter_mut()
            .zip(store_id.bytes().chain(suffix.iter().copied()))
        {
            *dst = byte;
        }
        wire[offset_of!(Self, active)] = 1;
        wire
    }
}

/// Generates offline-failing `XStore*Async` thunks with explicit ABI parameter lists.
macro_rules! define_offline_store_calls {
    ($($fn_name:ident($($param_ty:ty),*) => $op_label:literal;)+) => {
        $(
            extern "system" fn $fn_name(
                _: This,
                _ctx: StoreHandle,
                $(_: $param_ty,)*
                block: *mut AsyncBlock,
            ) -> HRESULT {
                reject_offline(block, $op_label)
            }
        )+
    };
}

define_offline_store_calls! {
    query_associated_products_async(u32, u32) => "associated products";
    query_consumable_balance_async(*const c_char) => "consumable balance";
    report_consumable_fulfillment_async(*const c_char, u32, *const c_void) => "consumable fulfillment";
    get_user_store_id_async(*const c_char, *const c_char) => "user store id";
    show_purchase_ui_async(*const c_char, *const c_char, *const c_char) => "purchase page";
    show_product_page_ui_async(*const c_char) => "product page";
    show_redeem_ui_async(*const c_char, *const *const c_char, usize, bool) => "redeem page";
    query_updates_async() => "update check";
    download_and_install_async(*const *const c_char, usize) => "package download";
}

/// Generates result readers for operations that always complete offline with an error status.
macro_rules! define_status_only_results {
    ($($fn_name:ident($($param_ty:ty),*);)+) => {
        $(
            extern "system" fn $fn_name(
                _: This,
                block: *mut AsyncBlock,
                $(_: $param_ty,)*
            ) -> HRESULT {
                xasync::XAsyncGetStatus(block, false)
            }
        )+
    };
}

define_status_only_results! {
    read_status_none();
    read_status_size(*mut usize);
    read_status_string(usize, *mut c_char);
    read_status_count(*mut u32);
    read_status_array(u32, *mut c_void);
}

extern "system" fn create_store_context(
    _: This,
    _user: *const c_void,
    out_ctx: *mut StoreHandle,
) -> HRESULT {
    put(out_ctx, HANDLE_CONTEXT.as_raw())
}

extern "system" fn close_store_handle(_: This, _handle: StoreHandle) {}

extern "system" fn query_entitled_products_async(
    _: This,
    _ctx: StoreHandle,
    _product_kinds: u32,
    _max_items_to_retrieve_per_page: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    finish_with_handle(block, &TAG_QUERY, &HANDLE_EMPTY_QUERY)
}

extern "system" fn read_query_result(
    _: This,
    block: *mut AsyncBlock,
    out_query: *mut StoreHandle,
) -> HRESULT {
    xasync::result(block, TAG_QUERY.ptr(), out_query)
}

extern "system" fn enumerate_query_products(
    _: This,
    _query: StoreHandle,
    _context: *mut c_void,
    _callback: *const c_void,
) -> HRESULT {
    S_OK
}

extern "system" fn query_has_more_pages(_: This, _query: StoreHandle) -> bool {
    false
}

extern "system" fn query_next_page_async(
    _: This,
    _query: StoreHandle,
    block: *mut AsyncBlock,
) -> HRESULT {
    xasync::finished(block, TAG_QUERY.ptr(), E_ILLEGAL_METHOD_CALL)
}

extern "system" fn acquire_license_for_package_async(
    _: This,
    _ctx: StoreHandle,
    package_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    let sentinel = if xpackage::is_ours(package_id) {
        &HANDLE_LICENSE_VALID
    } else {
        &HANDLE_LICENSE_INVALID
    };
    finish_with_handle(block, &TAG_LICENSE, sentinel)
}

extern "system" fn acquire_license_for_durables_async(
    _: This,
    _ctx: StoreHandle,
    durable_store_id: *const c_char,
    async_block: *mut AsyncBlock,
) -> HRESULT {
    let product = text(durable_store_id).unwrap_or_default();
    tracing::debug!(store_id = %product, "xstore durable entitlement absent offline");
    finish_with_handle(async_block, &TAG_LICENSE, &HANDLE_LICENSE_INVALID)
}

extern "system" fn read_license_result(
    _: This,
    block: *mut AsyncBlock,
    out_license: *mut StoreHandle,
) -> HRESULT {
    xasync::result(block, TAG_LICENSE.ptr(), out_license)
}

extern "system" fn check_license_valid(_: This, license: StoreHandle) -> bool {
    license == HANDLE_LICENSE_VALID.as_raw()
}

extern "system" fn query_game_license_async(
    _: This,
    _ctx: StoreHandle,
    block: *mut AsyncBlock,
) -> HRESULT {
    let payload = GameLicense::serialize_active(&runtime::title().store_id);
    xasync::finished_with(block, TAG_GAME_LICENSE.ptr(), Ok(payload))
}

extern "system" fn read_game_license_result(
    _: This,
    block: *mut AsyncBlock,
    out_license: *mut GameLicense,
) -> HRESULT {
    xasync::result(block, TAG_GAME_LICENSE.ptr(), out_license)
}

extern "system" fn query_package_identifier(
    _: This,
    store_id: *const c_char,
    buffer_size: usize,
    buffer: *mut u8,
) -> HRESULT {
    let active_title = runtime::title();
    let matches_title = !active_title.store_id.is_empty()
        && text(store_id).as_deref() == Some(active_title.store_id.as_str());
    if !matches_title {
        return xpackage::NO_PACKAGE;
    }
    put_string(
        &xpackage::identifier(),
        buffer_size,
        buffer,
        ptr::null_mut(),
    )
}

extern "system" fn register_license_listener(
    _: This,
    _ctx: StoreHandle,
    _queue: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out_token: *mut u64,
) -> HRESULT {
    put(out_token, token())
}

extern "system" fn unregister_license_listener(
    _: This,
    _ctx: StoreHandle,
    _token: u64,
    _wait: bool,
) -> bool {
    true
}

static VTABLE: Methods<76> = VtableBuilder::<76>::with_iunknown()
    .bind(0x18, create_store_context as *const ())
    .bind(0x20, close_store_handle as *const ())
    .bind(0x28, query_associated_products_async as *const ())
    .bind(0x30, read_query_result as *const ())
    .bind(0x48, query_entitled_products_async as *const ())
    .bind(0x50, read_query_result as *const ())
    .bind(0x78, enumerate_query_products as *const ())
    .bind(0x80, query_has_more_pages as *const ())
    .bind(0x88, query_next_page_async as *const ())
    .bind(0x90, read_query_result as *const ())
    .bind(0x98, close_store_handle as *const ())
    .bind(0xa0, acquire_license_for_package_async as *const ())
    .bind(0xa8, read_license_result as *const ())
    .bind(0xb0, check_license_valid as *const ())
    .bind(0xb8, close_store_handle as *const ())
    .bind(0xe0, query_game_license_async as *const ())
    .bind(0xe8, read_game_license_result as *const ())
    .bind(0x108, query_consumable_balance_async as *const ())
    .bind(0x110, read_status_none as *const ())
    .bind(0x118, report_consumable_fulfillment_async as *const ())
    .bind(0x128, get_user_store_id_async as *const ())
    .bind(0x130, read_status_size as *const ())
    .bind(0x138, read_status_string as *const ())
    .bind(0x140, get_user_store_id_async as *const ())
    .bind(0x148, read_status_size as *const ())
    .bind(0x150, read_status_string as *const ())
    .bind(0x188, show_purchase_ui_async as *const ())
    .bind(0x1a8, show_redeem_ui_async as *const ())
    .bind(0x1b8, query_updates_async as *const ())
    .bind(0x1c0, read_status_count as *const ())
    .bind(0x1c8, read_status_array as *const ())
    .bind(0x1e0, download_and_install_async as *const ())
    .bind(0x1e8, read_status_none as *const ())
    .bind(0x1f0, download_and_install_async as *const ())
    .bind(0x1f8, read_status_count as *const ())
    .bind(0x200, read_status_array as *const ())
    .bind(0x208, query_package_identifier as *const ())
    .bind(0x210, register_license_listener as *const ())
    .bind(0x218, unregister_license_listener as *const ())
    .bind(0x220, register_license_listener as *const ())
    .bind(0x228, unregister_license_listener as *const ())
    .bind(0x238, acquire_license_for_durables_async as *const ())
    .bind(0x240, read_license_result as *const ())
    .bind(0x258, show_product_page_ui_async as *const ())
    .finish();

pub static OBJECT: Object = Object::new("store", &VTABLE);
pub const INTERFACES: &[Interface] = &[
    (PROVIDER, IID_2026, &OBJECT),
    (PROVIDER, DURABLES_IID, &OBJECT),
];

#[cfg(test)]
mod offline_contract {
    use super::*;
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
    fn active_game_license_wire_image_has_zeroed_padding_and_terminated_sku() {
        for (store_id, expected_sku) in [
            ("", "/0010"),
            ("TITLE01", "TITLE01/0010"),
            ("ABCDEFGHIJKLMNOPQR", "ABCDEFGHIJKLMNOPQ"),
        ] {
            let mut expected = [0u8; 104];
            expected[..expected_sku.len()].copy_from_slice(expected_sku.as_bytes());
            expected[18] = 1;
            assert_eq!(GameLicense::serialize_active(store_id), expected);
        }
    }

    #[test]
    fn entitled_query_and_offline_store_errors_keep_expected_contracts() {
        let mut block = fresh_block();
        let mut query = null();
        assert_eq!(
            query_entitled_products_async(null(), null(), 0, 0, &mut block),
            S_OK
        );
        assert_eq!(
            read_license_result(null(), &mut block, &mut query),
            xasync::E_INVALIDARG
        );
        assert_eq!(read_query_result(null(), &mut block, &mut query), S_OK);
        assert_eq!(query, HANDLE_EMPTY_QUERY.as_raw());
        assert!(!query_has_more_pages(null(), query));

        assert_eq!(query_next_page_async(null(), query, &mut block), S_OK);
        assert_eq!(
            read_query_result(null(), &mut block, &mut query),
            E_ILLEGAL_METHOD_CALL
        );

        let retained = query;
        assert_eq!(
            query_associated_products_async(null(), null(), 0, 0, &mut block),
            S_OK
        );
        assert_eq!(
            read_query_result(null(), &mut block, &mut query),
            NETWORK_ERROR
        );
        assert_eq!(query, retained);

        let mut token_size = 55usize;
        assert_eq!(
            get_user_store_id_async(null(), null(), null(), null(), &mut block),
            S_OK
        );
        assert_eq!(
            read_status_size(null(), &mut block, &mut token_size),
            NETWORK_ERROR
        );
        assert_eq!(token_size, 55);
    }

    #[test]
    fn only_local_package_receives_valid_license_and_durables_are_unowned() {
        let mut block = fresh_block();
        let local_id = std::ffi::CString::new(xpackage::identifier()).unwrap();
        let mut license = null();

        assert_eq!(
            acquire_license_for_package_async(null(), null(), local_id.as_ptr(), &mut block),
            S_OK
        );
        assert_eq!(read_license_result(null(), &mut block, &mut license), S_OK);
        assert!(check_license_valid(null(), license));

        assert_eq!(
            acquire_license_for_durables_async(null(), null(), local_id.as_ptr(), &mut block),
            S_OK
        );
        assert_eq!(read_license_result(null(), &mut block, &mut license), S_OK);
        assert!(!license.is_null());
        assert!(!check_license_valid(null(), license));
    }
}
