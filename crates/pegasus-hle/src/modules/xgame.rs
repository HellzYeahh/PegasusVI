//! Offline `XGame` runtime providers: title identity/relaunch, feature probing,
//! game invite listeners, and discarded telemetry events.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{OsStr, OsString, c_char, c_void};

use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, VtableBuilder, put, register, text,
    unregister, with_text,
};
use crate::runtime;

/// Title identity and self-relaunch provider GUID.
pub const TITLE_PROVIDER: Guid = Guid::from_groups(
    0x973a_344e,
    0x24bf,
    0x4d0f,
    0x8457,
    [0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29],
);

/// Title interface GUID (`XGameGetXboxTitleId` / `XLaunchNewGame`).
pub const TITLE_IID: Guid = Guid::from_groups(
    0x2549_f142,
    0x6419,
    0x4a06,
    0x97b5,
    [0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34],
);

/// Runtime feature-availability provider/interface GUID.
pub const FEATURES: Guid = Guid::from_groups(
    0x8836_fe87,
    0xedb9,
    0x4fe3,
    0x8dad,
    [0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40],
);

/// Game invite listener provider/interface GUID.
pub const INVITES: Guid = Guid::from_groups(
    0x0651_aae2,
    0x4012,
    0x4077,
    0xbf84,
    [0x8b, 0x90, 0x97, 0x09, 0x0e, 0x2c],
);

/// Game telemetry event provider/interface GUID.
pub const EVENTS: Guid = Guid::from_groups(
    0xbbfb_dcc7,
    0xbfe7,
    0x409b,
    0xa5ca,
    [0xed, 0xf0, 0x54, 0x96, 0x0b, 0x4d],
);

type This = *const Object;

/// Bitmask of implemented `XGameRuntimeFeature` enum indices (`0..=16` and `18..=20`).
/// Excludes `XThread` (`17`) and `XGameStreaming` (`21`).
const SUPPORTED_FEATURE_MASK: u32 = ((1u32 << 17) - 1) | (0b111u32 << 18);

fn is_supported_feature(feature_index: u32) -> bool {
    feature_index < u32::BITS && ((SUPPORTED_FEATURE_MASK >> feature_index) & 1) != 0
}

/// Rewrites our own launcher argument vector for `XLaunchNewGame`.
///
/// Drops any stale title arguments after `--`, replaces at most the first
/// launcher-side argument matching `current_exe` when `replacement_exe` is
/// non-empty, and appends `--` followed by whitespace-delimited `title_args`.
fn build_relaunch_argv(
    launcher_args: Vec<OsString>,
    current_exe: &OsStr,
    replacement_exe: &str,
    title_args: &str,
) -> Vec<OsString> {
    let delimiter = OsStr::new("--");
    let mut prefix = Vec::with_capacity(launcher_args.len());
    let mut swapped = replacement_exe.is_empty();

    for token in launcher_args {
        if token == delimiter {
            break;
        }
        if !swapped && token == current_exe {
            prefix.push(OsString::from(replacement_exe));
            swapped = true;
        } else {
            prefix.push(token);
        }
    }

    let extra: Vec<OsString> = title_args.split_whitespace().map(OsString::from).collect();
    if !extra.is_empty() {
        prefix.push(OsString::from("--"));
        prefix.extend(extra);
    }
    prefix
}

extern "system" fn get_xbox_title_id(_: This, out_id: *mut u32) -> HRESULT {
    put(out_id, runtime::title().id)
}

extern "system" fn launch_new_game(
    _: This,
    exe_path: *const c_char,
    arguments: *const c_char,
    _default_user: *const c_void,
) {
    let target_exe = text(exe_path).unwrap_or_default();
    let target_args = text(arguments).unwrap_or_default();
    tracing::info!(
        exe = %target_exe,
        args = %target_args,
        "xgame XLaunchNewGame relaunch requested"
    );

    let active_exe = runtime::main_image()
        .and_then(runtime::image_path)
        .unwrap_or_default();
    let inherited: Vec<OsString> = std::env::args_os().skip(1).collect();
    let next_argv =
        build_relaunch_argv(inherited, active_exe.as_os_str(), &target_exe, &target_args);

    super::lifecycle::end_title(
        "XLaunchNewGame",
        Box::new(move || super::lifecycle::relaunch(next_argv)),
    );
    loop {
        std::thread::park();
    }
}

extern "system" fn query_feature_available(_: This, feature_index: u32) -> bool {
    is_supported_feature(feature_index)
}

extern "system" fn record_telemetry_event(
    _: This,
    _user: *const c_void,
    _service_config_id: *const c_char,
    _play_session_id: *const c_char,
    event_name: *const c_char,
    _dimensions_json: *const c_char,
    _measurements_json: *const c_char,
) -> HRESULT {
    with_text(event_name, |name| {
        if let Some(label) = name {
            tracing::trace!(event = %label, "xgame telemetry event dropped offline");
        }
    });
    S_OK
}

static TITLE_VTABLE: Methods<5> = VtableBuilder::<5>::with_iunknown()
    .bind(0x18, get_xbox_title_id as *const ())
    .bind(0x20, launch_new_game as *const ())
    .finish();
pub static TITLE_OBJECT: Object = Object::new("title", &TITLE_VTABLE);

static FEATURES_VTABLE: Methods<4> = VtableBuilder::<4>::with_iunknown()
    .bind(0x18, query_feature_available as *const ())
    .finish();
pub static FEATURES_OBJECT: Object = Object::new("features", &FEATURES_VTABLE);

static INVITES_VTABLE: Methods<5> = VtableBuilder::<5>::with_iunknown()
    .bind(0x18, register as *const ())
    .bind(0x20, unregister as *const ())
    .finish();
pub static INVITES_OBJECT: Object = Object::new("invites", &INVITES_VTABLE);

static EVENTS_VTABLE: Methods<4> = VtableBuilder::<4>::with_iunknown()
    .bind(0x18, record_telemetry_event as *const ())
    .finish();
pub static EVENTS_OBJECT: Object = Object::new("events", &EVENTS_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (EVENTS, EVENTS, &EVENTS_OBJECT),
    (FEATURES, FEATURES, &FEATURES_OBJECT),
    (INVITES, INVITES, &INVITES_OBJECT),
    (TITLE_PROVIDER, TITLE_IID, &TITLE_OBJECT),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn relaunch_argv_replaces_only_first_image_and_resets_title_tail() {
        let base = || {
            ["run", "game_a.exe", "game_a.exe", "--", "stale"]
                .map(OsString::from)
                .to_vec()
        };
        let current = OsStr::new("game_a.exe");

        assert_eq!(
            build_relaunch_argv(base(), current, "game_b.exe", " -map\t vice "),
            ["run", "game_b.exe", "game_a.exe", "--", "-map", "vice"]
        );
        assert_eq!(
            build_relaunch_argv(base(), current, "", "   "),
            ["run", "game_a.exe", "game_a.exe"]
        );
        assert_eq!(
            build_relaunch_argv(base(), current, "--", "fresh"),
            ["run", "--", "game_a.exe", "--", "fresh"]
        );
    }

    #[test]
    fn feature_mask_matches_implemented_runtime_areas() {
        for idx in 0..=25 {
            let expected = matches!(idx, 0..=16 | 18..=20);
            assert_eq!(query_feature_available(&FEATURES_OBJECT, idx), expected);
        }
        assert_eq!(
            record_telemetry_event(
                &EVENTS_OBJECT,
                null(),
                null(),
                null(),
                c"offline_ping".as_ptr(),
                null(),
                null()
            ),
            S_OK
        );
        let mut id = u32::MAX;
        assert_eq!(get_xbox_title_id(&TITLE_OBJECT, &mut id), S_OK);
        assert_eq!(id, runtime::title().id);
        assert_eq!(
            get_xbox_title_id(&TITLE_OBJECT, null_mut()),
            super::super::xasync::E_INVALIDARG
        );
    }
}
