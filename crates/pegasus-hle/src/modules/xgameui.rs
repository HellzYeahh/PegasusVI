//! System UI (`XGameUi`) runtime provider.
//!
//! Profile cards complete immediately offline without displaying UI.
//! Text entry opens a lightweight modal Win32 dialog on a worker thread and
//! returns the user's UTF-8 input (truncated by character count) or `E_ABORT`
//! on cancellation.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::ptr;

use super::xasync::{self, AsyncBlock, E_ABORT};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, VtableBuilder, put, text,
};

pub const PROVIDER: Guid = Guid::from_groups(
    0xdfcd_4649,
    0x4ff8,
    0x4043,
    0xba07,
    [0x35, 0xd6, 0x07, 0xdf, 0x98, 0xb0],
);

/// Retail 2026 interface GUID using the 2020 parameter ordering across slots `0x38..=0x98`.
pub const IID_2026: Guid = Guid::from_groups(
    0xeaf6_69df,
    0x5542,
    0x4590,
    0x99a3,
    [0x8d, 0xc0, 0x61, 0xf8, 0x37, 0xcc],
);

pub static OBJECT: Object = Object::new("game ui", &VTABLE);
pub const INTERFACES: &[Interface] = &[(PROVIDER, IID_2026, &OBJECT)];

type This = *const Object;

#[repr(u8)]
enum UiAsyncOp {
    ProfileCard,
    TextEntry,
}

static OP_PROFILE_CARD: UiAsyncOp = UiAsyncOp::ProfileCard;
static OP_TEXT_ENTRY: UiAsyncOp = UiAsyncOp::TextEntry;

impl UiAsyncOp {
    fn tag(&'static self) -> *const c_void {
        ptr::from_ref(self).cast()
    }
}

/// Converts optional dialog text into a NUL-terminated UTF-8 payload capped at
/// `char_limit` Unicode scalar values (`0` means unbounded).
fn format_text_entry_payload(
    accepted: Option<String>,
    char_limit: u32,
) -> Result<Vec<u8>, HRESULT> {
    let Some(mut text_value) = accepted else {
        tracing::debug!("xgameui text entry cancelled");
        return Err(E_ABORT);
    };
    tracing::debug!(
        chars = text_value.chars().count(),
        "xgameui text entry accepted"
    );
    if char_limit != 0 {
        if let Some((byte_cutoff, _)) = text_value.char_indices().nth(char_limit as usize) {
            text_value.truncate(byte_cutoff);
        }
    }
    text_value.push('\0');
    Ok(text_value.into_bytes())
}

/// Unified byte-count bridge converting `XAsync`'s `usize` result size to the
/// `XGameUi` 32-bit byte count only after the underlying async call succeeds.
///
/// Checking `hr < 0` first ensures cancellations (`E_ABORT`) and errors are never
/// obscured by a missing `out_bytes` pointer.
fn publish_utf8_byte_count(
    out_bytes: *mut u32,
    fetch: impl FnOnce(*mut usize) -> HRESULT,
) -> HRESULT {
    let mut native_len = 0usize;
    let hr = fetch(&mut native_len);
    if hr < 0 {
        return hr;
    }
    put(out_bytes, native_len as u32)
}

extern "system" fn show_profile_card_async(
    _: This,
    block: *mut AsyncBlock,
    _requestor: *const c_void,
    target_xuid: u64,
) -> HRESULT {
    tracing::debug!(xuid = target_xuid, "xgameui profile card skipped offline");
    xasync::finished(block, OP_PROFILE_CARD.tag(), S_OK)
}

extern "system" fn show_profile_card_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::XAsyncGetResult(
        block,
        OP_PROFILE_CARD.tag(),
        0,
        ptr::null_mut(),
        ptr::null_mut(),
    )
}

extern "system" fn show_text_entry_async(
    _: This,
    block: *mut AsyncBlock,
    title_raw: *const c_char,
    description_raw: *const c_char,
    default_raw: *const c_char,
    _input_scope: u32,
    max_length: u32,
) -> HRESULT {
    let title = text(title_raw).unwrap_or_default();
    let description = text(description_raw).unwrap_or_default();
    let default_text = text(default_raw).unwrap_or_default();
    tracing::debug!(
        %title,
        %description,
        max_length,
        "xgameui text entry opened"
    );

    xasync::pending_with(block, OP_TEXT_ENTRY.tag(), move || {
        let user_input =
            win32_dialog::prompt_modal(&title, &description, &default_text, max_length);
        format_text_entry_payload(user_input, max_length)
    })
}

extern "system" fn show_text_entry_result_size(
    _: This,
    block: *mut AsyncBlock,
    out_size: *mut u32,
) -> HRESULT {
    publish_utf8_byte_count(out_size, |native_size| {
        xasync::XAsyncGetResultSize(block, native_size)
    })
}

extern "system" fn show_text_entry_result(
    _: This,
    block: *mut AsyncBlock,
    buffer_size: u32,
    buffer: *mut c_char,
    out_used: *mut u32,
) -> HRESULT {
    let read_result = |native_used: *mut usize| {
        xasync::XAsyncGetResult(
            block,
            OP_TEXT_ENTRY.tag(),
            buffer_size as usize,
            buffer.cast(),
            native_used,
        )
    };
    if out_used.is_null() {
        read_result(ptr::null_mut())
    } else {
        publish_utf8_byte_count(out_used, read_result)
    }
}

/// Self-contained Win32 in-memory modal dialog builder and window procedure.
mod win32_dialog {
    use std::ptr;

    use windows_sys::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::SetFocus;
    use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, DLGTEMPLATE};

    const CTRL_EDIT_ID: i32 = 100;
    const MSG_EM_SETSEL: u32 = 0x00B1;
    const MSG_EM_LIMITTEXT: u32 = 0x00C5;

    const ATOM_BUTTON: u16 = 0x0080;
    const ATOM_EDIT: u16 = 0x0081;
    const ATOM_STATIC: u16 = 0x0082;

    struct ModalState {
        char_limit: u32,
        accepted_text: Option<String>,
    }

    struct DialogControl<'a> {
        style: u32,
        bounds: [u16; 4],
        id: u16,
        class_atom: u16,
        caption: &'a str,
    }

    /// Accumulates a DWORD-aligned Win32 `DLGTEMPLATE` byte stream as `Vec<u32>`.
    struct DlgTemplateWriter {
        dwords: Vec<u32>,
        pending_low_word: Option<u16>,
    }

    impl DlgTemplateWriter {
        fn new() -> Self {
            Self {
                dwords: Vec::with_capacity(64),
                pending_low_word: None,
            }
        }

        fn align_dword(&mut self) {
            if let Some(lo) = self.pending_low_word.take() {
                self.dwords.push(u32::from(lo));
            }
        }

        fn push_dword(&mut self, value: u32) {
            self.align_dword();
            self.dwords.push(value);
        }

        fn push_word(&mut self, word: u16) {
            match self.pending_low_word.take() {
                None => self.pending_low_word = Some(word),
                Some(lo) => self.dwords.push(u32::from(lo) | (u32::from(word) << 16)),
            }
        }

        fn push_utf16_nul(&mut self, text: &str) {
            for unit in text.encode_utf16().filter(|&u| u != 0) {
                self.push_word(unit);
            }
            self.push_word(0);
        }

        fn push_control(&mut self, ctrl: &DialogControl<'_>) {
            self.push_dword(wm::WS_CHILD | wm::WS_VISIBLE | ctrl.style);
            self.push_dword(0); // exStyle
            for coord in ctrl.bounds {
                self.push_word(coord);
            }
            self.push_word(ctrl.id);
            self.push_word(0xFFFF); // predefined system class marker
            self.push_word(ctrl.class_atom);
            self.push_utf16_nul(ctrl.caption);
            self.push_word(0); // zero creation-data bytes
            self.align_dword();
        }

        fn into_dwords(mut self) -> Vec<u32> {
            self.align_dword();
            self.dwords
        }
    }

    pub(super) fn build_template(title: &str, description: &str, default_text: &str) -> Vec<u32> {
        let controls = [
            DialogControl {
                style: 0,
                bounds: [7, 7, 226, 10],
                id: 0xFFFF,
                class_atom: ATOM_STATIC,
                caption: description,
            },
            DialogControl {
                style: wm::WS_TABSTOP | wm::WS_BORDER | wm::ES_AUTOHSCROLL as u32,
                bounds: [7, 20, 226, 12],
                id: CTRL_EDIT_ID as u16,
                class_atom: ATOM_EDIT,
                caption: default_text,
            },
            DialogControl {
                style: wm::WS_TABSTOP | wm::BS_DEFPUSHBUTTON as u32,
                bounds: [129, 40, 50, 14],
                id: wm::IDOK as u16,
                class_atom: ATOM_BUTTON,
                caption: "OK",
            },
            DialogControl {
                style: wm::WS_TABSTOP | wm::BS_PUSHBUTTON as u32,
                bounds: [183, 40, 50, 14],
                id: wm::IDCANCEL as u16,
                class_atom: ATOM_BUTTON,
                caption: "Cancel",
            },
        ];

        let dialog_style = wm::WS_POPUP
            | wm::WS_CAPTION
            | wm::WS_SYSMENU
            | (wm::DS_MODALFRAME | wm::DS_CENTER | wm::DS_SETFOREGROUND) as u32;

        let mut writer = DlgTemplateWriter::new();
        writer.push_dword(dialog_style);
        writer.push_dword(wm::WS_EX_TOPMOST);
        writer.push_word(controls.len() as u16);
        for coord in [0u16, 0, 240, 62] {
            writer.push_word(coord);
        }
        writer.push_word(0); // no menu
        writer.push_word(0); // default dialog class
        writer.push_utf16_nul(title);
        writer.align_dword();

        for ctrl in &controls {
            writer.push_control(ctrl);
        }
        writer.into_dwords()
    }

    pub(super) fn prompt_modal(
        title: &str,
        description: &str,
        default_text: &str,
        char_limit: u32,
    ) -> Option<String> {
        let template = build_template(title, description, default_text);
        let mut state = ModalState {
            char_limit,
            accepted_text: None,
        };
        // SAFETY: `template` is a DWORD-aligned Win32 dialog template and `state`
        // remains pinned on this stack frame until `DialogBoxIndirectParamW` returns.
        unsafe {
            wm::DialogBoxIndirectParamW(
                GetModuleHandleW(ptr::null()),
                template.as_ptr().cast::<DLGTEMPLATE>(),
                ptr::null_mut(),
                Some(dialog_proc),
                ptr::from_mut(&mut state) as LPARAM,
            );
        }
        state.accepted_text
    }

    extern "system" fn dialog_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> isize {
        // SAFETY: Handles our modal dialog created in `prompt_modal` with `&mut ModalState`
        // passed through `lparam` on `WM_INITDIALOG`.
        unsafe {
            let edit_hwnd = wm::GetDlgItem(hwnd, CTRL_EDIT_ID);
            match msg {
                wm::WM_INITDIALOG => {
                    wm::SetWindowLongPtrW(hwnd, wm::GWLP_USERDATA, lparam);
                    let state = &*(lparam as *const ModalState);
                    wm::SendMessageW(edit_hwnd, MSG_EM_LIMITTEXT, state.char_limit as WPARAM, 0);
                    wm::SendMessageW(edit_hwnd, MSG_EM_SETSEL, 0, -1);
                    SetFocus(edit_hwnd);
                    0
                }
                wm::WM_COMMAND => {
                    let control_id = (wparam & 0xFFFF) as i32;
                    if control_id == wm::IDOK {
                        let ptr_raw =
                            wm::GetWindowLongPtrW(hwnd, wm::GWLP_USERDATA) as *mut ModalState;
                        let Some(state) = ptr_raw.as_mut() else {
                            return 0;
                        };
                        let buf_units = wm::GetWindowTextLengthW(edit_hwnd).max(0) + 1;
                        let mut wide_buf = vec![0u16; buf_units as usize];
                        let copied =
                            wm::GetWindowTextW(edit_hwnd, wide_buf.as_mut_ptr(), buf_units);
                        wide_buf.truncate(copied.max(0) as usize);
                        state.accepted_text = Some(String::from_utf16_lossy(&wide_buf));
                    } else if control_id != wm::IDCANCEL {
                        return 0;
                    }
                    wm::EndDialog(hwnd, isize::from(control_id == wm::IDOK));
                    1
                }
                _ => 0,
            }
        }
    }
}

static VTABLE: Methods<20> = VtableBuilder::<20>::with_iunknown()
    .bind(0x38, show_profile_card_async as *const ())
    .bind(0x40, show_profile_card_result as *const ())
    .bind(0x88, show_text_entry_async as *const ())
    .bind(0x90, show_text_entry_result_size as *const ())
    .bind(0x98, show_text_entry_result as *const ())
    .finish();

#[cfg(test)]
mod tests {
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
    fn utf8_text_result_truncates_by_chars_and_retries_after_short_buffer() {
        assert_eq!(format_text_entry_payload(None, 0), Err(E_ABORT));
        assert_eq!(
            format_text_entry_payload(Some("hi".into()), 0).unwrap(),
            b"hi\0"
        );

        let mut block = fresh_block();
        let encoded = format_text_entry_payload(Some("a\u{1f30d}z".into()), 2);
        assert_eq!(
            xasync::finished_with(&mut block, OP_TEXT_ENTRY.tag(), encoded),
            S_OK
        );

        let mut byte_size = 0u32;
        assert_eq!(
            show_text_entry_result_size(&OBJECT, &mut block, &mut byte_size),
            S_OK
        );
        assert_eq!(byte_size, 6);

        let mut out_buf = [0u8; 6];
        let mut used = 0u32;
        assert_eq!(
            show_text_entry_result(
                &OBJECT,
                &mut block,
                5,
                out_buf.as_mut_ptr().cast(),
                &mut used
            ),
            xasync::E_NOT_SUFFICIENT_BUFFER
        );
        assert_eq!(used, 0);

        assert_eq!(
            show_text_entry_result(
                &OBJECT,
                &mut block,
                6,
                out_buf.as_mut_ptr().cast(),
                &mut used
            ),
            S_OK
        );
        assert_eq!(used, byte_size);
        assert_eq!(&out_buf, "a\u{1f30d}\0".as_bytes());
    }

    #[test]
    fn text_counts_keep_cancellation_status_and_accept_null_used_output() {
        let mut block = fresh_block();
        let mut count = 77u32;

        assert_eq!(
            xasync::finished(&mut block, OP_TEXT_ENTRY.tag(), E_ABORT),
            S_OK
        );
        assert_eq!(
            show_text_entry_result_size(&OBJECT, &mut block, null_mut()),
            E_ABORT
        );
        assert_eq!(
            show_text_entry_result_size(&OBJECT, &mut block, &mut count),
            E_ABORT
        );
        assert_eq!(
            show_text_entry_result(&OBJECT, &mut block, 0, null_mut(), &mut count),
            E_ABORT
        );
        assert_eq!(count, 77);

        assert_eq!(
            xasync::finished_with(&mut block, OP_TEXT_ENTRY.tag(), Ok(vec![0u8])),
            S_OK
        );
        assert_eq!(
            show_text_entry_result_size(&OBJECT, &mut block, null_mut()),
            xasync::E_INVALIDARG
        );
        let mut single = 0x55i8;
        assert_eq!(
            show_text_entry_result(&OBJECT, &mut block, 1, &mut single, null_mut()),
            S_OK
        );
        assert_eq!(single, 0);
    }

    #[test]
    fn dialog_template_encodes_four_controls_with_dword_alignment() {
        let words = win32_dialog::build_template("Title", "Prompt", "Default");
        // Header dwords: style, exStyle, then cdit=4 in low 16 bits of dword 2.
        assert!(words.len() > 12);
        assert_eq!(words[2] & 0xFFFF, 4);
    }
}
