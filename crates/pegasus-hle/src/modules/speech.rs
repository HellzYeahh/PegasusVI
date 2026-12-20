//! Xbox Accessibility speech-synthesis provider (`XSpeechSynthesizer*`).
//!
//! Provides a silent, self-contained implementation: voice enumeration reports no
//! host voices and every text/SSML synthesis request yields a valid zero-sample
//! 16 kHz mono 16-bit PCM RIFF/WAVE stream so narration paths complete cleanly.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xasync::E_NOT_SUFFICIENT_BUFFER;
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, text,
};

/// Accessibility API provider GUID (closed captions, high contrast, speech).
pub const PROVIDER: Guid = Guid::new(
    0x3E24_1977,
    0x6237,
    0x41E9,
    [0x85, 0x59, 0x10, 0x2C, 0x2D, 0x99, 0x83, 0xF1],
);

/// Accessibility interface GUID (`XSpeechSynthesizer` ABI).
pub const IID: Guid = Guid::new(
    0xD722_B373,
    0x8C4D,
    0x4692,
    [0x9E, 0x51, 0xD6, 0xAD, 0x9B, 0x37, 0xAA, 0x7D],
);

/// Singleton COM object exposed through `QueryApiImpl`.
pub static OBJECT: Object = Object::new("accessibility", &SPEECH_VTABLE);

/// Interface registration table consumed by `xgameruntime`.
pub const INTERFACES: &[Interface] = &[(PROVIDER, IID, &OBJECT)];

/// Builds a valid 44-byte zero-sample PCM RIFF/WAVE header at compile time.
const fn build_empty_pcm_wav(sample_rate: u32, channels: u16, bits_per_sample: u16) -> [u8; 44] {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * (block_align as u32);
    let riff_size = 36u32.to_le_bytes();
    let fmt_size = 16u32.to_le_bytes();
    let pcm_tag = 1u16.to_le_bytes();
    let ch = channels.to_le_bytes();
    let sr = sample_rate.to_le_bytes();
    let br = byte_rate.to_le_bytes();
    let ba = block_align.to_le_bytes();
    let bps = bits_per_sample.to_le_bytes();

    [
        b'R',
        b'I',
        b'F',
        b'F',
        riff_size[0],
        riff_size[1],
        riff_size[2],
        riff_size[3],
        b'W',
        b'A',
        b'V',
        b'E',
        b'f',
        b'm',
        b't',
        b' ',
        fmt_size[0],
        fmt_size[1],
        fmt_size[2],
        fmt_size[3],
        pcm_tag[0],
        pcm_tag[1],
        ch[0],
        ch[1],
        sr[0],
        sr[1],
        sr[2],
        sr[3],
        br[0],
        br[1],
        br[2],
        br[3],
        ba[0],
        ba[1],
        bps[0],
        bps[1],
        b'd',
        b'a',
        b't',
        b'a',
        0,
        0,
        0,
        0,
    ]
}

/// Valid 16 kHz, 16-bit mono PCM WAV container with zero sample bytes.
const EMPTY_WAV_HEADER: [u8; 44] = build_empty_pcm_wav(16_000, 1, 16);

#[repr(u8)]
enum OpaqueTag {
    Synth = 1,
    Stream = 2,
}

static SYNTH_SENTINEL: OpaqueTag = OpaqueTag::Synth;
static STREAM_SENTINEL: OpaqueTag = OpaqueTag::Stream;

type ApiObj = *const Object;

extern "system" fn abi_enumerate_voices(
    _self: ApiObj,
    _user_ctx: *mut c_void,
    _visitor: *const c_void,
) -> HRESULT {
    S_OK
}

extern "system" fn abi_create_synthesizer(_self: ApiObj, out_handle: *mut *const u8) -> HRESULT {
    put(out_handle, (&raw const SYNTH_SENTINEL).cast::<u8>())
}

extern "system" fn abi_close_handle(_self: ApiObj, _handle: *const u8) -> HRESULT {
    S_OK
}

extern "system" fn abi_set_default_voice(_self: ApiObj, _handle: *const u8) -> HRESULT {
    S_OK
}

extern "system" fn abi_set_custom_voice(
    _self: ApiObj,
    _handle: *const u8,
    _voice_id: *const c_char,
) -> HRESULT {
    S_OK
}

extern "system" fn abi_create_silent_stream(
    _self: ApiObj,
    _synth: *const u8,
    utterance: *const c_char,
    out_stream: *mut *const u8,
) -> HRESULT {
    tracing::debug!(
        utterance = text(utterance).unwrap_or_default(),
        "speech: returning silent 16kHz PCM stream"
    );
    put(out_stream, (&raw const STREAM_SENTINEL).cast::<u8>())
}

extern "system" fn abi_get_stream_size(
    _self: ApiObj,
    _stream: *const u8,
    out_bytes: *mut usize,
) -> HRESULT {
    put(out_bytes, EMPTY_WAV_HEADER.len())
}

extern "system" fn abi_get_stream_data(
    _self: ApiObj,
    _stream: *const u8,
    capacity: usize,
    dst: *mut u8,
    bytes_written: *mut usize,
) -> HRESULT {
    let required = EMPTY_WAV_HEADER.len();
    if dst.is_null() || capacity < required {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    // SAFETY: `dst` is verified non-null and `capacity >= required`.
    unsafe {
        std::ptr::copy_nonoverlapping(EMPTY_WAV_HEADER.as_ptr(), dst, required);
        if !bytes_written.is_null() {
            bytes_written.write(required);
        }
    }
    S_OK
}

/// COM vtable matching the 22-slot Xbox accessibility interface (`0x00..=0xA8`).
static SPEECH_VTABLE: Methods<22> = Methods([
    missing::<0> as *const (),             // 0x00 QueryInterface
    add_ref as *const (),                  // 0x08 AddRef
    add_ref as *const (),                  // 0x10 Release
    missing::<3> as *const (),             // 0x18 closed captions
    missing::<4> as *const (),             // 0x20 closed captions
    missing::<5> as *const (),             // 0x28 high contrast
    missing::<6> as *const (),             // 0x30 speech-to-text
    missing::<7> as *const (),             // 0x38 speech-to-text
    abi_enumerate_voices as *const (),     // 0x40 EnumerateInstalledVoices
    abi_create_synthesizer as *const (),   // 0x48 Create
    abi_close_handle as *const (),         // 0x50 CloseHandle
    abi_set_default_voice as *const (),    // 0x58 SetDefaultVoice
    abi_set_custom_voice as *const (),     // 0x60 SetCustomVoice
    abi_create_silent_stream as *const (), // 0x68 CreateStreamFromText
    abi_close_handle as *const (),         // 0x70 CloseStreamHandle
    abi_get_stream_size as *const (),      // 0x78 GetStreamDataSize
    abi_get_stream_data as *const (),      // 0x80 GetStreamData
    missing::<17> as *const (),            // 0x88 speech-to-text
    missing::<18> as *const (),            // 0x90 speech-to-text
    missing::<19> as *const (),            // 0x98 speech-to-text
    missing::<20> as *const (),            // 0xA0 speech-to-text
    abi_create_silent_stream as *const (), // 0xA8 CreateStreamFromSsml
]);

#[cfg(test)]
mod speech_tests {
    use super::{
        EMPTY_WAV_HEADER, OBJECT, abi_create_silent_stream, abi_create_synthesizer,
        abi_get_stream_data, abi_get_stream_size,
    };
    use crate::modules::xasync::E_NOT_SUFFICIENT_BUFFER;
    use crate::modules::xgameruntime::S_OK;

    #[test]
    fn empty_wav_header_encodes_16khz_mono_pcm16() {
        assert_eq!(&EMPTY_WAV_HEADER[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(EMPTY_WAV_HEADER[4..8].try_into().unwrap()),
            36
        );
        assert_eq!(&EMPTY_WAV_HEADER[8..16], b"WAVEfmt ");
        assert_eq!(
            u16::from_le_bytes(EMPTY_WAV_HEADER[20..22].try_into().unwrap()),
            1
        );
        assert_eq!(
            u16::from_le_bytes(EMPTY_WAV_HEADER[22..24].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_le_bytes(EMPTY_WAV_HEADER[24..28].try_into().unwrap()),
            16_000
        );
        assert_eq!(
            u32::from_le_bytes(EMPTY_WAV_HEADER[28..32].try_into().unwrap()),
            32_000
        );
        assert_eq!(&EMPTY_WAV_HEADER[36..44], b"data\0\0\0\0");
    }

    #[test]
    fn speech_stream_size_and_copy_validate_buffer_capacity() {
        let obj = &raw const OBJECT;
        let mut synth = std::ptr::null();
        assert_eq!(abi_create_synthesizer(obj, &mut synth), S_OK);
        assert!(!synth.is_null());

        let mut stream = std::ptr::null();
        assert_eq!(
            abi_create_silent_stream(obj, synth, c"hello".as_ptr(), &mut stream),
            S_OK
        );
        assert!(!stream.is_null());

        let mut needed = 0usize;
        assert_eq!(abi_get_stream_size(obj, stream, &mut needed), S_OK);
        assert_eq!(needed, 44);

        let mut small = [0u8; 16];
        assert_eq!(
            abi_get_stream_data(
                obj,
                stream,
                small.len(),
                small.as_mut_ptr(),
                std::ptr::null_mut()
            ),
            E_NOT_SUFFICIENT_BUFFER
        );

        let mut out = [0u8; 64];
        let mut written = 0usize;
        assert_eq!(
            abi_get_stream_data(obj, stream, out.len(), out.as_mut_ptr(), &mut written),
            S_OK
        );
        assert_eq!(written, 44);
        assert_eq!(&out[..44], &EMPTY_WAV_HEADER);
    }
}
