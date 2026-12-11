//! Compiling our own small HLSL shaders at run time with the system's FXC (`D3DCompile`), for the
//! passes that draw planes, sharpen, unpack shadow atlases and the like.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::core::{Error, PCSTR, Result as WinResult, s};

/// The bytes a blob holds, borrowed from it.
fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: a blob's pointer and size describe memory it owns for as long as it lives, which
    // the borrow ties the slice to.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

/// Compiles the function named `entry` in HLSL `source` for shader model `target` (such as
/// `cs_5_1`), without macros, includes or extra flags, and returns its bytecode. When the
/// compiler refuses, its messages are logged and its error returned.
pub(crate) fn compile(source: &str, entry: PCSTR, target: PCSTR) -> WinResult<Vec<u8>> {
    let mut bytecode: Option<ID3DBlob> = None;
    let mut messages: Option<ID3DBlob> = None;
    // SAFETY: `source`, `entry` and `target` outlive the call, and both out slots are ours. The
    // name only labels the compiler's messages.
    let outcome = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("inline_hlsl"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut bytecode,
            Some(&mut messages),
        )
    };
    match (outcome, bytecode) {
        (Err(refused), _) => {
            if let Some(blob) = &messages {
                let said = String::from_utf8_lossy(blob_bytes(blob));
                tracing::warn!("shaders of ours: one did not compile: {said}");
            }
            Err(refused)
        }
        (Ok(()), Some(blob)) => Ok(blob_bytes(&blob).to_vec()),
        (Ok(()), None) => Err(Error::empty()),
    }
}
