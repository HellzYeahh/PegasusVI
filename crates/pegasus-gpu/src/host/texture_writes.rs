//! Which legacy resource states write a texture, for telling a list that only reads a texture
//! from one that changes it.

use windows::Win32::Graphics::Direct3D12::*;

/// A state's bit, as the lists note states (`u32`).
const fn bit(state: D3D12_RESOURCE_STATES) -> u32 {
    state.0 as u32
}

/// Every state in which the texture's contents can change: drawn into, written through an
/// unordered view or a depth view, streamed out to, copied or resolved into, written by video
/// decode, processing or encode, or built as a ray-tracing structure. A list that uses a texture
/// in none of them only reads it.
pub(super) const WRITE_STATES: u32 = bit(D3D12_RESOURCE_STATE_RENDER_TARGET)
    | bit(D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
    | bit(D3D12_RESOURCE_STATE_DEPTH_WRITE)
    | bit(D3D12_RESOURCE_STATE_STREAM_OUT)
    | bit(D3D12_RESOURCE_STATE_COPY_DEST)
    | bit(D3D12_RESOURCE_STATE_RESOLVE_DEST)
    | bit(D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE)
    | bit(D3D12_RESOURCE_STATE_VIDEO_PROCESS_WRITE)
    | bit(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
    | bit(D3D12_RESOURCE_STATE_VIDEO_ENCODE_WRITE);
