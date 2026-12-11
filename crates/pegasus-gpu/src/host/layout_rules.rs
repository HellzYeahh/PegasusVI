//! Which legacy resource states a host texture may be put in, how a list
//! notes a texture's use for the barriers it records later, and the plain
//! transition barrier.
//!
//! States and flags travel as `u32` bit sets here, as the lists keep them.

use windows::Win32::Graphics::Direct3D12::*;

use super::WRITE_STATES;

/// A state's bits as the lists keep them.
const fn bits(state: D3D12_RESOURCE_STATES) -> u32 {
    state.0 as u32
}

/// Whether `flags` has the resource flag `flag`.
const fn has(flags: u32, flag: D3D12_RESOURCE_FLAGS) -> bool {
    flags & flag.0 as u32 != 0
}

/// The class a list notes for every use that only reads a texture: by
/// shaders through a view (pixel and non-pixel shader resource), by a depth
/// view that writes no plane (depth read), or as a copy's or resolve's
/// source. All reads share it, since a depth texture that one draw tests
/// and another draw's shaders sample is in the same use for both.
pub(crate) const TEXTURE_READ: u32 = bits(D3D12_RESOURCE_STATE_DEPTH_READ)
    | bits(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
    | bits(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

/// What a list notes (`HostList::uses`) for a use that needs the state
/// `needed`: a use that writes the texture in any way keeps its whole
/// state, and every other use is the one read class, [`TEXTURE_READ`].
pub(crate) fn use_class(needed: u32) -> u32 {
    match needed & WRITE_STATES {
        0 => TEXTURE_READ,
        _ => needed,
    }
}

/// `state` less what a host texture with resource flags `flags` cannot be
/// in. The console lets the title name any state its own resource allows,
/// such as unordered access on a depth target, while the host's copy of
/// that texture cannot allow both. Without the render-target flag the
/// texture cannot be a render target; without unordered access it cannot
/// be in that state; without depth-stencil it can neither write nor read
/// depth; and with shader resources denied, shaders cannot read it.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    let mut out_of_reach = 0;
    if !has(flags, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        out_of_reach |= bits(D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    if !has(flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        out_of_reach |= bits(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    if !has(flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        out_of_reach |=
            bits(D3D12_RESOURCE_STATE_DEPTH_WRITE) | bits(D3D12_RESOURCE_STATE_DEPTH_READ);
    }
    if has(flags, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) {
        out_of_reach |= bits(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
            | bits(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
    state & !out_of_reach
}

/// A transition of every subresource of `resource` from `before` to
/// `after`. The barrier borrows the resource: it holds no reference of its
/// own, so it must not outlive `resource` and is never released.
pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a copy of the borrowed pointer, without a
                // reference added; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}
