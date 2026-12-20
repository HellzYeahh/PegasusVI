//! A view as the title described it.

use crate::object::This;

type HostViewWords = [u32; 10];
type HostSamplerWords = [u32; 13];
type ConsoleSamplerWords = [u32; 27];
type PlacedResourceWords = [u32; 14];
type PlacedViewWords = [u32; 16];

/// Title-authored descriptor payload stored in host-layout word form so the
/// descriptor table can materialize or recreate host D3D12 views on demand.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum View {
    /// Placed memory view without a backing resource object: `(is_uav, resource_desc, view_words)`.
    Placed(bool, PlacedResourceWords, PlacedViewWords),
    /// Shader resource view: `(resource_handle, optional_srv_desc)`.
    Shader(usize, Option<HostViewWords>),
    /// Unordered access view: `(resource_handle, counter_handle, optional_uav_desc)`.
    Unordered(usize, usize, Option<HostViewWords>),
    /// Constant buffer view: `(gpu_virtual_address, byte_size)`.
    Constant(u64, u32),
    /// Standard D3D12 host-layout sampler descriptor words.
    Sampler(HostSamplerWords),
    /// Native console sampler descriptor words (filter/address/LOD/border plus console-private tail).
    ConsoleSampler(ConsoleSamplerWords),
}

/// The dimension word of a buffer, in a resource description.
const BUFFER: u32 = 1;

impl View {
    /// True for views that read buffer memory (constant buffers, buffer
    /// views of objects or of placed memory); their host slots are only
    /// built for draws. Unordered views of textures the title placed itself
    /// count too, since no path builds a host view for them (`host::make`).
    pub(crate) fn views_buffer(&self) -> bool {
        match self {
            View::Constant(..) => true,
            // A shader view of a title-placed texture always has a host
            // texture once its record exists: either the registry's
            // (`crate::texevents`) or the object living at that memory
            // (`host::placed_texture`), filled by that object's declarations
            // or from video memory. So its slot is built at write time.
            View::Placed(uav, desc, _) => *uav || desc[0] == BUFFER,
            View::Shader(object, _) | View::Unordered(object, ..) => {
                crate::resource::buffer_bytes(*object as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }

    /// The resource objects the view names (0 for none).
    pub(super) fn resources(&self) -> [usize; 2] {
        match self {
            View::Shader(object, _) => [*object, 0],
            View::Unordered(object, counter, _) => [*object, *counter],
            _ => [0; 2],
        }
    }

    /// The texture object the view is of, when that texture has no host
    /// copy yet (`crate::resource::host_waits`): a slot written with such a
    /// view stays null until the texture is first used.
    pub(super) fn waiting_texture(&self) -> Option<usize> {
        let (View::Shader(object, _) | View::Unordered(object, ..)) = self else {
            return None;
        };
        crate::resource::host_waits(*object as This).then_some(*object)
    }
}

/// The title address of the top level a structure view names (a shader
/// view of dimension 11, `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`):
/// its description's words 4 and 5.
pub(crate) fn structure_address(asked: &View) -> Option<u64> {
    const STRUCTURE: u32 = 11;
    let View::Shader(_, Some(words)) = asked else {
        return None;
    };
    (words[1] == STRUCTURE).then(|| u64::from(words[5]) << 32 | u64::from(words[4]))
}
