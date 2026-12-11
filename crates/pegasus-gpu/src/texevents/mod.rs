//! Host textures that follow the title's texture events.
//!
//! Two kinds of title texture are filled here rather than written by the
//! host (`crate::texture` holds those, apart from a writing lock of the
//! title's, `objects::lock_written`):
//!
//! **Placed textures** ([`registry`]). The title puts a texture in memory
//! and views it with device method 0x230. Its contents only change at a
//! title event: a view's creation (`tex_init_loaded_q`, `tex_create`), a
//! rewrite of the view at another first level, or the release of the
//! memory (a placed chunk's release, the pager's unmap, a mip handle's
//! release). At each 0x230 call ([`placed`]) the registry describes a host
//! texture holding exactly the shown levels, keyed by start address, or
//! refills the entry's own for the same description and level, and queues
//! its upload in event order. The bytes are read and detiled after the call
//! by a reader thread, or by the drain that gets there first ([`upload`]).
//! A submission puts the queued copies ahead of its lists ([`take_for_submission`],
//! `Host::texture_send`) and then makes the slots the events wrote; a slot
//! that showed the same texture at other levels keeps showing it until
//! every list that can read the slot is ordered after the new copy
//! ([`hold`]). Every host view of a registry record is the entry's texture
//! ([`lookup`]); no title memory is read for it. A release takes the entries
//! in the range out and nulls the slots showing them at the next drain.
//!
//! Mip handles (`crate::mips`) hold streamed levels outside title memory;
//! a handle's shown texture is a registry entry keyed by the handle, served
//! like any entry, its uploads and copies done by `crate::mips`. A texture
//! given to a handle before any drain sent its copies waits behind the
//! entry until one does ([`handle_shows`]). One host texture may be the
//! entry of several handles, or leave and come back under another.
//!
//! **Texture objects the title fills** ([`objects`]). Resource objects
//! created at an address, committed or in a heap, with no target, depth or
//! unordered-access flag, and textures made for views the title places over
//! such an object's memory, take their contents from the title's events:
//! filled whole at their making once an event said the memory is written,
//! and again at each event (the last Unmap after a writing lock, the video
//! player's write-back). A view of memory where such an object lies is not
//! the registry's ([`takes`]).
//!
//! Registry textures are created in the copy state and leave every drain
//! in their resting state ([`RegistryTexture::resting_state`]): shader read, plus copy source
//! for a loaded handle's. No title barrier reaches them and no list moves
//! them, except a loaded handle's texture under a title resource object
//! (`crate::resource` `at_handle`), which a list moves for a use its
//! resting state lacks and back before it closes (`HostList::own_use`).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATES,
};

use crate::descriptor::View;

#[cfg(feature = "diagnostics")]
mod doubts;
mod hosted;
#[cfg(feature = "diagnostics")]
pub mod mips;
mod objects;
mod registry;
mod shape;
mod slots;
mod tally;
mod upload;

pub(crate) use self::hosted::{FirstNeed, RegistryTexture};
pub use self::objects::{VideoIdle, unlocking, video_skipped, video_written};
pub(crate) use self::objects::{
    bink_written_within, object_created, object_made, object_mapped, object_released, object_told,
    object_unmapped,
};
#[cfg(feature = "diagnostics")]
pub(crate) use self::objects::{drawn_object, seen, serves};
pub use self::registry::unmapped;
pub(crate) use self::registry::{
    NoTexture, handle_released, handle_sent, handle_shows, left, lookup, ours, placed, placed_in,
    released, slot_writing, slot_written, slots_showing, takes,
};
#[cfg(feature = "diagnostics")]
pub(crate) use self::registry::{peek_ready, picked};
pub(crate) use self::shape::{LevelShape, handle_shape};
pub(crate) use self::slots::{
    Hold, flips_took, freed_held, held_slots_due, hold, linger, linger_over, lingers_expired,
    not_held, not_shown, record_as_made, slot_freed, slot_made, slot_returning, tried, unshown,
};
pub(crate) use self::tally::count_slot_nulled;
// Types callers receive by value; kept nameable at their old paths.
#[cfg(feature = "diagnostics")]
pub(crate) use self::tally::{nulled_naming, report};
pub(crate) use self::upload::{
    DrainTake, object_uploads_waiting, resting_shader_read, take_for_submission, upload_memory,
};
#[allow(unused_imports)]
pub(crate) use self::{
    objects::TitleObjectUpload, registry::RegistryAnswer, slots::LetThrough, upload::DrainedUpload,
};

/// The state registry textures rest in between drains: readable by every
/// shader stage.
const SHADER_READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);

/// Diagnostics builds check uploads: an entry's bytes are hashed at its
/// upload and again, round robin, at each frame's first drain.
const fn hash_checks_on() -> bool {
    HASH_CHECKS
}
const HASH_CHECKS: bool = cfg!(feature = "diagnostics");

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bink_gate_tests {
    use super::objects::bink_active_at;

    #[test]
    fn bink_active_at_respects_zero_and_window_bounds() {
        assert!(!bink_active_at(0, 100, 500));
        assert!(bink_active_at(100, 100, 500));
        assert!(bink_active_at(100, 600, 500));
        assert!(!bink_active_at(100, 601, 500));
    }
}
