//! The title's descriptor heaps: zeroed memory whose handles are plain
//! addresses, the same for the CPU and the GPU, as on the console.
//!
//! A view slot is 32 bytes and a sampler slot 16, the sizes of RDNA 2's
//! image and sampler descriptors, so a title that moves descriptors itself
//! moves whole ones. Render target and depth views are ours alone; their
//! 128 bytes leave room for whatever stride a title assumes.
//!
//! What the title writes into a slot is a record of ours (`records`): a tag
//! and two words that name a view, either whole or as an entry of the table
//! of views (`table`). Writes into shader-visible heaps are mirrored into
//! the host heaps behind them (`routes`, `host`); views of textures that
//! have no host copy yet wait for it (`waiting`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::This;

pub(crate) mod host;
pub(crate) mod stage;

mod heap_registry;
mod methods;
mod records;
mod routes;
mod table;
mod targets;
mod view;
mod waiting;

#[cfg(test)]
mod pins;
#[cfg(test)]
mod placed_words;
#[cfg(test)]
mod seqlock_tests;

#[cfg(test)]
pub(crate) use heap_registry::small_view_heap_for_tests;
pub(crate) use heap_registry::{
    Heap, OmmViewAccess, OmmViewProbe, create_heap, heap, inspect_omm_views,
};
use heap_registry::{VIEWS_KIND, shader_slot};
pub(crate) use methods::{
    copy, copy_simple, create_cbv, create_placed_srv, create_placed_uav, create_sampler,
    create_sampler_x, create_srv, create_uav, write_mip_view,
};
#[cfg(test)]
use records::write_record;
#[cfg(feature = "diagnostics")]
pub(crate) use records::{
    EVENT_WRITES_WAITED, LINGER_REFUSED, RECORDS, REMADE, REMADE_KEPT, SlotHolds, named,
    records_line,
};
#[cfg(test)]
use records::{READ_SPINS, read_words};
pub(crate) use records::{
    SlotRecord, entry_at, read_record, record_from_words, staged_record, view, view_from_words,
    writing,
};
use records::{VIEW_TAG, write_words};
pub(crate) use routes::{
    invalidate_native_range, mirror_now, release_dynamic, release_dynamic_batch, remake,
    structure_view_at, unmake_shown, view_slot_returning,
};
pub use routes::{view_slot_freed, view_slot_freeing};
#[cfg(test)]
use table::Views;
use table::{GENERATIONS, KIND_SHIFT, MIP, PLACED, view_at};
pub(crate) use table::{ended_in, entry_generation_matches, forget, placed_address, views_ended};
#[cfg(feature = "diagnostics")]
pub(crate) use table::{shapes_line, views_kept};
pub(crate) use targets::{RtvRecord, create_dsv, create_rtv, dsv_record, rtv_record};
pub(crate) use view::{View, structure_address};
use waiting::wait_for;
#[cfg(feature = "diagnostics")]
pub(crate) use waiting::{
    COPY_AT_WRITE, COPY_FOR_WAITING_SLOTS, COPY_LEFT_BY_DRAIN, PLACED_WRITTEN, PLACED_WRITTEN_NULL,
    STATEMENT_MAKINGS, makings_report,
};
pub(crate) use waiting::{make_waiting, stated_late, texture_made, waits};

/// Sets up offline shader translation as if running on a host whose view
/// heap's last slot, `last_slot`, is the null slot. A live run derives two
/// clamps from its view heap size (`host::probe_view_limit`), that null
/// slot and where the title's slots stop; both are passed on here.
pub fn translate_as_host(last_slot: u32) {
    let heap_size = last_slot.saturating_add(1);
    let emit_limits = (last_slot, host::title_end(heap_size));
    pegasus_shader::emit::set_view_heap_limit(emit_limits.0);
    pegasus_shader::emit::set_view_title_limit(emit_limits.1);
}

/// The bytes one descriptor takes in a heap of type `kind`: views,
/// samplers, render targets, depth.
fn increment(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(32),
        1 => Some(16),
        2 | 3 => Some(128),
        _ => None,
    }
}

/// Device method: [`increment`], 0 for a type it does not know.
pub(crate) extern "system" fn increment_size(_device: This, kind: u32) -> u32 {
    increment(kind).unwrap_or_default()
}
