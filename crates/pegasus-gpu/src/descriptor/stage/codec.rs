//! The five words a record carries after its index and generation
//! (`super::super::SlotRecord::carried_words`), which let a bind find a view without a
//! lookup. Three shapes share the same layout `[a, b, c, tag, check]`:
//!
//! | shape            | a            | b, c                      | tag            |
//! |------------------|--------------|---------------------------|----------------|
//! | per-frame slot   | staging slot | set serial (low, high)    | place in set   |
//! | placed entry     | entry number | generation, 0             | [`ENTRY_TAG`]  |
//! | fed-heap bytes   | byte length  | address (low, high)       | [`BYTES_TAG`]  |
//!
//! `check` hashes the record's own words with the four before it (low bit
//! forced to 1, so 0 means nothing is carried). Records are copied whole by
//! the title's fills, so a stale copy still checks out; the slot shape is
//! therefore also checked against the slot's current owner.

use std::hash::Hasher;
use std::sync::atomic::Ordering::Acquire;

use super::super::SlotRecord;
use super::hash::WordHasher;
use super::record_key;
use super::region::region;

/// Tag of the placed-entry shape; above any place in a set.
pub(super) const ENTRY_TAG: u32 = 0xFFFF_FE00;
/// Tag of the fed-heap-bytes shape.
pub(super) const BYTES_TAG: u32 = 0xFFFF_FD00;

/// A per-frame slot a record carries.
pub(super) struct Carried {
    /// Heap index of the slot.
    pub(super) index: u32,
    pub(super) slot: u32,
    pub(super) serial: u64,
    /// The view's place in its set.
    pub(super) set_place: u32,
}

/// Computes the 32-bit seal word for four payload words of record `r`.
#[inline(always)]
fn seal_check(r: &SlotRecord, a: u32, b: u32, c: u32, tag: u32) -> u32 {
    let mut hasher = WordHasher::default();
    hasher.write_u64(record_key(r.view_index, r.generation_word));
    hasher.write_u64(u64::from(a) | (u64::from(b) << 32));
    hasher.write_u64(u64::from(c) | (u64::from(tag) << 32));
    (hasher.finish() >> 32) as u32 | 1
}

/// The carried words for four payload words of record `r`.
#[inline(always)]
fn seal(r: &SlotRecord, a: u32, b: u32, c: u32, tag: u32) -> [u32; 5] {
    [a, b, c, tag, seal_check(r, a, b, c, tag)]
}

/// Whether the carried words of `r` hold a valid check (caller verified `check != 0`).
#[inline(always)]
fn sealed_nonzero(r: &SlotRecord, a: u32, b: u32, c: u32, tag: u32, check: u32) -> bool {
    seal_check(r, a, b, c, tag) == check
}

/// Words for a per-frame slot.
#[inline]
pub(super) fn carried_words(r: &SlotRecord, c: &Carried) -> [u32; 5] {
    seal(
        r,
        c.slot,
        c.serial as u32,
        (c.serial >> 32) as u32,
        c.set_place,
    )
}

/// Words for placed entry `number` at `generation`.
#[inline]
pub(super) fn entry_words(r: &SlotRecord, number: u32, generation: u32) -> [u32; 5] {
    seal(r, number, generation, 0, ENTRY_TAG)
}

/// Words for `len` bytes of the fed heap at `at` (`super::super::host::fed_bytes`).
#[inline]
pub(super) fn bytes_words(r: &SlotRecord, at: u64, len: u32) -> [u32; 5] {
    seal(r, len, at as u32, (at >> 32) as u32, BYTES_TAG)
}

/// The placed entry `r` carries, as (number, generation).
#[inline(always)]
pub(super) fn carried_entry(r: &SlotRecord) -> Option<(u32, u32)> {
    let [number, generation, high, tag, check] = r.carried_words;
    if check == 0 || tag != ENTRY_TAG || high != 0 {
        return None;
    }
    sealed_nonzero(r, number, generation, 0, ENTRY_TAG, check).then_some((number, generation))
}

/// The fed-heap bytes `r` carries, as (address, length). A list names them
/// by their place in the heap view (`crate::draw`,
/// `pegasus_shader::emit::BYTES_IN_HEAP`).
#[inline(always)]
pub(crate) fn fed_bytes_of(r: &SlotRecord) -> Option<(u64, u32)> {
    let [len, low, high, tag, check] = r.carried_words;
    if check == 0 || tag != BYTES_TAG || !sealed_nonzero(r, len, low, high, BYTES_TAG, check) {
        return None;
    }
    Some((u64::from(low) | (u64::from(high) << 32), len))
}

/// The per-frame slot `r` carries, if its set still owns that slot.
#[inline(always)]
pub(super) fn carried(r: &SlotRecord) -> Option<Carried> {
    let [slot, low, high, tag, check] = r.carried_words;
    if check == 0 || tag == ENTRY_TAG || tag == BYTES_TAG {
        return None;
    }
    let owned_by = u64::from(low) | (u64::from(high) << 32);
    if owned_by == 0 || !sealed_nonzero(r, slot, low, high, tag, check) {
        return None;
    }
    let region = region()?;
    let index = region.base.checked_add(slot)?;
    let owner = region.owner.get(slot as usize)?;
    (owner.load(Acquire) == owned_by).then_some(Carried {
        index,
        slot,
        serial: owned_by,
        set_place: tag,
    })
}

/// Diagnostics: whether heap index `index` is a staging slot whose set has
/// ended but whose view still waits for the lists that may name it.
#[cfg(feature = "diagnostics")]
pub(crate) fn waits_after_set(index: u32) -> bool {
    let Some(region) = region() else { return false };
    let Some(slot) = index.checked_sub(region.base).map(|s| s as usize) else {
        return false;
    };
    if slot >= region.owner.len() {
        return false;
    }
    region.owner[slot].load(Acquire) == 0 && !region.framed[slot].load(Acquire).is_null()
}
