//! Handle values and the table that maps them to their state.
//!
//! A handle is bit 62, a 16-bit age in bits 24..40 and a 24-bit slot number
//! in bits 0..24; nothing else is set. Descriptor records keep the low 40
//! bits in the place where a placed view keeps its address. A slot freed by
//! a release goes to the back of the reuse queue and its age moves on, never
//! to 0, so a stale handle finds a different age and age 0 never matches.

use std::collections::VecDeque;

use super::report::Doubt;

/// Set in every handle, and in no address the title uses.
pub const HANDLE: u64 = 0x4000_0000_0000_0000;

/// Whether `word`, taken from a texture's memory field, has the handle bit
/// (whether or not this layer made it).
pub const fn is_handle(word: u64) -> bool {
    word & HANDLE == HANDLE
}

const SLOT_BITS: u32 = 24;
const AGE_BITS: u32 = 16;
const SLOT_MASK: u64 = (1 << SLOT_BITS) - 1;
/// The handle bits a descriptor record keeps (`crate::descriptor`).
pub(crate) const RECORD_BITS: u32 = SLOT_BITS + AGE_BITS;
const KEPT_MASK: u64 = (1 << RECORD_BITS) - 1;

pub(super) fn compose(slot: u32, age: u16) -> u64 {
    (u64::from(age) << SLOT_BITS) | u64::from(slot) | HANDLE
}

/// Slot and age, when `word` is shaped like a handle.
pub(super) fn split(word: u64) -> Option<(u32, u16)> {
    let stray = word & !(HANDLE | KEPT_MASK);
    if !is_handle(word) || stray != 0 {
        return None;
    }
    let slot = (word & SLOT_MASK) as u32;
    let age = ((word & KEPT_MASK) >> SLOT_BITS) as u16;
    Some((slot, age))
}

/// What a view's descriptor record keeps of `word`. Anything not shaped
/// like a handle keeps only its slot bits, i.e. age 0, which never matches.
pub(crate) fn to_record(word: u64) -> u64 {
    if split(word).is_some() {
        word & KEPT_MASK
    } else {
        word & SLOT_MASK
    }
}

/// The handle a descriptor record's bits stand for.
pub(crate) fn from_record(kept: u64) -> u64 {
    (kept & KEPT_MASK) | HANDLE
}

struct Cell<T> {
    age: u16,
    item: Option<T>,
}

/// Live handles' state by slot.
pub(super) struct Table<T> {
    cells: Vec<Cell<T>>,
    reuse: VecDeque<u32>,
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Table {
            cells: Vec::new(),
            reuse: VecDeque::new(),
        }
    }
}

impl<T> Table<T> {
    /// Gives `item` a handle; hands it back when all 2^24 slots are taken.
    pub(super) fn admit(&mut self, item: T) -> Result<u64, T> {
        let fresh = self.cells.len() as u32;
        let slot = match self.reuse.pop_front() {
            Some(reused) => reused,
            None if fresh < 1 << SLOT_BITS => {
                self.cells.push(Cell { age: 1, item: None });
                fresh
            }
            None => return Err(item),
        };
        let cell = &mut self.cells[slot as usize];
        cell.item = Some(item);
        Ok(compose(slot, cell.age))
    }

    /// The state behind `word`: [`Doubt::Unknown`] for a value no handle of
    /// this table can be, [`Doubt::Stale`] for one already released.
    pub(super) fn get(&mut self, word: u64) -> Result<&mut T, Doubt> {
        let Some((slot, age)) = split(word) else {
            return Err(Doubt::Unknown);
        };
        let Some(cell) = self.cells.get_mut(slot as usize) else {
            return Err(Doubt::Unknown);
        };
        match age {
            0 => Err(Doubt::Unknown),
            a if a != cell.age => Err(Doubt::Stale),
            _ => cell.item.as_mut().ok_or(Doubt::Stale),
        }
    }

    /// Immutable lookup behind `word` without taking `&mut self`.
    pub(super) fn get_ref(&self, word: u64) -> Result<&T, Doubt> {
        let Some((slot, age)) = split(word) else {
            return Err(Doubt::Unknown);
        };
        let Some(cell) = self.cells.get(slot as usize) else {
            return Err(Doubt::Unknown);
        };
        match age {
            0 => Err(Doubt::Unknown),
            a if a != cell.age => Err(Doubt::Stale),
            _ => cell.item.as_ref().ok_or(Doubt::Stale),
        }
    }

    /// Frees the slot of `word` for reuse, its age moved on.
    pub(super) fn evict(&mut self, word: u64) {
        let Some((slot, _)) = split(word) else { return };
        if let Some(cell) = self.cells.get_mut(slot as usize) {
            cell.item = None;
            cell.age = match cell.age.wrapping_add(1) {
                0 => 1,
                next => next,
            };
            self.reuse.push_back(slot);
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn live(&self) -> usize {
        self.cells.iter().filter(|c| c.item.is_some()).count()
    }

    #[cfg(test)]
    pub(super) fn age_mut(&mut self, slot: u32) -> &mut u16 {
        &mut self.cells[slot as usize].age
    }
}
