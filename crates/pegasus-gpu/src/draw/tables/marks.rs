//! Which staged slots (`crate::descriptor::stage::numbered`) a state's lists
//! named in the host list, and which of them were made ready so a later use
//! in the same host list needs no work.
//!
//! A named slot shows the same view of the same copy while the state stays
//! live, so the named marks last until the state is made live again. The
//! ready marks are per host list and lapse on their own events:
//! - buffer views (read, write): when the list's refreshes are emptied
//!   (`HostList::refresh_epoch_key`);
//! - texture views: when a texture of the list starts being written
//!   (`HostList::texture_write_turns`);
//! - a buffer object's copy: when a write lock on any object opens
//!   (`crate::bufobj::lock_epoch`), checked once at the start of a bind;
//! - a copy whose card buffer is the layer's: never, the list holds it.

use pegasus_shader::ResourceType;

use super::{Epochs, Keeps};
use crate::host::HostList;

/// A growable bit set that remembers which of its words are non-zero, so
/// emptying it touches only those.
#[derive(Default)]
pub(in crate::draw) struct Bits {
    pub(in crate::draw) words: Vec<u64>,
    /// Indices of the words set since the last clear.
    pub(in crate::draw) set: Vec<u32>,
}

impl Bits {
    #[inline(always)]
    pub(in crate::draw) fn test(&self, slot: usize) -> bool {
        match self.words.get(slot >> 6) {
            Some(word) => word >> (slot & 63) & 1 == 1,
            None => false,
        }
    }

    pub(in crate::draw) fn set(&mut self, slot: usize) {
        let i = slot >> 6;
        if self.words.len() <= i {
            self.words.resize(i + 1, 0);
        }
        let word = &mut self.words[i];
        if *word == 0 {
            self.set.push(i as u32);
        }
        *word |= 1 << (slot & 63);
    }

    pub(in crate::draw) fn clear(&mut self) {
        let words = &mut self.words;
        self.set.drain(..).for_each(|i| words[i as usize] = 0);
    }
}

/// What a view made readable needs at a later use in the same host list
/// (the answer of `readable`):
/// - `UntilRefresh`: nothing for a read until the refreshes are emptied;
/// - `AnyUntilRefresh`: nothing for any use until then (a view of nothing);
/// - `Kept`: nothing while the list stands, for a read, or for any use when
///   `for_writes` (the fed heap's copy, whose shader writes stay);
/// - `Object`: nothing for a read until a buffer object's write lock opens;
/// - `UntilTextureWrite`: nothing for a read until a texture of the list is written.
#[derive(Clone, Copy, Debug)]
pub(in crate::draw) enum Ready {
    UntilRefresh,
    AnyUntilRefresh,
    Kept { for_writes: bool },
    Object,
    UntilTextureWrite,
}

impl Ready {
    pub(in crate::draw) fn keeps(self) -> Keeps {
        match self {
            Ready::Kept { .. } => Keeps::WithList,
            Ready::Object => Keeps::UntilOpen,
            Ready::UntilRefresh | Ready::AnyUntilRefresh | Ready::UntilTextureWrite => {
                Keeps::Epochs
            }
        }
    }
}

/// The staged-slot marks of one state ([module docs](self)).
#[derive(Default)]
pub(in crate::draw) struct SlotMarks {
    /// What the marks stand under: the live serial, the host list, its
    /// refresh epoch and texture-write count as last seen.
    live_serial: u64,
    host_list: u64,
    refresh_seen: u64,
    writes_seen: u64,
    /// `crate::bufobj::lock_epoch` as last seen.
    pub(in crate::draw) opens_seen: u64,
    pub(in crate::draw) listed: Bits,
    /// Buffer views ready to read and ready to write; texture views ready
    /// to read.
    buf_read: Bits,
    buf_write: Bits,
    tex_read: Bits,
    /// Buffer views of a copy the host list holds: ready to read, and ready
    /// for any use.
    held_read: Bits,
    held_write: Bits,
    /// Buffer views of a buffer object's copy ready to read.
    obj_read: Bits,
    /// How often each group of ready marks was emptied: the lists keep
    /// these to know when their readable work lapsed ([`Epochs`]).
    emptied: Epochs,
}

impl SlotMarks {
    /// Back to no list and no live serial: every mark goes.
    pub(in crate::draw) fn restart(&mut self) {
        (self.live_serial, self.host_list) = (0, 0);
        (self.refresh_seen, self.writes_seen) = (0, 0);
        self.listed.clear();
        self.empty_ready();
    }

    /// Every ready mark goes (another host list or another live serial).
    fn empty_ready(&mut self) {
        for bits in [
            &mut self.buf_read,
            &mut self.buf_write,
            &mut self.tex_read,
            &mut self.held_read,
            &mut self.held_write,
            &mut self.obj_read,
        ] {
            bits.clear();
        }
        self.emptied.buffers += 1;
        self.emptied.textures += 1;
        self.emptied.objects += 1;
    }

    /// At the start of a bind of `list`'s tables, the state live as `live`.
    #[inline(always)]
    pub(in crate::draw) fn begin(&mut self, list: &HostList, live: u64) {
        if self.live_serial != live {
            self.restart();
            self.live_serial = live;
        }
        let now_list = list.id();
        if self.host_list != now_list {
            self.host_list = now_list;
            self.empty_ready();
            self.refresh_seen = list.refresh_epoch_key().1;
            self.writes_seen = list.texture_write_turns();
        }
    }

    /// Brings every group of marks up to date and returns the counters
    /// a list's words stand under, with `moved_now` from staging. The buffer
    /// objects' check happens only here, before a bind's first entry: an
    /// ask of an object's copy at that bind saw every lock it counts.
    pub(in crate::draw) fn epochs(&mut self, list: &HostList, moved_now: u64) -> Epochs {
        self.sync_refresh(list);
        self.sync_textures(list);
        let opens_now = crate::bufobj::lock_epoch();
        if self.opens_seen != opens_now {
            self.opens_seen = opens_now;
            self.obj_read.clear();
            self.emptied.objects += 1;
        }
        Epochs {
            moved: moved_now,
            ..self.emptied
        }
    }

    /// Whether staged slot `slot` is ready, with nothing to do, for a use of
    /// `use_kind` in `list` (`texture`: it views a texture), and for how long.
    #[inline(always)]
    pub(in crate::draw) fn ready(
        &mut self,
        list: &HostList,
        slot: usize,
        use_kind: ResourceType,
        texture: bool,
    ) -> Option<Keeps> {
        if texture {
            if use_kind != ResourceType::Srv {
                return None;
            }
            self.sync_textures(list);
            return self.tex_read.test(slot).then_some(Keeps::Epochs);
        }
        let (held, plain) = if use_kind == ResourceType::Uav {
            (&self.held_write, false)
        } else {
            (&self.held_read, true)
        };
        if held.test(slot) {
            return Some(Keeps::WithList);
        }
        if plain && self.obj_read.test(slot) {
            return Some(Keeps::UntilOpen);
        }
        self.sync_refresh(list);
        let marks = if plain {
            &self.buf_read
        } else {
            &self.buf_write
        };
        marks.test(slot).then_some(Keeps::Epochs)
    }

    /// Staged slot `slot` was made ready in `list`, as `ready` says.
    pub(in crate::draw) fn made_ready(&mut self, list: &HostList, slot: usize, ready: Ready) {
        match ready {
            Ready::Kept { for_writes } => {
                self.held_read.set(slot);
                if for_writes {
                    self.held_write.set(slot);
                }
            }
            Ready::Object => self.obj_read.set(slot),
            Ready::UntilTextureWrite => {
                self.sync_textures(list);
                self.tex_read.set(slot);
            }
            Ready::UntilRefresh => {
                self.sync_refresh(list);
                self.buf_read.set(slot);
            }
            Ready::AnyUntilRefresh => {
                self.sync_refresh(list);
                self.buf_read.set(slot);
                // A view of nothing counts as a texture view too.
                self.sync_textures(list);
                self.buf_write.set(slot);
                self.tex_read.set(slot);
            }
        }
    }

    #[inline(always)]
    pub(in crate::draw) fn sync_refresh(&mut self, list: &HostList) {
        let refresh = list.refresh_epoch_key().1;
        if refresh == self.refresh_seen {
            return;
        }
        self.refresh_seen = refresh;
        self.buf_read.clear();
        self.buf_write.clear();
        self.emptied.buffers += 1;
    }

    #[inline(always)]
    pub(in crate::draw) fn sync_textures(&mut self, list: &HostList) {
        let written = list.texture_write_turns();
        if written == self.writes_seen {
            return;
        }
        self.writes_seen = written;
        self.tex_read.clear();
        self.emptied.textures += 1;
    }
}

/// How a staged entry's slot was found, for the report's counts in
/// diagnostics builds: from the kept views' table, carried by its record,
/// by a fallback, made now; and whether the list saw the slot first now or
/// before.
#[derive(Clone, Copy)]
pub(in crate::draw) enum Sight {
    Table,
    ByRecord,
    ByFallback,
    MadeNow,
    First,
    SeenAgain,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
#[inline(always)]
pub(in crate::draw) fn sighted(how: Sight) {
    #[cfg(feature = "diagnostics")]
    {
        use crate::descriptor::host::drawstat as ds;
        ds::add(ds::SIGHTS + how as usize, 1);
    }
}
