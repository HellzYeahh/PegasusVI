//! Diagnostics: which unordered access views each host list has bound, so
//! that `crate::barriers` can count the commands nothing on the host orders
//! after a store, and judge each indirect execution of the title's record
//! by the binds before it.

use pegasus_shader::{ResourceType, RootType};

use super::State;
use crate::{barriers::IndirectOrder, descriptor::View, host::HostList, object::This};

/// The memory one unordered access view reaches: title bytes `[from, to)`,
/// or a texture, named by the title's resource (a placed one by the address
/// of its memory).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Reach {
    Bytes { from: u64, to: u64 },
    Texture { resource: usize },
}

impl Reach {
    /// `len` bytes from `at`, one byte at least, cut at the top of memory.
    fn run(at: u64, len: u64) -> Reach {
        Reach::Bytes {
            from: at,
            to: at.saturating_add(len.max(1)),
        }
    }

    /// A root view at `address`: the bytes its setter stored the size of,
    /// four when it stored none or less.
    pub(super) fn of_root(address: u64, size: u64) -> Reach {
        Reach::Bytes {
            from: address,
            to: address.saturating_add(size.max(4)),
        }
    }

    /// The view `shown` in a table: a buffer view by the bytes it views, a
    /// whole buffer by its bytes, anything else of unordered access by its
    /// resource. None for views not of unordered access.
    pub(super) fn of_table_view(shown: &View) -> Option<Reach> {
        if let Some((at, len)) = crate::descriptor::host::buffer_range(shown) {
            return Some(Reach::run(at, len));
        }
        match *shown {
            View::Unordered(resource, _, described) => {
                let whole =
                    crate::resource::buffer_bytes(resource as This).filter(|_| described.is_none());
                Some(whole.map_or(Reach::Texture { resource }, |(base, size)| {
                    Reach::run(base as u64, size)
                }))
            }
            View::Placed(true, _, ref words) => {
                let resource = super::report::wide(words, 10) as usize;
                Some(Reach::Texture { resource })
            }
            _ => None,
        }
    }

    /// Whether the two share memory (a texture and bytes never do).
    pub(super) fn overlaps(self, with: Reach) -> bool {
        use Reach::{Bytes, Texture};
        match (self, with) {
            (
                Bytes { from, to },
                Bytes {
                    from: start,
                    to: end,
                },
            ) => from < end && start < to,
            (Texture { resource }, Texture { resource: same }) => resource == same,
            _ => false,
        }
    }
}

/// A reach bound earlier in the host list: the count of the title's
/// barriers ordering execute-indirect at its last bind, and the count of
/// barrier calls of any kind at its last bind by a command that may store
/// (`crate::barriers::epochs`).
struct Earlier {
    memory: Reach,
    ordered_at: u64,
    stored_at: Option<u64>,
}

/// What [`UavLog::judge`] finds of one command.
pub(super) struct Verdict {
    /// For an indirect execution of the title's record: how its record was
    /// bound, and whether it is the first indirect execution in its list.
    pub(super) execution: Option<(IndirectOrder, bool)>,
    /// One of its views shares memory with a view a command that may store
    /// bound with no barrier call since.
    pub(super) unordered: bool,
}

/// The unordered access views bound so far in one host list (its number,
/// [`HostList::id`]).
#[derive(Default)]
pub(super) struct UavLog {
    host_list: u64,
    earlier: Vec<Earlier>,
    /// An indirect execution of the title's record was judged in the list.
    indirect_seen: bool,
    /// The reaches of the command being judged.
    pub(super) current: Vec<Reach>,
}

impl crate::host::ClearKeepingRoom for UavLog {
    fn clear_keeping_room(&mut self) {
        self.host_list = 0;
        self.earlier.clear_keeping_room();
        self.indirect_seen = false;
        self.current.clear_keeping_room();
    }
}

impl UavLog {
    /// Starts on a command recorded into host list `host_list`. Another
    /// list than the last starts with nothing bound.
    pub(super) fn begin(&mut self, host_list: u64) {
        if self.host_list != host_list {
            self.host_list = host_list;
            self.earlier.clear();
            self.indirect_seen = false;
        }
        self.current.clear();
    }

    /// Judges the command whose reaches are in [`UavLog::current`] against
    /// the binds before it, then counts its own binds: at `calls_so_far`
    /// barrier calls and `ordered_so_far` ordering barriers, storing if
    /// `stores`.
    /// `indirect`: for an indirect execution of the title's record, `None`
    /// when clamped, else the record's address and length.
    pub(super) fn judge(
        &mut self,
        calls_so_far: u64,
        ordered_so_far: u64,
        stores: bool,
        indirect: Option<Option<(u64, u64)>>,
    ) -> Verdict {
        let execution = indirect.map(|record| {
            let first = !self.indirect_seen;
            self.indirect_seen = true;
            (self.record_bound(record, ordered_so_far), first)
        });
        let stored_since = |memory: Reach| {
            self.earlier
                .iter()
                .any(|bind| bind.stored_at == Some(calls_so_far) && bind.memory.overlaps(memory))
        };
        let unordered = self.current.iter().any(|&memory| stored_since(memory));
        let stored_at = stores.then_some(calls_so_far);
        for &memory in &self.current {
            Self::bind(&mut self.earlier, memory, ordered_so_far, stored_at);
        }
        Verdict {
            execution,
            unordered,
        }
    }

    /// How an indirect execution's record was bound in the list, by the
    /// latest bind of any reach it shares memory with.
    fn record_bound(&self, record: Option<(u64, u64)>, ordered_so_far: u64) -> IndirectOrder {
        let Some((at, len)) = record else {
            return IndirectOrder::ReadByClamp;
        };
        let held_in = Reach::run(at, len);
        let mut latest = None;
        for bind in self
            .earlier
            .iter()
            .filter(|bind| bind.memory.overlaps(held_in))
        {
            latest = latest.max(Some(bind.ordered_at));
        }
        latest.map_or(IndirectOrder::BoundNowhere, |bound_at| {
            IndirectOrder::BoundEarlier(bound_at < ordered_so_far)
        })
    }

    /// Counts a bind of `memory`; a command that cannot store leaves an
    /// earlier store standing.
    fn bind(earlier: &mut Vec<Earlier>, memory: Reach, ordered_at: u64, stored_at: Option<u64>) {
        let Some(again) = earlier.iter_mut().find(|bind| bind.memory == memory) else {
            earlier.push(Earlier {
                memory,
                ordered_at,
                stored_at,
            });
            return;
        };
        again.ordered_at = ordered_at;
        if stored_at.is_some() {
            again.stored_at = stored_at;
        }
    }

    /// How many reaches the list has bound.
    #[cfg(test)]
    pub(super) fn bound(&self) -> usize {
        self.earlier.len()
    }
}

impl State {
    /// A draw, dispatch or indirect execution was recorded into `list`
    /// (`compute`: with the compute arguments). Its unordered access views
    /// ([`State::uav_reaches`]) are judged against those bound earlier in
    /// the list, and the outcome counted (`crate::barriers`):
    /// - `indirect`, an indirect execution of the title's record (`None`
    ///   when clamped, else the record's range): whether a view bound
    ///   earlier in the list holds the record, and if so whether a title
    ///   barrier ordering execute-indirect stands after its last bind.
    /// - Whether a command that may store bound one of its views earlier in
    ///   the list with no barrier call since: nothing on the host orders
    ///   the two. Texture transitions the layer records at binds are not
    ///   barrier calls here, so this is an upper bound.
    pub(super) fn track_uavs(
        &mut self,
        list: &HostList,
        compute: bool,
        indirect: Option<Option<(u64, u64)>>,
    ) {
        let (calls_so_far, ordered_so_far) = crate::barriers::epochs(list);
        let mut log = std::mem::take(&mut self.uav_log);
        log.begin(list.id());
        let stores = self.uav_reaches(compute, &mut log.current);
        let verdict = log.judge(calls_so_far, ordered_so_far, stores, indirect);
        self.uav_log = log;
        if let Some((execution, first)) = verdict.execution {
            crate::barriers::execution(execution, first);
        }
        let by_indirect = indirect.is_some();
        if verdict.unordered {
            crate::barriers::unordered(by_indirect);
        }
    }

    /// The reaches of the unordered access views the bound pipeline's
    /// stages name, added to `into`: root views by the title's address and
    /// the size their setter stored, and the first view of each table entry
    /// a program reads as unordered access. The layer's own slots and views
    /// a program picks from the heap by an index it computes are not seen.
    /// Whether any stage may store.
    pub(super) fn uav_reaches(&self, compute: bool, into: &mut Vec<Reach>) -> bool {
        let Some(pipeline) = self.bound_pipeline() else {
            return false;
        };
        let mut may_store = false;
        for stage in &pipeline.stages {
            let code = stage.translated();
            may_store |= code.writes || code.writes_images;
            for &(slot, _) in stage
                .root_uavs
                .iter()
                .filter(|(slot, _)| *slot < pegasus_shader::emit::sites::SLOT_RTAS)
            {
                if let Some((address, size)) = self.root_view(compute, slot) {
                    into.push(Reach::of_root(address, size));
                }
            }
            let written = code
                .used
                .iter()
                .filter(|used| used.root == RootType::Table && used.kind == ResourceType::Uav);
            for used in written {
                let shown = self
                    .table_bound(compute, used.slot)
                    .and_then(|table| super::report::entry(table, used.table_offset_dwords));
                into.extend(shown.as_ref().and_then(Reach::of_table_view));
            }
        }
        may_store
    }
}
