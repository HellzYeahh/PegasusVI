//! Bringing a table's list up to date for a bind, in phases:
//! 1. [`State::rebuild`] where the list does not stand (tl from scratch,
//!    or from the list of the fill before at the same root slot);
//! 2. [`State::retake`] where a staged slot may have moved since its words
//!    were found;
//! 3. [`State::lapse`] where only the counters the readable work stood under
//!    moved;
//! 4. [`State::pay_owed`] for whatever readable work is owed by the entries
//!    the stage reads.

use super::constants::{bytes_word, entries_in};
use super::entries::Ask;
use super::{Bind, Epochs, Home, StageReads, TableList, Walk, WordKind, bit, mark};
use crate::draw::State;
use crate::host::HostList;
use crate::tablefill::{self, TableSource, Tally, add as tally};

/// Reads the 32-byte records of a table's entries.
struct Records {
    table: u64,
    /// Entries at or past this have no record (past the heap's end).
    in_heap: u32,
    /// A transient table is filled whole by this thread right before its
    /// bind and never written after (`tablefill.rs`): one plain load per
    /// record suffices, with no seqlock.
    transient: bool,
}

impl Records {
    fn handle(&self, pos: u32) -> u64 {
        self.table + 32 * u64::from(pos)
    }

    #[inline]
    fn read(&self, pos: u32) -> Option<[u32; 8]> {
        if pos >= self.in_heap {
            return None;
        }
        let handle = self.handle(pos);
        Some(if self.transient {
            // SAFETY: `pos < in_heap`: a 32-byte slot inside the view heap.
            unsafe { (handle as *const [u32; 8]).read_unaligned() }
        } else {
            crate::descriptor::read_record::<8>(handle)
        })
    }

    /// The record of entry `ix` at slot `pos` as a standing list knows it: a
    /// transient table's from the list's own copy, else read again.
    #[inline]
    fn known(&self, list: &TableList, ix: usize, pos: u32) -> Option<[u32; 8]> {
        if list.layout == 0 {
            self.read(pos)
        } else if mark::recorded(list.entries[ix]) {
            Some(list.records[ix])
        } else {
            None
        }
    }
}

impl State {
    /// Makes `tl` the list of the view table at `table` (descriptor
    /// `first` of the heap) as `described` lays it out, for a bind whose
    /// stage reads `reads`, under the bind's counters. See the phases in
    /// the module docs. None, with the list left unmade, when the
    /// description gives no layout, a single slot is needed and none is
    /// free, or there is no scratch memory.
    pub(super) fn fit_list(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        (table, first, described, writes): (u64, u32, TableSource, u64),
        reads: StageReads<'_>,
        tl: &mut TableList,
    ) -> Option<()> {
        let home = Home {
            part: self.cuts,
            list: list.id(),
            live: self.staged_hold.number(),
            heap: bind.heap_id,
            writes,
        };
        let valid = !matches!(described, TableSource::Unknown) && tl.reusable() && tl.home == home;
        let records = Records {
            table,
            in_heap: entries_in(bind.heap, table),
            transient: matches!(described, TableSource::Filled(_)),
        };
        if !valid {
            let kept_n = self.rebuild(list, bind, &records, (first, described), home, reads, tl)?;
            if !kept_n {
                return Some(());
            }
        }
        if tl.epochs.moved != bind.now.moved {
            return self.retake(list, bind, &records, first, reads, tl);
        }
        if tl.epochs != bind.now {
            lapse(tl, &bind.now);
        }
        if tl.owed == 0 {
            tl.found.clear();
            if valid {
                tally(Tally::StandingClean, 1);
                tally(Tally::StandingUnread, 1);
            }
            return Some(());
        }
        let done_n = self.pay_owed(list, &records, reads, tl, bind.host.native_map());
        tl.found.clear();
        if valid {
            if done_n == 0 {
                tally(Tally::StandingClean, 1);
            } else {
                tally(Tally::MadeReadable, 1);
                tally(Tally::MadeReadableEntries, done_n);
            }
        }
        Some(())
    }

    /// Builds the list anew. Where the list of the fill before at this root
    /// slot would still stand but for the new fill (same place, same layout
    /// by pointer and header, no staged slot moved), it is tl from that
    /// list: an entry whose record is byte for byte the one its word came
    /// from keeps its word and marks if the word is shared, a byte place,
    /// or constants the card reads in place; a list-owned single slot is
    /// taken again for the same record. Returns whether the list was tl
    /// so (its kept_n entries' owed work is then done like a standing
    /// list's).
    #[allow(clippy::too_many_arguments)]
    fn rebuild(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        records: &Records,
        (first, described): (u32, TableSource),
        home: Home,
        reads: StageReads<'_>,
        tl: &mut TableList,
    ) -> Option<bool> {
        let layout = if let TableSource::Filled(at) = described {
            at
        } else {
            0
        };
        let layout_hdr = if layout == 0 {
            0
        } else {
            tablefill::layout_header(layout)
        };
        let (was_made, had_prior) = tl.take_carry();
        let prev_epoch = tl.native_epoch.take();
        let prev_table_addr = tl.native_table_addr;
        let prev_source = tl.native_source;

        let transient_carry = had_prior
            && layout > 0
            && (tl.layout, tl.layout_hdr) == (layout, layout_hdr)
            && tl.home.same_place(&home)
            && tl.epochs.moved == bind.now.moved;
        // Stage 43B: persistent global tables share an immutable layout for the run; when
        // `CopyDescriptorsSimple` mutates a subset of slots, carry over entries in all
        // unchanged 64-slot blocks in O(1) without re-reading 32-byte records.
        let global_carry = crate::native_desc::enabled()
            && was_made
            && matches!(described, TableSource::Global(_))
            && prev_source == described
            && prev_table_addr == records.table
            && prev_epoch.is_some()
            && !tl.entries.is_empty()
            && tl.home.same_place(&home)
            && tl.epochs.moved == bind.now.moved;
        let carry_over = transient_carry || global_carry;

        let native_map = if crate::native_desc::enabled() {
            bind.host.native_map()
        } else {
            None
        };
        std::mem::swap(&mut tl.bytes, &mut tl.before_bytes);
        tl.bytes.clear();
        let count = if carry_over {
            tl.count
        } else {
            tl.entries.clear();
            let count = match described {
                TableSource::Unknown => entries_from_reads(reads, records, &mut tl.entries)?,
                _ => tablefill::entries(described, &mut tl.entries)?,
            };
            let null = bind.host.null_slot();
            tl.words.clear();
            tl.words.resize(count.max(1) as usize, null);
            tl.at.clear();
            tl.at.resize(tl.words.len(), 0);
            tl.records.clear();
            tl.records.resize(tl.entries.len(), [0; 8]);
            count
        };
        // Snapshot 64-slot block epochs strictly BEFORE reading any 32-byte records.
        let fresh_epoch = native_map
            .and_then(|map| crate::native_desc::NativeTableEpochStamp::capture(map, first, count));
        let epoch_check = if carry_over && prev_table_addr == records.table {
            prev_epoch
                .as_ref()
                .zip(fresh_epoch.as_ref())
                .map(|(prior, fresh)| prior.compare_snapshot(fresh))
        } else {
            None
        };
        // Work that lasted only until a counter that moved is owed again by
        // a kept_n entry, as by a standing list's.
        let (emptied, opened) = tl.epochs.lapsed(&bind.now);
        let mut rewritten = !carry_over;
        let mut kept_n = 0u64;
        let mut elided_rechecks = 0u64;
        let mut byte_at = 0;
        let mut owed_count = 0u32;
        let words_bitmap_len = tl.words.len().div_ceil(64);
        tl.found.clear();
        for ix in 0..tl.entries.len() {
            let m = tl.entries[ix];
            let pos = mark::slot(m);
            let block_unchanged = carry_over
                && mark::recorded(m)
                && pos < records.in_heap
                && epoch_check
                    .as_ref()
                    .is_some_and(|chk| chk.is_slot_unchanged(first.saturating_add(pos)));
            let (raw, same) = if block_unchanged {
                if crate::native_desc::strict_mode() {
                    let live_raw = records.read(pos);
                    let matches = live_raw.as_ref().is_some_and(|now| {
                        crate::pegasus_record::eq_record32(now, &tl.records[ix])
                    });
                    if !matches {
                        crate::native_desc::report_strict_violation(
                            true,
                            "native_desc::tables::rebuild",
                            format!(
                                "block epoch unchanged for abs_slot={} (table={:#x}, pos={pos}) but live record differed from cached record",
                                first.saturating_add(pos),
                                records.table,
                            ),
                        );
                    }
                    (live_raw, matches)
                } else {
                    elided_rechecks += 1;
                    (Some(tl.records[ix]), true)
                }
            } else {
                let raw = records.read(pos);
                let same = carry_over
                    && mark::recorded(m)
                    && raw.as_ref().is_some_and(|now| {
                        crate::pegasus_record::eq_record32(now, &tl.records[ix])
                    });
                (raw, same)
            };
            let byte_place = carry_over && tl.before_bytes.get(byte_at) == Some(&pos);
            if byte_place {
                byte_at += 1;
            }
            // The slot's present word is loaded only where a test needs it:
            // a shared-slot entry carries without reading it.
            let mut present = None;
            if same {
                let kind = mark::kind(m);
                let carries = match kind {
                    WordKind::Shared => true,
                    WordKind::BytePlace => {
                        byte_place
                            || tl.words[pos as usize] & pegasus_shader::emit::CONSTANTS_IN_HEAP != 0
                    }
                    WordKind::OwnView | WordKind::NullOwn => false,
                };
                if carries {
                    #[cfg(feature = "diagnostics")]
                    {
                        let title = (pos < records.in_heap).then_some(first + pos);
                        let word = tl.words[pos as usize];
                        self.check_carried(
                            list,
                            bind,
                            title,
                            records.handle(pos),
                            m,
                            word,
                            byte_place,
                        );
                    }
                    let next_m = if emptied || opened {
                        let updated = mark::after_move(m, emptied, opened);
                        tl.entries[ix] = updated;
                        updated
                    } else {
                        m
                    };
                    if mark::owed(next_m) {
                        if owed_count == 0 {
                            tl.owing.clear();
                            tl.owing.resize(words_bitmap_len, 0);
                        }
                        tl.owing[pos as usize >> 6] |= 1u64 << (pos & 63);
                        owed_count += 1;
                    }
                    if byte_place {
                        tl.bytes.push(pos);
                    }
                    kept_n += 1;
                    continue;
                }
                // A list-owned single slot is taken again for the same
                // record; a constant view's bytes are found anew.
                if kind != WordKind::BytePlace {
                    present = Some((kind, tl.words[pos as usize]));
                }
            }
            if carry_over {
                if tl.found.is_empty() {
                    tl.found.resize(words_bitmap_len, 0);
                }
                tl.found[pos as usize >> 6] |= 1u64 << (pos & 63);
            }
            let record = raw.and_then(crate::descriptor::record_from_words);
            let walk = match record.as_ref().and_then(|r| bytes_word(list, bind.host, r)) {
                Some(place_word) => {
                    tl.bytes.push(pos);
                    Walk::place(place_word)
                }
                None => {
                    let ask = Ask {
                        host: bind.host,
                        heap_id: bind.heap_id,
                        staged: bind.staged,
                        class: mark::class(m),
                        read: reads.has(pos),
                        kept: present,
                    };
                    self.entry_word(list, raw, record, &ask, &mut tl.has_snapshot)?
                }
            };
            rewritten |= walk.slot_word != tl.words[pos as usize];
            tl.words[pos as usize] = walk.slot_word;
            if !carry_over {
                tl.at[pos as usize] = ix as u16 + 1;
            }
            if let Some(raw) = raw {
                tl.records[ix] = raw;
            }
            let stamped = mark::stamp(m, walk.kind, walk.owed, walk.keeps, raw.is_some());
            tl.entries[ix] = stamped;
            if walk.owed {
                if owed_count == 0 {
                    tl.owing.clear();
                    tl.owing.resize(words_bitmap_len, 0);
                }
                tl.owing[pos as usize >> 6] |= 1u64 << (pos & 63);
                owed_count += 1;
            }
        }
        if owed_count == 0 {
            tl.owing.clear();
        }
        tl.owed = owed_count;
        if rewritten {
            (tl.chunk, tl.offset) = self.put(list, bind.heap_id, bind.host, &tl.words)?;
        }
        if epoch_check.is_some() {
            if elided_rechecks != 0 {
                crate::native_desc::note_table_epoch_hit(elided_rechecks);
            } else {
                crate::native_desc::note_table_epoch_miss();
            }
        }
        tl.home = home;
        tl.epochs = bind.now;
        tl.count = count;
        tl.layout = layout;
        tl.layout_hdr = layout_hdr;
        tl.native_table_addr = records.table;
        tl.native_source = described;
        tl.native_epoch = fresh_epoch;
        tl.made = true;
        let persistent = matches!(described, TableSource::Global(_));
        tally(
            if persistent {
                Tally::ListsFromGlobals
            } else {
                Tally::ListsFromFills
            },
            1,
        );
        tally(Tally::ListEntries, tl.entries.len() as u64);
        tally(Tally::ByteEntries, tl.bytes.len() as u64);
        if carry_over {
            tally(Tally::CarriedLists, 1);
            tally(Tally::CarriedEntries, kept_n);
            tally(Tally::CarriedInPlace, u64::from(!rewritten));
        }
        Some(carry_over)
    }

    /// A staged slot may have moved since the words were found: every entry
    /// but the byte places (which stay for the run) is walked again, and
    /// the words are written anew if any rewritten, since draws recorded
    /// before read the list where it lies. No owed work is done here.
    fn retake(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        records: &Records,
        first: u32,
        reads: StageReads<'_>,
        tl: &mut TableList,
    ) -> Option<()> {
        tally(Tally::TakenAgain, 1);
        let retake_epoch_check = if crate::native_desc::enabled()
            && tl.layout == 0
            && tl.native_table_addr == records.table
        {
            tl.native_epoch
                .as_ref()
                .zip(bind.host.native_map())
                .map(|(stamp, map)| stamp.evaluate_blocks(map))
        } else {
            None
        };
        let mut elided_rechecks = 0u64;
        let mut rewritten = false;
        for ix in 0..tl.entries.len() {
            let m = tl.entries[ix];
            let pos = mark::slot(m);
            if tl.bytes.contains(&pos) {
                continue;
            }
            let word = tl.words[pos as usize];
            let kept = match mark::kind(m) {
                WordKind::Shared => None,
                kind => Some((kind, word)),
            };
            let raw = if tl.layout == 0
                && mark::recorded(m)
                && pos < records.in_heap
                && retake_epoch_check
                    .as_ref()
                    .is_some_and(|chk| chk.is_slot_unchanged(first.saturating_add(pos)))
            {
                if crate::native_desc::strict_mode() {
                    let live_raw = records.read(pos);
                    if live_raw
                        .as_ref()
                        .is_none_or(|now| !crate::pegasus_record::eq_record32(now, &tl.records[ix]))
                    {
                        crate::native_desc::report_strict_violation(
                            true,
                            "native_desc::tables::retake",
                            format!(
                                "block epoch unchanged for abs_slot={} (table={:#x}, pos={pos}) during retake but live record differed",
                                first.saturating_add(pos),
                                records.table,
                            ),
                        );
                    }
                    live_raw
                } else {
                    elided_rechecks += 1;
                    Some(tl.records[ix])
                }
            } else {
                records.known(tl, ix, pos)
            };
            let record = raw.and_then(crate::descriptor::record_from_words);
            let ask = Ask {
                host: bind.host,
                heap_id: bind.heap_id,
                staged: bind.staged,
                class: mark::class(m),
                read: reads.has(pos),
                kept,
            };
            let Some(walk) = self.entry_word(list, raw, record, &ask, &mut tl.has_snapshot) else {
                tl.made = false;
                return None;
            };
            rewritten |= walk.slot_word != word;
            tl.words[pos as usize] = walk.slot_word;
            tl.entries[ix] = mark::stamp(m, walk.kind, walk.owed, walk.keeps, raw.is_some());
        }
        tl.owe();
        if rewritten {
            match self.put(list, bind.heap_id, bind.host, &tl.words) {
                Some(at) => (tl.chunk, tl.offset) = at,
                None => {
                    tl.made = false;
                    return None;
                }
            }
        }
        if retake_epoch_check.is_some() {
            if elided_rechecks != 0 {
                crate::native_desc::note_table_epoch_hit(elided_rechecks);
            } else {
                crate::native_desc::note_table_epoch_miss();
            }
        }
        tl.epochs = bind.now;
        Some(())
    }

    /// Does the owed readable work of the entries the stage reads: those it
    /// names, then those picked besides them, skipping entries a rebuild
    /// just found (it did their work). Returns how many were worked on.
    fn pay_owed(
        &mut self,
        list: &HostList,
        records: &Records,
        reads: StageReads<'_>,
        tl: &mut TableList,
        map: Option<&crate::native_desc::NativeHeapMapping>,
    ) -> u64 {
        let mut done_n = 0;
        let mut elided = 0;
        let mut checked = false;
        let map = map.filter(|_| {
            tl.layout == 0
                && tl.native_table_addr == records.table
                && matches!(tl.native_source, TableSource::Global(_))
                && !crate::native_desc::strict_mode()
        });
        let mut settle = |state: &mut State, tl: &mut TableList, pos: u32| {
            let ix = usize::from(tl.at[pos as usize]) - 1;
            let m = tl.entries[ix];
            done_n += 1;
            // The common standing global table owes only a few entries.
            // Validate their blocks individually, retaining all readable work.
            let raw = if let Some((stamp, map)) = tl.native_epoch.as_ref().zip(map)
                && mark::recorded(m)
                && pos < records.in_heap
                && {
                    checked = true;
                    stamp.slot_unchanged(map, stamp.first_slot.saturating_add(pos))
                } {
                elided += 1;
                Some(tl.records[ix])
            } else {
                records.known(tl, ix, pos)
            };
            if let Some(keeps) = state.owed_work(list, raw, tl.words[pos as usize], mark::class(m))
            {
                tl.entries[ix] = mark::settled(m, keeps);
                tl.owed -= 1;
                tl.owing[pos as usize / 64] &= !(1 << (pos % 64));
            }
        };
        let words = tl.owing.len().min(reads.bits.len());
        for w in 0..words {
            let fresh = tl.found.get(w).copied().unwrap_or(0);
            let mut due = tl.owing[w] & reads.bits[w] & !fresh;
            while due != 0 {
                settle(self, tl, 64 * w as u32 + due.trailing_zeros());
                due &= due - 1;
            }
        }
        for &pos in reads.extra {
            if !reads.names(pos) && tl.owes(pos) && !bit(&tl.found, pos) {
                settle(self, tl, pos);
            }
        }
        if checked {
            if elided > 0 {
                crate::native_desc::note_table_epoch_hit(elided);
            } else {
                crate::native_desc::note_table_epoch_miss();
            }
        }
        done_n
    }

    /// Diagnostics: compares the word a build would find for the record at
    /// `handle` with `word`, which the list carries over from the list
    /// before as entry `old`. Found as for a stage that does not read the
    /// entry (a view not staged yet is made; nothing is made readable).
    /// The first eight differences are logged.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    fn check_carried(
        &mut self,
        list: &HostList,
        bind: &Bind<'_>,
        title_slot: Option<u32>,
        handle: u64,
        carried_entry: u32,
        carried_word: u32,
        byte_place: bool,
    ) {
        let raw = title_slot.map(|_| crate::descriptor::read_record::<8>(handle));
        let record = raw.and_then(crate::descriptor::record_from_words);
        let found = if byte_place {
            record.as_ref().and_then(|r| bytes_word(list, bind.host, r))
        } else {
            let ask = Ask {
                host: bind.host,
                heap_id: bind.heap_id,
                staged: bind.staged,
                class: mark::class(carried_entry),
                read: false,
                kept: None,
            };
            self.entry_word(list, raw, record, &ask, &mut false)
                .filter(|w| w.kind == mark::kind(carried_entry))
                .map(|w| w.slot_word)
        };
        tally(Tally::CheckCompared, 1);
        if found == Some(carried_word) {
            return;
        }
        let staged = crate::descriptor::staged_record(handle);
        // A slot of a per-frame set of views that ended (new frame, or the
        // set was full): a build makes the view again in the thread's new
        // set, and the kept_n word keeps showing the old view until the
        // list ends (`stage::move_count`), as a standing list's does.
        if !byte_place
            && mark::kind(carried_entry) == WordKind::Shared
            && crate::descriptor::stage::waits_after_set(carried_word)
        {
            tally(Tally::CheckSetEnded, 1);
            return;
        }
        tally(Tally::CheckDifferent, 1);
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 8 {
            return;
        }
        tracing::warn!(
            handle = format_args!("{handle:#x}"),
            carried = format_args!("{carried_word:#x}"),
            built = ?found.map(|w| format!("{w:#x}")),
            was_bytes = byte_place,
            own = mark::kind(carried_entry) as u32,
            record = ?staged.map(|r| format!("i {:#x} generation {:#x} kept_n {:x?}", r.view_index, r.generation_word, r.carried_words)),
            quick = ?staged.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} kept_n {}", q.heap_index, q.from_record)),
            "table lists: the word carried over for a record differs from the one a fresh build gives (the first 8 \
             are said)"
        );
    }
}

/// The counters moved without a staged slot moving: entries whose work
/// lasted until a counter that moved are owed again.
fn lapse(tl: &mut TableList, now: &Epochs) {
    let (bits_emptied, lock_opened) = tl.epochs.lapsed(now);
    if bits_emptied {
        tally(Tally::OwedForEmptied, 1);
    }
    if lock_opened {
        tally(Tally::OwedForOpened, 1);
    }
    tl.update_owed(|m| *m = mark::after_move(*m, bits_emptied, lock_opened));
    tl.epochs = *now;
}

/// Converts a stage's declared [`pegasus_shader::ResourceType`] into the packed
/// `tablefill` class code.
#[inline]
fn class_of(kind: pegasus_shader::ResourceType) -> u32 {
    use pegasus_shader::ResourceType;
    match kind {
        ResourceType::Srv => tablefill::SRV_RUN,
        ResourceType::Uav => tablefill::UAV_RUN,
        ResourceType::Cbv => tablefill::CBV_RUN,
        ResourceType::Sampler | ResourceType::Other(_) => tablefill::SRV_RUN,
    }
}

/// Synthesizes table entries directly from the translated stage's declared
/// reads when the table was populated via standard D3D12 descriptor calls
/// without RAGE's private `tablefill` hooks (e.g., native Xbox FidelityFX DLLs).
fn entries_from_reads(
    reads: StageReads<'_>,
    records: &Records,
    into: &mut Vec<u32>,
) -> Option<u32> {
    let mut max_plus_one = 0u32;
    let limit = records.in_heap.min(tablefill::INDEX + 1);
    for (idx, kind) in reads.named.iter().enumerate() {
        let Some(rt) = kind else { continue };
        let Ok(pos) = u32::try_from(idx) else {
            break;
        };
        if pos >= limit {
            break;
        }
        into.push(pos | (class_of(*rt) << tablefill::CLASS_SHIFT));
        max_plus_one = max_plus_one.max(pos + 1);
    }
    for &pos in reads.extra {
        if pos >= limit || reads.names(pos) {
            continue;
        }
        let class = match records
            .read(pos)
            .and_then(crate::descriptor::view_from_words)
        {
            Some(crate::descriptor::View::Unordered(..))
            | Some(crate::descriptor::View::Placed(true, ..)) => tablefill::UAV_RUN,
            Some(crate::descriptor::View::Constant(..)) => tablefill::CBV_RUN,
            _ => tablefill::SRV_RUN,
        };
        into.push(pos | (class << tablefill::CLASS_SHIFT));
        max_plus_one = max_plus_one.max(pos + 1);
    }
    (max_plus_one > 0).then_some(max_plus_one)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pegasus_shader::ResourceType;

    #[test]
    fn d47_lapse_matches_separate_mark_and_recount_across_sparse_words() {
        use super::super::Keeps;
        let entry = |slot, keeps, owed| mark::stamp(slot, WordKind::OwnView, owed, keeps, true);
        let entries = vec![
            entry(129, Keeps::UntilOpen, false),
            entry(64, Keeps::WithList, true),
            entry(63, Keeps::Epochs, false),
            entry(0, Keeps::WithList, false),
            entry(127, Keeps::Epochs, true),
        ];
        for buffers in 0..=1 {
            for objects in 0..=1 {
                let now = Epochs {
                    buffers,
                    objects,
                    ..Default::default()
                };
                let mut tl = TableList {
                    entries: entries.clone(),
                    words: vec![0; 130],
                    owing: vec![u64::MAX; 4],
                    ..Default::default()
                };
                lapse(&mut tl, &now);
                let expected: Vec<_> = entries
                    .iter()
                    .map(|&m| mark::after_move(m, buffers != 0, objects != 0))
                    .collect();
                assert_eq!(tl.entries, expected);
                assert_eq!(tl.epochs, now);
                assert_eq!(tl.owed, 2 + (buffers + objects) as u32);
                assert_eq!(tl.owing, [buffers << 63, 1 | (1 << 63), objects << 1]);
                lapse(&mut tl, &now);
                assert_eq!(tl.owed, 2 + (buffers + objects) as u32);
            }
        }
        let mut tl = TableList {
            words: vec![0; 65],
            entries: vec![entry(64, Keeps::WithList, false)],
            owed: 1,
            owing: vec![0, 1],
            ..Default::default()
        };
        lapse(
            &mut tl,
            &Epochs {
                textures: 1,
                ..Default::default()
            },
        );
        assert_eq!(tl.owed, 0);
        assert!(tl.owing.is_empty());
    }

    #[test]
    fn undescribed_table_synthesizes_entries_from_stage_reads() {
        let named = [
            Some(ResourceType::Srv),
            None,
            Some(ResourceType::Uav),
            Some(ResourceType::Cbv),
            Some(ResourceType::Srv),
        ];
        let reads = StageReads {
            named: &named,
            bits: &[0b11101],
            extra: &[],
        };
        let records = Records {
            table: 0,
            in_heap: 4, // caps at index 3 so slot 4 is safely clipped
            transient: false,
        };
        let mut out = Vec::new();
        let count = entries_from_reads(reads, &records, &mut out).expect("entries synthesized");
        assert_eq!(count, 4);
        assert_eq!(out.len(), 3);
        assert_eq!(mark::slot(out[0]), 0);
        assert_eq!(mark::class(out[0]), ResourceType::Srv);
        assert_eq!(mark::slot(out[1]), 2);
        assert_eq!(mark::class(out[1]), ResourceType::Uav);
        assert_eq!(mark::slot(out[2]), 3);
        assert_eq!(mark::class(out[2]), ResourceType::Cbv);
    }

    #[test]
    fn undescribed_table_with_no_reads_returns_none() {
        let reads = StageReads {
            named: &[],
            bits: &[],
            extra: &[],
        };
        let records = Records {
            table: 0,
            in_heap: 16,
            transient: false,
        };
        let mut out = Vec::new();
        assert_eq!(entries_from_reads(reads, &records, &mut out), None);
        assert!(out.is_empty());
    }
}
