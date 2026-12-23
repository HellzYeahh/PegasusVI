//! Diagnostics that read what a command touches while it is recorded: the
//! views the pass recorder keeps (`crate::passrec`), the grid of target
//! pixels before and after a draw in a dumped frame, the bytes of the views
//! a named program reads (`PEGASUS_DUMP_DRAW_BYTES`), and the heap slots a
//! watched program picks (`PEGASUS_WATCH_PICKS`).

use std::cell::Cell;
use std::collections::BTreeMap;

use {pegasus_shader::RootType, windows::Win32::Graphics::Direct3D12::ID3D12Resource};

use super::report::{entry, picks_by_index, reads_by_address, root_views, tables_read, wide};
use super::targets::DEPTH_TESTED;
use super::{State, UploadBlock};
use crate::capture::{ByteView, Follow, Pick};
use crate::descriptor::{Heap, View};
use crate::host::HostList;
use crate::pipeline::host::{HostPipeline, Stage};
use crate::{object::This, pickwatch};

thread_local! {
    /// The pixel grid last read after a draw on this thread
    /// ([`State::cells_after`]), as (host list, target, the grid's first
    /// slot): the next draw into that target on that list starts from it.
    static LAST_GRID: Cell<(usize, usize, u64)> = const { Cell::new((0, 0, 0)) };
}

/// The targets changed: the next draw reads its grid afresh.
pub(super) fn forget_cells() {
    LAST_GRID.set((0, 0, 0));
}

/// The host side of a view's bytes: the host buffer, the offset in it, what
/// the buffer is, and how many of the view's bytes it holds from there; or
/// why none is read.
pub(super) type Host = Result<(ID3D12Resource, u64, String, u64), String>;

/// What a dispatch's dump says of itself.
const DISPATCH_READ: &str = "a dispatch: only its arguments are read";

/// Why a root constant view off 256 bytes of its copy is not read.
const OFF_256: &str = "constants not on 256 bytes of their copy: filled from title memory into list scratch at submission";

/// Why a table's constant view is not read.
const IN_SCRATCH: &str = "constants: filled from title memory into list scratch at submission";

/// The bytes one read of the dump takes.
const READ_SIZE: u64 = 128;

/// The bytes of one word of a source view.
const WORD_SIZE: u64 = 4;

/// [`Host`] for the bytes `by` past a view's first.
pub(super) fn shift(host: &Host, by: u64) -> Host {
    let (buffer, offset, what, held) = host.clone()?;
    if by >= held {
        return Err(format!(
            "{what}: {by:#x} is past the bytes it holds ({held:#x})"
        ));
    }
    Ok((buffer, offset + by, what, held - by))
}

/// `len` bytes of a view from byte `by` into `into`, in pieces of what one
/// read holds; the first piece carries `label` and `first_note`, the rest
/// the label and their offset.
pub(super) fn pieces(
    into: &mut Vec<ByteView>,
    label: &str,
    first_note: String,
    start: u64,
    held: &Host,
    by: u64,
    len: u64,
) {
    let mut first_note = Some(first_note);
    let mut done = 0;
    while done < len {
        into.push(ByteView {
            label: if done == 0 {
                label.to_owned()
            } else {
                format!("{label} +{done:#x}")
            },
            address: start.wrapping_add(by + done),
            len: READ_SIZE.min(len - done),
            note: first_note.take().unwrap_or_default(),
            host: shift(held, by + done),
        });
        done += READ_SIZE;
    }
}

/// A follow as the switch wrote it, for its notes:
/// `target@source.word[>>shift][&mask]*scale[^count/stride]`.
pub(super) fn follow_spec(follow: &Follow) -> String {
    let mut spec = format!("{}@{}.{}", follow.target, follow.source, follow.word);
    if follow.shift != 0 {
        spec += &format!(">>{}", follow.shift);
    }
    if follow.mask != u64::from(u32::MAX) {
        spec += &format!("&{}", follow.mask);
    }
    spec += &format!("*{}", follow.scale);
    if follow.count != 1 {
        spec += &format!("^{}/{}", follow.count, follow.stride);
    }
    spec
}

/// The host side of a host copy's bytes at title address `at`.
fn in_copy(copy: &crate::shadow::Shadow, at: u64) -> (ID3D12Resource, u64, String, u64) {
    // SAFETY: a live buffer.
    let first = unsafe { copy.buffer.GetGPUVirtualAddress() };
    let what = format!("copy {} {}", copy.id(), copy.placement());
    (
        copy.buffer.clone(),
        copy.gpu(at) - first,
        what,
        copy.left(at),
    )
}

/// A buffer view's title bytes (start, length) and their host side: the
/// copy the view's host slot is made on.
fn buffer_bytes(shown: &View) -> Option<(u64, u64, Host)> {
    let (start, len) = crate::descriptor::host::buffer_range(shown)?;
    let held = match crate::descriptor::host::buffer_copy(shown) {
        Some((copy, at, _)) => Ok(in_copy(&copy, at)),
        None => {
            let why = if len == 0 {
                "an empty view"
            } else {
                "no host copy"
            };
            Err(why.to_owned())
        }
    };
    Some((start, len, held))
}

/// Which kind of root view a draw's stage reads.
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
enum RootKind {
    ConstantView,
    ShaderView,
    WriteView,
}

/// Where a root view's bytes are on the host when it lies in an upload
/// block the list handed out: the block's place in the list's upload
/// memory. None when that is not where the draw reads it (an unordered
/// view; a constant view off 256 bytes there), and it is looked for in the
/// host copies instead.
fn in_block(kind: RootKind, block: &UploadBlock, at: u64) -> Option<Host> {
    if kind == RootKind::WriteView {
        return None;
    }
    let past_start = at - block.start;
    match &block.copy {
        None => Some(Err("in a list upload block not yet copied".to_owned())),
        Some((buffer, offset, gpu))
            if kind == RootKind::ShaderView || gpu.wrapping_add(past_start) % 256 == 0 =>
        {
            let what = "list upload block".to_owned();
            Some(Ok((
                buffer.clone(),
                offset + past_start,
                what,
                block.len - past_start,
            )))
        }
        Some(_) => None,
    }
}

/// Where a root view's bytes are in the host copies. A root constant view
/// off 256 bytes of a copy the card does not own is filled in scratch
/// (`root_view`) and not read here.
fn in_copies(kind: RootKind, at: u64) -> Host {
    let Some(copy) = crate::shadow::find(at, 1) else {
        return Err("no host copy".to_owned());
    };
    if kind == RootKind::ConstantView && copy.gpu(at) % 256 != 0 && !copy.owned() {
        return Err(OFF_256.into());
    }
    Ok(in_copy(&copy, at))
}

/// Whether a table's constant view of `size` bytes at `at` is copied on the
/// card from `copy`, on the list, rather than filled from title memory into
/// list scratch.
fn constants_on_card(copy: &crate::shadow::Shadow, at: u64, size: u32) -> bool {
    let bytes = u64::from(size);
    let (from, to) = (at as usize, (at + bytes) as usize);
    let behind_flights = crate::host::sending_ahead()
        && crate::host::flights_write(from, to)
        && !copy.writes_stay()
        && crate::host::flights_write_only(copy, from, to);
    let owned_bytes = crate::regions::owned(from, size as usize) || crate::pieces::holds(at, bytes);
    behind_flights || (owned_bytes && copy.owned())
}

/// What the heap slot `slot` holds on the host, for a `slot@` follow.
fn slot_holds(heap: Option<&Heap>, slot: u64) -> String {
    let Ok(index) = u32::try_from(slot) else {
        return "past any heap".to_owned();
    };
    let Some(heap) = heap else {
        return "no view heap set".to_owned();
    };
    let no_host = || "the view heap has no host heap".to_owned();
    heap.host().map_or_else(no_host, |host| {
        host.describe_pick(index, heap.handle(index))
    })
}

/// A view a draw's stage reads, named as the op record names it
/// (`root3 cbv`, `s1+8 srv`, `u8 heap slot 12`).
struct NamedView {
    name: String,
    start: u64,
    /// Its length, when the view says.
    len: Option<u64>,
    held: Host,
}

impl NamedView {
    /// Whether the follow name `wanted` (the name's first word) is this.
    fn is(&self, wanted: &str) -> bool {
        self.name.split(' ').next() == Some(wanted)
    }

    /// The view read whole, or its first 128 bytes when its length is not
    /// known, at most a slot.
    fn whole(&self) -> ByteView {
        let length = self
            .len
            .map_or_else(String::new, |len| format!("view {len:#x}"));
        let len = self
            .len
            .unwrap_or(READ_SIZE)
            .min(crate::capture::BYTES_SLOT);
        ByteView {
            label: self.name.clone(),
            address: self.start,
            len,
            note: length,
            host: self.held.clone(),
        }
    }
}

/// What [`State::stage_bytes`] collects for one stage.
#[derive(Default)]
struct Collected {
    /// Lines about what is not read.
    remarks: Vec<String>,
    /// The views the stage reads by name.
    named: Vec<NamedView>,
    /// The bytes to read.
    reads: Vec<ByteView>,
}

impl Collected {
    fn named(&self, wanted: &str) -> Option<&NamedView> {
        self.named.iter().find(|view| view.is(wanted))
    }
}

impl State {
    /// When passes are being recorded (`crate::passrec`): before the bound
    /// pipeline runs a command (`described` gives its words), the recorder
    /// keeps what the command reads, and learns what
    /// [`crate::passrec::after`] is to copy of what it writes.
    pub(super) fn record_before(
        &self,
        list: &HostList,
        compute: bool,
        described: impl FnOnce() -> String,
    ) -> Option<crate::passrec::Ticket> {
        if !crate::passrec::is_recording() {
            return None;
        }
        let program = self.bound_pipeline()?;
        let (targets, depth): (&[usize], _) = match compute {
            true => (&[], None),
            false => {
                let beyond_test = self.targets.depth_use != DEPTH_TESTED;
                (
                    &self.targets.colour,
                    Some((self.targets.depth, beyond_test)),
                )
            }
        };
        let views = || self.record_views(program, compute);
        crate::passrec::before_run(list, program, described, views, targets, depth)
    }

    /// For the pass recorder, the views `program`'s tables hold now: per
    /// table, the entries its stage names and those it picks by a root
    /// constant. A range of several views is given by its first view, and
    /// views a program reaches by heap indices it computes are missing.
    fn record_views(
        &self,
        program: &HostPipeline,
        compute: bool,
    ) -> Vec<crate::passrec::TableView> {
        let mut found = Vec::new();
        let mut picked = Vec::new();
        for stage in &program.stages {
            for plan in &stage.bind_plan.table_plans {
                let Some(table) = self.table_bound(compute, plan.table_slot) else {
                    continue;
                };
                picked.clear();
                for (at, kind) in plan.entry_kinds.iter().enumerate() {
                    if kind.is_some() {
                        picked.push(at as u32);
                    }
                }
                for by in &plan.root_picked {
                    let constant = self.user_value(
                        compute,
                        by.constant_slot,
                        RootType::Constants,
                        by.constant_dword,
                    );
                    picked.push(by.byte_offset.wrapping_add(constant << by.shift) / 32);
                }
                picked.sort_unstable();
                picked.dedup();
                for &at in picked
                    .iter()
                    .take_while(|&&at| at < super::tables::MOST_ENTRIES)
                {
                    if let Some(view) = crate::descriptor::view(table + u64::from(at) * 32) {
                        let (stage, slot) = (stage.shader.stage, plan.table_slot);
                        found.push(crate::passrec::TableView {
                            stage,
                            root_param: slot,
                            table_index: at,
                            title_view: view,
                        });
                    }
                }
            }
        }
        found
    }

    /// Before a draw in a frame whose targets are dumped: the pixel grid of
    /// its first target (`capture::probe_cells`), read now, or as the draw
    /// before it on this list left it. With the draw's line in the frame's
    /// operations, for [`State::cells_after`].
    pub(super) fn cells_before(&self, list: &HostList) -> Option<(u64, usize, u64)> {
        let target = *self.targets.colour.first()?;
        let drawn_into = crate::resource::host_made(target as This)?;
        let here = std::ptr::from_ref(list) as usize;
        let grid = match LAST_GRID.get() {
            (on, of, grid) if on == here && of == target => grid,
            _ => crate::capture::probe_cells(list.d3d_list(), drawn_into)?,
        };
        Some((crate::capture::last_op(), target, grid))
    }

    /// After the draw [`State::cells_before`] was called for: reads the grid
    /// again and notes both for the frame's `frame-<n>-cells.txt`.
    pub(super) fn cells_after(&self, list: &HostList, before: Option<(u64, usize, u64)>) {
        forget_cells();
        let Some((op, target, earlier)) = before else {
            return;
        };
        let Some(drawn_into) = crate::resource::host_made(target as This) else {
            return;
        };
        let Some(later) = crate::capture::probe_cells(list.d3d_list(), drawn_into) else {
            return;
        };
        crate::capture::cells_of_draw(op, target, earlier, later);
        LAST_GRID.set((std::ptr::from_ref(list) as usize, target, later));
    }

    /// `PEGASUS_DUMP_DRAW_BYTES`, in a frame whose targets are dumped: once
    /// the draw has its line in the frame's operations and before it runs,
    /// each stage the switch names by hash has the views its program reads,
    /// and where the host holds their bytes, handed to
    /// `capture::draw_bytes` for `frame-<n>-bytes.txt`.
    ///
    /// `arguments` (an indirect execution's record) goes with the first
    /// stage named; it is all a dispatch has read.
    pub(super) fn draw_bytes(&self, list: &HostList, mut arguments: Option<ByteView>) {
        let Some(wanted) = crate::capture::bytes_wanted() else {
            return;
        };
        let Some(program) = self.bound_pipeline() else {
            return;
        };
        // The draw's line (the dump's own wait adds one).
        let line = crate::capture::last_op();
        for stage in &program.stages {
            let lowered = stage.shader.hash.to_ascii_lowercase();
            let mut asked = wanted
                .iter()
                .filter(|w| lowered.starts_with(w.hash.as_str()))
                .peekable();
            if asked.peek().is_none() {
                continue;
            }
            let follows: Vec<&Follow> = asked.flat_map(|w| &w.follows).collect();
            let (lines, mut reads) = match program.compute {
                true => (vec![DISPATCH_READ.to_owned()], vec![]),
                false => self.stage_bytes(stage, &follows),
            };
            if let Some(record) = arguments.take() {
                reads.insert(0, record);
            }
            crate::capture::draw_bytes(list, line, stage.shader.hash.clone(), lines, reads);
        }
    }

    /// One stage of [`State::draw_bytes`]: lines on what is not read, then
    /// the views to read, each under its name in the op record with its
    /// title address and the host buffer and offset of its bytes as the bind
    /// found them (or why there are none); then per follow, the source's
    /// word with the target's bytes at the offset that word gives, or what
    /// the view picked from the heap holds.
    fn stage_bytes(&self, stage: &Stage, follows: &[&Follow]) -> (Vec<String>, Vec<ByteView>) {
        let code = stage.translated();
        let mut collected = Collected::default();
        if reads_by_address(code) {
            collected
                .remarks
                .push("reads title memory by address too: those reads are not listed".to_owned());
        }
        if picks_by_index(code) {
            collected
                .remarks
                .push("picks buffers from the view heap by index too: only those user data names are listed".to_owned());
        }
        self.name_root_views(stage, &mut collected);
        self.name_table_views(code, &mut collected);
        self.name_heap_slots(code, &mut collected);
        collected.reads = collected.named.iter().map(NamedView::whole).collect();
        for follow in follows {
            match &follow.pick {
                Some(pick) => self.follow_pick(code, follow, pick, &mut collected),
                None => self.follow_words(follow, &mut collected),
            }
        }
        (collected.remarks, collected.reads)
    }

    /// The draw's root views below the structures' slots, by kind.
    fn name_root_views(&self, stage: &Stage, collected: &mut Collected) {
        let kinds = [
            (RootKind::ConstantView, "cbv"),
            (RootKind::ShaderView, "srv"),
            (RootKind::WriteView, "uav"),
        ];
        for (slot, (kind, word)) in root_views(stage, kinds) {
            let name = format!("root{slot} {word}");
            let Some((start, size)) = self.root_view(false, slot) else {
                collected.remarks.push(format!("{name}: not set"));
                continue;
            };
            if crate::shadow::in_null_page(start) {
                collected.remarks.push(format!(
                    "{name} {start:#x}: a null address (a buffer of zeros)"
                ));
                continue;
            }
            let block = self.handed_uploads.iter().find(|block| block.holds(start));
            let held = block
                .and_then(|block| in_block(kind, block, start))
                .unwrap_or_else(|| in_copies(kind, start));
            collected.named.push(NamedView {
                name,
                start,
                len: (size != 0).then_some(size),
                held,
            });
        }
    }

    /// The views the draw's tables give its program, other than samplers.
    fn name_table_views(&self, code: &crate::pipeline::Translated, collected: &mut Collected) {
        for used in tables_read(code) {
            let kind = format!("{:?}", used.kind).to_ascii_lowercase();
            let name = format!("s{}+{} {kind}", used.slot, used.table_offset_dwords);
            let Some(table) = self.table_bound(false, used.slot) else {
                collected.remarks.push(format!("{name}: table not set"));
                continue;
            };
            match entry(table, used.table_offset_dwords) {
                None => collected
                    .remarks
                    .push(format!("{name}: no view in the title's slot")),
                Some(View::Constant(start, size)) => {
                    // Copied on the card from its host copy, on the list;
                    // or filled in scratch.
                    let on_card = crate::shadow::find(start, u64::from(size))
                        .filter(|copy| constants_on_card(copy, start, size));
                    let held = on_card
                        .map(|copy| in_copy(&copy, start))
                        .ok_or_else(|| IN_SCRATCH.to_owned());
                    collected.named.push(NamedView {
                        name,
                        start,
                        len: Some(u64::from(size)),
                        held,
                    });
                }
                Some(other) => {
                    if let Some((start, len, held)) = buffer_bytes(&other) {
                        collected.named.push(NamedView {
                            name,
                            start,
                            len: Some(len),
                            held,
                        });
                    }
                }
            }
        }
    }

    /// User data that names a slot of the view heap holding a buffer view,
    /// as the op record reads it.
    fn name_heap_slots(&self, code: &crate::pipeline::Translated, collected: &mut Collected) {
        let heap = self.view_heap();
        for user in code
            .host
            .user_data
            .iter()
            .filter(|user| !matches!(user.root, RootType::Other(_)))
        {
            let word = self.user_value(false, user.slot, user.root, user.dword);
            let index = if user.root == RootType::Table {
                word / 32
            } else {
                word
            };
            let shown = heap
                .and_then(|views| views.handle(index))
                .and_then(crate::descriptor::view);
            if let Some((start, len, held)) = shown.as_ref().and_then(buffer_bytes) {
                let name = format!("u{} heap slot {index}", user.index);
                collected.named.push(NamedView {
                    name,
                    start,
                    len: Some(len),
                    held,
                });
            }
        }
    }

    /// A follow `heap@u<index>...`: the bytes of the buffer view at the heap
    /// slot the user data's value picks.
    fn follow_pick(
        &self,
        code: &crate::pipeline::Translated,
        follow: &Follow,
        pick: &Pick,
        collected: &mut Collected,
    ) {
        let spec = format!("heap@{}", follow.source);
        let user = code
            .host
            .user_data
            .iter()
            .find(|user| user.index == pick.user && !matches!(user.root, RootType::Other(_)));
        let Some(user) = user else {
            collected
                .remarks
                .push(format!("{spec}: the program has no such user data"));
            return;
        };
        let value = u64::from(self.user_value(false, user.slot, user.root, user.dword));
        let slot = value & pick.slot_mask;
        let shown = self
            .view_heap()
            .and_then(|views| views.handle(slot as u32))
            .and_then(crate::descriptor::view);
        let Some((start, len, held)) = shown.as_ref().and_then(buffer_bytes) else {
            collected.remarks.push(format!(
                "{spec}: value {value:#x}, heap slot {slot} holds no buffer view"
            ));
            return;
        };
        let by = ((value >> pick.shift) & pick.element_mask).wrapping_mul(follow.scale);
        let past = if by >= len { ", past its end" } else { "" };
        let place = format!("heap slot {slot}, view {start:#x} of {len:#x} bytes");
        let said = format!("value {value:#x}: {place}, from byte {by:#x}{past}");
        pieces(
            &mut collected.reads,
            &spec,
            said,
            start,
            &held,
            by,
            follow.len,
        );
    }

    /// A follow `target@source.word...`: per element of the source view, its
    /// word read in title memory now, and the target's bytes at the offset
    /// the word gives; or for target `slot`, what the heap slot it names
    /// holds, each slot once.
    fn follow_words(&self, follow: &Follow, collected: &mut Collected) {
        let spec = follow_spec(follow);
        let Some(source) = collected.named(&follow.source) else {
            collected
                .remarks
                .push(format!("{spec}: the program reads no such view"));
            return;
        };
        let (source_start, source_len, source_held) =
            (source.start, source.len, source.held.clone());
        // None: the heap slot the word names (`slot@`).
        let target = match follow.target.as_str() {
            "slot" => None,
            name => match collected.named(name) {
                Some(target) => Some((target.start, target.len, target.held.clone())),
                None => {
                    collected
                        .remarks
                        .push(format!("{spec}: the program reads no such view"));
                    return;
                }
            },
        };
        // The elements naming each heap slot, by slot.
        let mut naming: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut spent = 0u64;
        let mut missed = 0u64;
        for element in 0..follow.count {
            let at = element * follow.stride + follow.word * WORD_SIZE;
            let past = source_len.is_some_and(|len| at + WORD_SIZE > len);
            if past && follow.count > 1 {
                collected.remarks.push(format!(
                    "{spec}: element {element} on is past the source view's end"
                ));
                break;
            }
            if follow.count == 1 && target.is_some() {
                collected.reads.push(ByteView {
                    label: format!("{} word {}", follow.source, follow.word),
                    address: source_start + at,
                    len: WORD_SIZE,
                    note: if past {
                        "past the view's end".to_owned()
                    } else {
                        String::new()
                    },
                    host: shift(&source_held, at),
                });
            }
            let mut raw = [0u8; WORD_SIZE as usize];
            if !crate::host::read_title((source_start + at) as *const u8, &mut raw) {
                missed += 1;
                continue;
            }
            let word = u64::from(u32::from_le_bytes(raw));
            let by = ((word >> follow.shift) & follow.mask).wrapping_mul(follow.scale);
            let Some((target_start, target_len, target_held)) = &target else {
                naming.entry(by).or_default().push(element);
                continue;
            };
            if spent + follow.len > crate::capture::FOLLOW_MOST {
                collected
                    .remarks
                    .push(format!("{spec}: elements from {element} on not read (more than the bytes one follow reads)"));
                break;
            }
            spent += follow.len;
            let beyond = if target_len.is_some_and(|len| by >= len) {
                ", past its end"
            } else {
                ""
            };
            let said = format!("word {word:#x} -> {by:#x} into the view{beyond}");
            let label = match follow.count {
                1 => format!("{}@{}.{}", follow.target, follow.source, follow.word),
                _ => format!(
                    "{}@{}.{}[{element}]",
                    follow.target, follow.source, follow.word
                ),
            };
            pieces(
                &mut collected.reads,
                &label,
                said,
                *target_start,
                target_held,
                by,
                follow.len,
            );
        }
        if missed != 0 {
            collected.remarks.push(format!(
                "{spec}: the source's word is unreadable in {missed} element(s)"
            ));
        }
        let heap = self.view_heap();
        for (&slot, elements) in &naming {
            let shown = elements.len();
            let mut first_few: Vec<String> = elements.iter().take(8).map(u64::to_string).collect();
            if shown > 8 {
                first_few.push(format!("and {} more", shown - 8));
            }
            let holds = slot_holds(heap, slot);
            let by_whom = first_few.join(" ");
            collected.remarks.push(format!(
                "{spec}: heap slot {slot} (named by {shown} element(s): {by_whom}): {holds}"
            ));
        }
    }

    /// `PEGASUS_WATCH_PICKS` (`crate::pickwatch`): for a stage of `program`
    /// running the watched program, the heap slots it picks by the indices
    /// in its table, each said when what the host heap holds there changed,
    /// and the four floats of its constants.
    pub(super) fn watch_picks(&self, program: &HostPipeline, compute: bool) {
        let Some(watch) = pickwatch::wanted() else {
            return;
        };
        let Some(heap) = self.view_heap() else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        // A view by its listing name, `s<slot>+<dword>`.
        let at_name = |(slot, dword): pickwatch::Named| {
            self.table_bound(compute, slot)
                .and_then(|table| entry(table, dword))
        };
        for stage in &program.stages {
            let hash = stage.shader.hash.to_string();
            if !hash.starts_with(&watch.hash) {
                continue;
            }
            let Some(user) = stage
                .translated()
                .host
                .user_data
                .iter()
                .find(|user| user.index == watch.user)
            else {
                continue;
            };
            let into = self.user_word(compute, user);
            let Some(View::Placed(_, _, words)) = at_name(watch.heap_view) else {
                continue;
            };
            let table = wide(&words, 10) + u64::from(into);
            for &offset in &watch.offsets {
                let Some(slot) = pickwatch::peek::<u32>(table + u64::from(offset)) else {
                    continue;
                };
                let picked = heap.handle(slot);
                if pickwatch::pick_changed(table, offset, slot, host.pick_key(slot, picked)) {
                    pickwatch::say_pick(
                        &hash,
                        table,
                        offset,
                        slot,
                        &host.describe_pick(slot, picked),
                    );
                }
            }
            // Where the floats are: in constants, or in a buffer view (the
            // glass has them in the first record of a buffer view it draws
            // with).
            let floats = watch.constants.and_then(|(named, byte)| {
                let first = match at_name(named)? {
                    View::Constant(start, _) => start,
                    other => crate::descriptor::host::buffer_range(&other)?.0,
                };
                Some(first + u64::from(byte))
            });
            if let Some(from) = floats
                && let Some(four) = pickwatch::peek::<[f32; 4]>(from)
            {
                pickwatch::floats(&hash, table, four);
            }
        }
    }
}
