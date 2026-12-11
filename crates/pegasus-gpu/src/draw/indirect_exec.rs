//! The title's indirect draws and dispatches, executed on the host from the
//! host copies of its argument buffers.
//!
//! The GPU reads the records where the title's own work wrote them, so an
//! execution goes out as the title made it, with one exception: a dispatch
//! by a program that takes its first group's number may ask more groups in
//! x than the host runs. Unless `crate::indirect::bounded` knows its count
//! stays inside the limit, such a record is clamped into a scratch buffer
//! and executed in [`crate::indirect::SPLIT`] parts.

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use super::fixed::TOPOLOGY_RECTS;
use super::{Feed, Seeker, State};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// An indirect argument kind (PC numbering) the host can execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Indirect {
    Plain,
    Indexed,
    Dispatch,
    Mesh,
}

impl Indirect {
    /// The PC number of a dispatch, as a command signature takes it.
    const DISPATCH: u32 = 2;

    pub(super) fn of(kind: u32) -> Option<Self> {
        Some(match kind {
            0 => Self::Plain,
            1 => Self::Indexed,
            Self::DISPATCH => Self::Dispatch,
            10 => Self::Mesh,
            _ => return None,
        })
    }
}

/// What an indirect execution needs to know of the bound host pipeline.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Shape {
    pub(super) compute: bool,
    pub(super) mesh: bool,
    /// Its geometry stage completes rectangles.
    pub(super) rect_stage: bool,
    /// It reads a vertex buffer per vertex. Only [`first_triangle_only`]
    /// asks, so callers may leave it false where that answer cannot matter.
    pub(super) per_vertex: bool,
}

/// Indirect rectangles a pipeline cannot complete, with no per-vertex
/// inputs: drawn as their first triangle.
pub(super) fn first_triangle_only(
    kind: Option<Indirect>,
    rect_topology: bool,
    shape: Shape,
) -> bool {
    kind == Some(Indirect::Plain) && rect_topology && !shape.rect_stage && !shape.per_vertex
}

/// Whether the pipeline can execute indirect records of `kind`.
pub(super) fn runs_kind(kind: Option<Indirect>, rect_topology: bool, shape: Shape) -> bool {
    let graphics = !shape.compute;
    match kind {
        Some(Indirect::Plain | Indirect::Indexed) => {
            let rects_ok = !rect_topology
                || shape.rect_stage
                || first_triangle_only(kind, rect_topology, shape);
            graphics && !shape.mesh && rects_ok
        }
        Some(Indirect::Mesh) => graphics && shape.mesh,
        Some(Indirect::Dispatch) => shape.compute,
        None => false,
    }
}

impl State {
    /// Executes title records of `kind` (PC numbering: 0 draw, 1 indexed
    /// draw, 2 dispatch, 10 mesh dispatch), `stride` bytes apart from title
    /// address `first_record`, at most `max` of them, with the count at title
    /// address `count` when the title gives one. False when the host cannot
    /// run it.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        first_record: u64,
        count: Option<u64>,
    ) -> bool {
        let pipeline = self.pipeline as This;
        // Checked before any clamp can write to the argument buffer.
        if crate::pipeline::is_skipped(pipeline) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(pipeline);
            return false;
        }
        if crate::pipeline::is_builder(pipeline) {
            return false;
        }
        let class = Indirect::of(kind);
        let dispatch = class == Some(Indirect::Dispatch);
        if list.is_compute_type() && !dispatch {
            return false;
        }
        // A masked-out draw has nothing to execute: it is done.
        if !dispatch && self.quad_masked_out() {
            return true;
        }
        let refuse = |_why: std::fmt::Arguments| {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(format!("indirect kind {kind}: {_why}"));
            false
        };
        let Some(host) = crate::pipeline::host_pipeline(pipeline) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(pipeline);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting issues 256 such
        // draws a frame and builds their corners from the vertex number)
        // cannot be expanded on the CPU, which never sees their count. The
        // rectangle geometry stage completes them from the title's own
        // records; without it, rectangles with no per-vertex inputs are
        // drawn as their first triangle (half of each) and others refused.
        let rect_topology = self.fixed.topology() == TOPOLOGY_RECTS;
        let may_halve = class == Some(Indirect::Plain) && rect_topology && !host.rects;
        let shape = Shape {
            compute: host.compute,
            mesh: host.mesh,
            rect_stage: host.rects,
            per_vertex: may_halve && host.inputs.iter().any(|input| !input.per_instance),
        };
        if first_triangle_only(class, rect_topology, shape) {
            once!(
                "rectangles: an indirect draw with no vertex inputs draws only its first triangle"
            );
        }
        if !runs_kind(class, rect_topology, shape) {
            return refuse(format_args!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                host.compute,
                host.mesh,
                self.fixed.topology()
            ));
        }
        let span = u64::from(stride) * u64::from(max.max(1));
        let Some(records) = self.finds.find(first_record, span, Seeker::Indirect) else {
            return refuse(format_args!("arguments outside title buffers"));
        };
        let counter = match count {
            None => None,
            Some(count_at) => match self.finds.find(count_at, 4, Seeker::Indirect) {
                Some(holder) => Some((holder, count_at)),
                None => return refuse(format_args!("count outside title buffers")),
            },
        };
        let Some(records_signature) = command_signature(kind, stride) else {
            return refuse(format_args!("no host signature"));
        };
        let offset = records.offset(first_record);
        // One dispatch by a program that takes its first group's number:
        // executed as made when its count is known to stay inside the
        // host's limit (`crate::indirect::bounded`), else in parts.
        let based = match dispatch && max == 1 && count.is_none() {
            true => group_base(host),
            false => None,
        };
        let wide_1d = crate::agility12::wide_1d_dispatch_on();
        let as_made_by = based
            .and(host.stages.first())
            .and_then(|first| crate::indirect::bounded(first.shader.hash.as_str()));
        let to_split = based.filter(|_| as_made_by.is_none());
        // The parts' signature is looked up whenever splitting is possible,
        // so its first making happens at the same moment as it always has.
        let parts = match wide_1d {
            true => {
                if to_split.is_some() {
                    crate::agility12::record_wide_1d_dispatch();
                }
                None
            }
            false => to_split.zip(command_signature(
                Indirect::DISPATCH,
                crate::indirect::PART_BYTES as u32,
            )),
        };
        records.refresh(
            list,
            first_record,
            span,
            crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, span),
        );
        if let Some((holder, at)) = &counter {
            holder.refresh(
                list,
                *at,
                4,
                crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, 4),
            );
        }
        // Records executed as made are read in place, in the host copy: the
        // title orders them after their writer itself (a barrier to
        // execute-indirect, passed through, or a wait for the writer's value,
        // a barrier at the start of the next host list, `crate::list` `cut`),
        // and no clamp was ever found to change one, so none is run and the
        // list's budget does not apply. Records in parts are clamped by a
        // compute pass of their own into a scratch buffer.
        let source = match parts {
            Some(_) => crate::indirect::bound_split(list, (&records.buffer, offset)),
            None => Some((records.buffer.clone(), offset)),
        };
        let Some((buffer, at)) = source else {
            return refuse(format_args!(
                "not bounded (no clamp, or arguments not 4-byte aligned)"
            ));
        };
        #[cfg(feature = "diagnostics")]
        note_based(as_made_by, parts.is_some().then_some(host));
        // Diagnostics: a record executed as made by its count's bound is
        // checked for asking more than the host runs.
        #[cfg(feature = "diagnostics")]
        let probed = as_made_by.is_some() && {
            let tag = host
                .stages
                .first()
                .and_then(|stage| u32::from_str_radix(stage.shader.hash.get(..8)?, 16).ok());
            crate::indirect::record_check(list, (&buffer, at), tag.unwrap_or(u32::MAX))
        };
        #[cfg(not(feature = "diagnostics"))]
        let probed = false;
        if parts.is_some() || probed {
            // The clamp or the check bound a compute pipeline and root of
            // its own: both must be bound again.
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        let prepared = match class {
            Some(Indirect::Plain) => self.prepare_with(list, host, Feed::Vertices),
            Some(Indirect::Indexed) => self.prepare_with(list, host, Feed::Indexed),
            Some(Indirect::Mesh) => self.prepare_with(list, host, Feed::Mesh),
            Some(Indirect::Dispatch) => self.bind(list, host, true),
            None => false,
        };
        if !prepared {
            return refuse(format_args!("prepare failed"));
        }
        let program = match dispatch {
            true => host.stages.first().map(|stage| stage.shader.hash.as_str()),
            false => None,
        };
        if let Some(hash) = program {
            crate::shadow_atlas::restore_before_trace(list, self, hash);
        }
        #[cfg(feature = "diagnostics")]
        let mut watched = {
            let in_parts = parts.is_some();
            // Built only once the op is noted, as the listing has it.
            let bytes = || {
                let host_read = match in_parts {
                    true => Err(String::from(
                        "clamped into the scratch buffer in parts: not read",
                    )),
                    false => Ok((
                        buffer.clone(),
                        at,
                        format!("copy {} {}", records.id(), records.placement()),
                        span,
                    )),
                };
                let record_bytes = crate::capture::ByteView {
                    address: first_record,
                    len: span,
                    label: String::from("indirect arguments"),
                    note: format!(
                        "kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"
                    ),
                    host: host_read,
                };
                Some(record_bytes)
            };
            let pixel_step = match dispatch {
                true => super::issue::Pixels::Forget,
                false => super::issue::Pixels::Probed,
            };
            let parted = if in_parts { " in parts" } else { "" };
            self.watch(
                list,
                dispatch,
                Some(bytes),
                pixel_step,
                || format!("indirect kind {kind} max {max} at {first_record:#x}"),
                || {
                    format!(
                        "indirect kind {kind} max {max} stride {stride} at {first_record:#x}{parted}"
                    )
                },
            )
        };
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("indirect"));
        match &parts {
            Some(((root, word), part_signature)) => {
                // SAFETY: the list is open with the command's state set; the
                // scratch buffer lives as long as the list, the signature for
                // the run.
                unsafe {
                    for part in 0..crate::indirect::SPLIT {
                        let first_group = part * crate::indirect::PART;
                        list.list
                            .SetComputeRoot32BitConstant(*root, first_group, *word);
                        let record = at + u64::from(part) * crate::indirect::PART_BYTES;
                        list.list
                            .ExecuteIndirect(part_signature, 1, &buffer, record, None, 0);
                    }
                    list.list.SetComputeRoot32BitConstant(*root, 0, *word);
                }
                // The word was changed behind the sent-argument cache.
                self.on_list.forget(true, *root);
            }
            None => {
                let count_buffer = counter.as_ref().map(|(holder, _)| &holder.buffer);
                let count_offset = counter
                    .as_ref()
                    .map_or(0, |(holder, at)| holder.offset(*at));
                // SAFETY: the list is open with the command's state set; the
                // host copies live as long as the list, the signature for the
                // run.
                unsafe {
                    list.list.ExecuteIndirect(
                        &records_signature,
                        max,
                        &buffer,
                        at,
                        count_buffer,
                        count_offset,
                    )
                };
            }
        }
        #[cfg(feature = "diagnostics")]
        Self::recorded(list, &mut watched);
        if let Some(hash) = program {
            crate::shadow_atlas::unpack_after_denoise(list, self, hash);
        }
        #[cfg(feature = "diagnostics")]
        {
            let read = match parts {
                Some(_) => None,
                None => Some((first_record, span)),
            };
            self.settle(list, watched, Some(read));
        }
        if !dispatch {
            self.counts.draws += 1;
            return true;
        }
        self.counts.dispatches += 1;
        if list.is_compute() {
            crate::queues::record_hw_dispatch();
        }
        true
    }
}

/// Where a compute program takes the number of its first thread group
/// (`pegasus_shader::emit::USER_GROUP_BASE`): its user data's root
/// parameter and the dword within it.
pub(super) fn group_base(pipeline: &HostPipeline) -> Option<(u32, u32)> {
    if !pipeline.compute {
        return None;
    }
    let stage = pipeline.stages.first()?;
    let (param, _) = stage.user_data?;
    let wanted = pegasus_shader::RootType::Other(pegasus_shader::emit::USER_GROUP_BASE);
    let slot = stage
        .translated()
        .host
        .user_data
        .iter()
        .find(|word| word.root == wanted)?;
    Some((param, slot.index))
}

/// Command signatures made so far, by kind and stride.
type Signatures = Vec<(u32, u32, ID3D12CommandSignature)>;

fn known(signatures: &Signatures, kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    signatures
        .iter()
        .find(|(of, apart, _)| (*of, *apart) == (kind, stride))
        .map(|(_, _, signature)| signature.clone())
}

/// The command signature for single-argument records of `kind`, `stride`
/// bytes apart, with no root arguments and so no root signature. Every
/// thread keeps those it used, so the shared lock is taken only at its first
/// use of each.
fn command_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    thread_local! {
        static USED_HERE: std::cell::RefCell<Signatures> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(signature) = USED_HERE.with_borrow(|used| known(used, kind, stride)) {
        return Some(signature);
    }
    let signature = shared_signature(kind, stride)?;
    USED_HERE.with_borrow_mut(|used| used.push((kind, stride, signature.clone())));
    Some(signature)
}

/// [`command_signature`] from the signatures all threads share, made under the
/// lock the first time any thread asks.
fn shared_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static SHARED: std::sync::Mutex<Signatures> = std::sync::Mutex::new(Vec::new());
    let mut shared = SHARED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(signature) = known(&shared, kind, stride) {
        return Some(signature);
    }
    let only = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let layout = D3D12_COMMAND_SIGNATURE_DESC {
        NodeMask: 0,
        pArgumentDescs: &only,
        NumArgumentDescs: 1,
        ByteStride: stride,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: the layout names one argument and no root arguments.
    let outcome = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &layout,
            None::<&ID3D12RootSignature>,
            &mut made,
        )
    };
    if let Err(error) = outcome {
        once!(error = %error, kind, stride, "host command signature: refused");
        return None;
    }
    let fresh = made?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&fresh, kind);
    shared.push((kind, stride, fresh.clone()));
    Some(fresh)
}

/// Diagnostics: one-group-record dispatches by programs with a group base,
/// executed as made, by the [`crate::indirect::CountBound`] that let them; and
/// those split, by program hash.
#[cfg(feature = "diagnostics")]
static AS_MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static SPLIT_PROGRAMS: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> =
    std::sync::Mutex::new(None);

/// Diagnostics: counts one such dispatch, executed as made under `as_made_by`,
/// or split (`split`: its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(as_made_by: Option<crate::indirect::CountBound>, split: Option<&HostPipeline>) {
    if let Some(bound) = as_made_by {
        AS_MADE[bound as usize].fetch_add(1, Ordering::Relaxed);
    }
    let Some(pipeline) = split else {
        return;
    };
    let program = pipeline
        .stages
        .first()
        .map_or("?", |stage| stage.shader.hash.as_str());
    let mut programs = SPLIT_PROGRAMS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let programs = programs.get_or_insert_with(Default::default);
    if let Some(seen) = programs.get_mut(program) {
        *seen += 1;
    } else {
        programs.insert(program.to_owned(), 1);
    }
}

/// Diagnostics: the per-frame lines on those dispatches, and on the check of
/// the ones executed as made; the tallies start again from zero.
#[cfg(feature = "diagnostics")]
pub(super) fn split_report(frames: f64) {
    let per_frame = |n: u64| n as f64 / frames;
    let [cpu, writer, screen, unread] =
        std::array::from_fn(|bound| per_frame(AS_MADE[bound].swap(0, Ordering::Relaxed)));
    let as_made = cpu + writer + screen + unread;
    let taken = SPLIT_PROGRAMS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    let mut programs: Vec<(String, u64)> = taken.unwrap_or_default().into_iter().collect();
    // Most first, then by hash.
    programs.sort_by(|(left, many), (right, more)| more.cmp(many).then_with(|| left.cmp(right)));
    let split = per_frame(programs.iter().map(|(_, n)| n).sum());
    let kinds = programs.len();
    let mut busiest = String::new();
    for (rank, (program, n)) in programs
        .iter()
        .enumerate()
        .take_while(|(rank, _)| *rank < 16)
    {
        if rank > 0 {
            busiest.push_str(", ");
        }
        busiest.push_str(&format!("{program} {:.1}", per_frame(*n)));
    }
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {as_made:.1} executed \
         as the title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, \
         {screen:.1} by the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); \
         {split:.1} executed in two parts through our clamp pass ({kinds} programs), by program, most first: \
         {busiest}"
    );
    let [over, widest, program] = std::array::from_fn(|which| {
        crate::indirect::EXEMPT_ASKED[which].swap(0, Ordering::Relaxed)
    });
    let example = match over {
        0 => String::from("none"),
        _ => format!("{program:08x}"),
    };
    let over = per_frame(over);
    tracing::debug!(
        "  indirect records run unclamped yet asking over 65,535 groups along one axis (expected 0; such a \
         program belongs in indirect.rs OVER): {over:.1} per frame; widest x asked: {widest}; one program that \
         asked it: {example}"
    );
}
