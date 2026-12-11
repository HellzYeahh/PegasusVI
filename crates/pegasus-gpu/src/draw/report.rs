//! What the layer says about the commands a list records: the line each one
//! leaves for the device-removed report, the account of everything a
//! command binds for the timing run's slowest programs, where the memory it
//! reads lives, the trace of the first draws, and a view in a few words.
//! Only the device-removed line of a build without diagnostics is built
//! without `--features diagnostics`.
//!
//! Some of these words are read back: `crate::copystat::command_key` takes
//! a command line's head (its first word, and the first `[..]` before the
//! first `" | "`), and the sums by placement read the ` {mem ...}` that
//! ends it (`crate::copystat::command_took`, `HostList` timing notes).

use super::State;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
#[cfg(feature = "diagnostics")]
use {
    super::{Root, counts},
    crate::descriptor::View,
    pegasus_shader::{ResourceType, RootType},
    std::fmt::Write,
    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
};

/// The hash of the program translated as `code` among the stages of title
/// pipeline `pipeline`'s host pipeline; "?" when it is not one of them.
#[cfg(feature = "diagnostics")]
pub(super) fn program_of(pipeline: usize, code: &crate::pipeline::Translated) -> String {
    let stages =
        crate::pipeline::host_pipeline(pipeline as This).map_or(&[][..], |made| &made.stages[..]);
    match stages
        .iter()
        .find(|stage| std::ptr::eq(stage.translated(), code))
    {
        Some(stage) => stage.shader.hash.to_string(),
        None => "?".to_owned(),
    }
}

/// Two 32-bit words of `words` from `low` on, as the 64-bit number they
/// hold (low word first).
#[cfg(feature = "diagnostics")]
pub(super) fn wide(words: &[u32], low: usize) -> u64 {
    u64::from(words[low]) | u64::from(words[low + 1]) << 32
}

/// The view a table at heap address `table` holds `dwords` words in.
#[cfg(feature = "diagnostics")]
pub(super) fn entry(table: u64, dwords: u32) -> Option<View> {
    crate::descriptor::view(table + u64::from(dwords) * 4)
}

/// The description of the host texture made for title resource `resource`.
#[cfg(feature = "diagnostics")]
fn texture_desc(resource: usize) -> Option<D3D12_RESOURCE_DESC> {
    // SAFETY: the resource lives as long as the title's object.
    crate::resource::host_made(resource as This).map(|texture| unsafe { texture.GetDesc() })
}

/// A host copy in words: its title span, placement, the heap of its buffer,
/// and whether shaders' writes to it wait to be compared.
#[cfg(feature = "diagnostics")]
fn copy_words(copy: &crate::shadow::Shadow) -> String {
    let (start, len) = copy.span();
    let pending = if copy.writes_pending() {
        " (shader writes pending)"
    } else {
        ""
    };
    format!(
        "copy {start:#x}+{len:#x} {} {}{pending}",
        copy.placement(),
        crate::host::memory_kind_of(&copy.buffer)
    )
}

/// A host texture in words: dimension, size, mips, format and heap.
#[cfg(feature = "diagnostics")]
fn texture_words(resource: usize) -> Option<String> {
    let texture = crate::resource::host_made(resource as This)?;
    // SAFETY: as in `texture_desc`.
    let d = unsafe { texture.GetDesc() };
    let (dimension, width, height, layers) = (d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize);
    let (mips, format, heap) = (
        d.MipLevels,
        d.Format.0,
        crate::host::memory_kind_of(texture),
    );
    Some(format!(
        "texture dim {dimension} {width}x{height}x{layers} mips {mips} f{format} {heap}"
    ))
}

/// Whether a stage's program reads title memory by address
/// ([`pegasus_shader::emit::SLOT_MEMORY`]).
#[cfg(feature = "diagnostics")]
pub(super) fn reads_by_address(code: &crate::pipeline::Translated) -> bool {
    code.host
        .root_srvs
        .contains(&pegasus_shader::emit::SLOT_MEMORY)
}

/// Whether a stage's program picks buffers from the view heap by index
/// ([`pegasus_shader::emit::SLOT_STRIDES`]).
#[cfg(feature = "diagnostics")]
pub(super) fn picks_by_index(code: &crate::pipeline::Translated) -> bool {
    code.host
        .root_srvs
        .contains(&pegasus_shader::emit::SLOT_STRIDES)
}

/// The root views of `stage` below the ray-tracing structures' slots, as
/// (title parameter, the one of `kinds` for its kind): constant views, then
/// shader resource views, then unordered access views.
#[cfg(feature = "diagnostics")]
pub(super) fn root_views<'a, K: Copy + 'a>(
    stage: &'a crate::pipeline::host::Stage,
    kinds: [K; 3],
) -> impl Iterator<Item = (u8, K)> + 'a {
    [&stage.root_cbvs, &stage.root_srvs, &stage.root_uavs]
        .into_iter()
        .zip(kinds)
        .flat_map(|(views, kind)| views.iter().map(move |&(slot, _)| (slot, kind)))
        .filter(|&(slot, _)| slot < pegasus_shader::emit::sites::SLOT_RTAS)
}

/// Every root view parameter of `stage`, the ray-tracing structures' too:
/// constant views, then shader resource views, then unordered access views.
#[cfg(feature = "diagnostics")]
fn every_root_view(stage: &crate::pipeline::host::Stage) -> impl Iterator<Item = u8> + '_ {
    [&stage.root_cbvs, &stage.root_srvs, &stage.root_uavs]
        .into_iter()
        .flatten()
        .map(|&(slot, _)| slot)
}

/// The table entries a stage's program reads other than samplers.
#[cfg(feature = "diagnostics")]
pub(super) fn tables_read(
    code: &crate::pipeline::Translated,
) -> impl Iterator<Item = &pegasus_shader::UsedResource> {
    code.used
        .iter()
        .filter(|used| used.root == RootType::Table && used.kind != ResourceType::Sampler)
}

impl State {
    /// The host pipeline of the title's pipeline set last, once made.
    pub(super) fn bound_pipeline<'a>(&self) -> Option<&'a HostPipeline> {
        crate::pipeline::host_pipeline(self.pipeline as This)
    }

    /// The device-removed report's words for a command in a build without
    /// diagnostics (`HostList::note_program`): its kind, then the name of
    /// the pipeline it runs, made of its programs' names.
    #[cfg(not(feature = "diagnostics"))]
    pub(super) fn program_text(&self, command: &str) -> String {
        match self.bound_pipeline() {
            Some(pipeline) => format!("{command} {}", pipeline.name),
            None => command.to_owned(),
        }
    }
}

#[cfg(feature = "diagnostics")]
impl State {
    /// The heap address of the table bound at parameter `slot`, if a table
    /// is bound there.
    pub(super) fn table_bound(&self, compute: bool, slot: u8) -> Option<u64> {
        match self.argument(compute, slot) {
            Some(&Root::Table(table)) => Some(table),
            _ => None,
        }
    }

    /// The address and stored size of the root view at parameter `slot`.
    pub(super) fn root_view(&self, compute: bool, slot: u8) -> Option<(u64, u64)> {
        match self.argument(compute, slot) {
            Some(&Root::Address(address, size)) => Some((address, size)),
            _ => None,
        }
    }

    /// What the title last set at parameter `slot` of one side.
    fn argument(&self, compute: bool, slot: u8) -> Option<&Root> {
        self.roots_ref(compute).get(usize::from(slot))
    }

    /// The word a translated program gets for one dword of its user data:
    /// one the host works out, or what the title set.
    pub(super) fn user_word(&self, compute: bool, user: &pegasus_shader::emit::UserData) -> u32 {
        match user.root {
            RootType::Other(kind) => self.host_word(compute, kind, user.slot, user.dword, None),
            root => self.user_value(compute, user.slot, root, user.dword),
        }
    }

    /// The vertex buffers `pipeline` reads, then for an indexed draw the
    /// index buffer: (vertex slot, none for the index buffer; address;
    /// size).
    fn inputs_read<'state>(
        &'state self,
        pipeline: &'state HostPipeline,
        command: &str,
    ) -> impl Iterator<Item = (Option<usize>, u64, u32)> + 'state {
        let vertices = self
            .vertex
            .iter()
            .enumerate()
            .filter(|&(slot, input)| pipeline.slots & 1 << slot != 0 && input.address != 0)
            .map(|(slot, input)| (Some(slot), input.address, input.size));
        let indices =
            command
                .starts_with("indexed")
                .then_some((None, self.index.address, self.index.size));
        vertices.chain(indices)
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline; for a draw its targets, state, scissor
    /// and viewport; per stage the user data it gets (with the view at
    /// that heap index, if one is), the host addresses of its root views;
    /// the views its tables name and where the memory it reads lives.
    pub(super) fn op_text(&self, command: String, compute: bool) -> String {
        let Some(pipeline) = self.bound_pipeline() else {
            return command;
        };
        let mut line = format!("{command} {}", pipeline.name);
        if !compute {
            self.say_draw_setup(&mut line, pipeline);
        }
        let host_views = self.view_heap().and_then(|heap| heap.host());
        for stage in &pipeline.stages {
            let _ = write!(line, " | {}:", stage.shader.hash);
            for user in &stage.translated().host.user_data {
                let word = self.user_word(compute, user);
                let _ = write!(line, " u{}={word:#x}", user.index);
                let index = if user.root == RootType::Table {
                    word / 32
                } else {
                    word
                };
                if let Some(held) = host_views.and_then(|heap| heap.describe_slot(index)) {
                    let _ = write!(line, " [heap {index}: {held}]");
                }
            }
            for slot in every_root_view(stage) {
                if let Some((address, _)) = self.root_view(compute, slot) {
                    let host = crate::shadow::find(address, 1)
                        .map(|copy| (copy.gpu(address), copy.left(address)));
                    let _ = write!(line, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(line, " tables {:?}", self.reads(compute));
        let _ = write!(
            line,
            " {{mem {}}}",
            self.placements(&command, compute).join(",")
        );
        // The timing run's slowest programs: everything they bind, in its
        // report (`crate::copystat::where_wanted`).
        let timing = crate::host::timing_run();
        if timing && let Some(key) = crate::copystat::where_wanted(&line) {
            crate::copystat::where_note(key, self.where_text(&command, compute));
        }
        line
    }

    /// A draw's part of [`State::op_text`]: what it draws into, the
    /// pipeline's state, and the title's first scissor and viewport. (The
    /// title draws what it sees through a portal, a window seen from inside
    /// a room, under the portal's rectangle; the listing did not say which
    /// draws those are.)
    fn say_draw_setup(&self, line: &mut String, pipeline: &HostPipeline) {
        let target = |resource: usize| {
            texture_desc(resource)
                .map(|d| format!("{resource:#x} {}x{} f{}", d.Width, d.Height, d.Format.0))
        };
        let colour: Vec<String> = self
            .targets
            .colour
            .iter()
            .filter_map(|&resource| target(resource))
            .collect();
        let depth = target(self.targets.depth);
        let _ = write!(
            line,
            " targets {colour:?} depth {depth:?} state [{}]",
            pipeline.state
        );
        if let Some(r) = self.fixed.first_scissor() {
            let _ = write!(
                line,
                " scissor [{} {} {} {}]",
                r.left, r.top, r.right, r.bottom
            );
        }
        if let Some(v) = self.fixed.first_viewport() {
            let _ = write!(
                line,
                " viewport [{} {} {} {} depth {}..{}]",
                v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
            );
        }
    }

    /// The heap kind of the element stride table of the bound view heap
    /// ([`pegasus_shader::emit::SLOT_STRIDES`]).
    pub(super) fn strides_heap(&self) -> Option<String> {
        let table = self.view_heap()?.host()?.strides_buffer()?;
        Some(crate::host::memory_kind_of(table))
    }

    /// The timing run's account of all a command binds, for its report on
    /// the slowest programs. First the command: a dispatch's group counts
    /// (an indirect one's arguments come from the card as it runs, and are
    /// not read). Then per stage: whether it may store; each root view and
    /// each view its tables name, with the title range, the range of the
    /// host copy, its placement ([`crate::shadow::Shadow::placement`]) and
    /// the heap of its buffer, or a texture's size and heap; our directory
    /// of title memory and stride table if the program uses them. Last, a
    /// draw's vertex and index buffers and its targets.
    pub(super) fn where_text(&self, command: &str, compute: bool) -> String {
        let Some(pipeline) = self.bound_pipeline() else {
            return format!("{command}: no host pipeline");
        };
        let mut account = format!("{command} {}", pipeline.name);
        for stage in &pipeline.stages {
            let code = stage.translated();
            let _ = write!(
                account,
                " | {}: stores {} stores-by-address {}",
                stage.shader.hash, code.writes, code.writes_by_address
            );
            if reads_by_address(code) {
                let _ = write!(
                    account,
                    "; reads title memory by address: {}",
                    crate::memory::placement_text()
                );
            }
            if picks_by_index(code) {
                let strides = self.strides_heap().unwrap_or_else(|| "none".into());
                let _ = write!(
                    account,
                    "; picks buffers from the view heap by index (any buffer view of the heap; not listed), stride table {strides}"
                );
            }
            for (slot, what) in root_views(stage, ["cbv", "srv", "uav (written)"]) {
                let _ = match self.root_view(compute, slot) {
                    Some((address, size)) => {
                        let copy = crate::shadow::find(address, 1);
                        let host = copy.map_or_else(|| "no copy".into(), |copy| copy_words(&copy));
                        write!(
                            account,
                            "; root {slot} {what} {address:#x} size {size:#x}: {host}"
                        )
                    }
                    None => write!(account, "; root {slot} {what} not set"),
                };
            }
            for used in tables_read(code) {
                let (slot, dwords, kind) = (used.slot, used.table_offset_dwords, used.kind);
                let Some(table) = self.table_bound(compute, slot) else {
                    let _ = write!(account, "; table {slot}+{dwords} {kind:?} not set");
                    continue;
                };
                let shown = entry(table, dwords);
                let written = matches!(shown, Some(View::Unordered(..) | View::Placed(true, ..)));
                let what = entry_words(shown.as_ref());
                let marked = if written { " (written)" } else { "" };
                let _ = write!(account, "; table {slot}+{dwords} {kind:?}{marked}: {what}");
            }
        }
        if !compute {
            for (input, address, size) in self.inputs_read(pipeline, command) {
                let copy = crate::shadow::find(address, u64::from(size.max(1)));
                let host = copy.map_or_else(|| "no copy".into(), |copy| copy_words(&copy));
                let _ = match input {
                    Some(slot) => write!(
                        account,
                        "; vertex {slot} {address:#x} size {size:#x}: {host}"
                    ),
                    None => write!(account, "; index {address:#x} size {size:#x}: {host}"),
                };
            }
            for &resource in &self.targets.colour {
                if let Some(words) = texture_words(resource) {
                    let _ = write!(account, "; target {words}");
                }
            }
            if let Some(words) = texture_words(self.targets.depth) {
                let _ = write!(account, "; depth {words}");
            }
        }
        account
    }

    /// Where the buffer memory a command reads lives, each word once, for
    /// the timing run's sums by placement (`crate::copystat`): our own
    /// buffers' places for a program that reads title memory by address,
    /// keeps fault notes or picks buffers by index; then for its root
    /// views, the buffer views of its tables, and a draw's vertex and index
    /// buffers, each host copy's [`crate::shadow::Shadow::placement`], with
    /// "up" for a table's constant view (filled in scratch memory, or on
    /// the card behind flights). Views picked from the heap by index are
    /// not looked at.
    pub(super) fn placements(&self, command: &str, compute: bool) -> Vec<&'static str> {
        let Some(pipeline) = self.bound_pipeline() else {
            return Vec::new();
        };
        let mut found: Vec<&'static str> = Vec::new();
        let mut note = |word: &'static str| {
            if !found.contains(&word) {
                found.push(word);
            }
        };
        for stage in &pipeline.stages {
            let code = stage.translated();
            if reads_by_address(code)
                && let Some(in_pc) = crate::memory::directory_in_system_memory()
            {
                note(if in_pc { "dir-pc" } else { "dir-card" });
            }
            if code
                .host
                .root_uavs
                .contains(&pegasus_shader::emit::SLOT_FAULTS)
            {
                note("faults-pc");
            }
            if picks_by_index(code)
                && self
                    .strides_heap()
                    .is_some_and(|heap| heap.contains("PC memory"))
            {
                note("strides-pc");
            }
            for slot in every_root_view(stage) {
                if let Some((address, _)) = self.root_view(compute, slot)
                    && let Some(copy) = crate::shadow::find(address, 1)
                {
                    note(copy.placement());
                }
            }
            for used in tables_read(code) {
                let Some(table) = self.table_bound(compute, used.slot) else {
                    continue;
                };
                match entry(table, used.table_offset_dwords) {
                    Some(View::Constant(..)) => note("up"),
                    Some(other) => {
                        if let Some((copy, _, _)) = crate::descriptor::host::buffer_copy(&other) {
                            note(copy.placement());
                        }
                    }
                    None => {}
                }
            }
        }
        if !compute {
            for (_, address, size) in self.inputs_read(pipeline, command) {
                if let Some(copy) = crate::shadow::find(address, u64::from(size.max(1))) {
                    note(copy.placement());
                }
            }
        }
        found
    }

    /// The first draws, at debug level (and every draw of a frame the
    /// listing names): what they bind and read. Each line also goes to the
    /// frame's traced draws ([`counts::trace`]).
    pub(super) fn trace(&self, command: &str, count: u32, first: u32) {
        static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let in_listing = crate::capture::listed(crate::queue::presented() + 1);
        let logged = in_listing || LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64;
        let line = self.trace_line(command, count, first);
        if logged {
            tracing::debug!("draw {line}");
        }
        counts::trace(line);
    }

    /// The line [`State::trace`] gives a draw.
    pub(super) fn trace_line(&self, command: &str, count: u32, first: u32) -> String {
        let colour: Vec<String> = self
            .targets
            .colour
            .iter()
            .filter_map(|&resource| texture_desc(resource))
            .map(|d| format!("{}x{} f{}", d.Width, d.Height, d.Format.0))
            .collect();
        let input = self.vertex[0];
        format!(
            "{command} {count} from {first} topology {} pipeline {:#x} targets {colour:?} vb {:#x}+{} stride {} reads {:?}",
            self.fixed.topology(),
            self.pipeline,
            input.address,
            input.size,
            input.stride,
            self.reads(false)
        )
    }

    /// What a command's programs read, one line per resource they use.
    pub(super) fn reads(&self, compute: bool) -> Vec<String> {
        let Some(pipeline) = self.bound_pipeline() else {
            return vec!["no host pipeline".into()];
        };
        let mut lines = Vec::new();
        for stage in &pipeline.stages {
            for used in &stage.translated().used {
                let what = match (used.root, self.table_bound(compute, used.slot)) {
                    (RootType::Table, Some(table)) => {
                        describe(entry(table, used.table_offset_dwords).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                lines.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, used.kind, used.slot, used.table_offset_dwords
                ));
            }
        }
        lines
    }
}

/// What the timing run's account says of a table entry's view: constants
/// (read from scratch), a buffer view with its host copy, a texture, or the
/// view in a few words.
#[cfg(feature = "diagnostics")]
fn entry_words(shown: Option<&View>) -> String {
    let Some(view) = shown else {
        return "no view".into();
    };
    if let View::Constant(start, size) = view {
        return format!("constants {start:#x} size {size:#x} (scratch: up)");
    }
    if let Some((copy, start, len)) = crate::descriptor::host::buffer_copy(view) {
        return format!("buffer {start:#x} size {len:#x}: {}", copy_words(&copy));
    }
    let texture = match *view {
        View::Shader(resource, _) | View::Unordered(resource, ..) => texture_words(resource),
        _ => None,
    };
    texture.unwrap_or_else(|| describe(shown))
}

/// A view in a few words.
#[cfg(feature = "diagnostics")]
pub(super) fn describe(shown: Option<&View>) -> String {
    let texture = |resource: usize| {
        texture_desc(resource).map(|d| {
            let named = resource as This;
            format!(
                "{}x{} f{} flags {:#x} of {named:?}",
                d.Width, d.Height, d.Format.0, d.Flags.0
            )
        })
    };
    let Some(view) = shown else {
        return "no view".into();
    };
    let range = || crate::descriptor::host::buffer_range(view);
    match view {
        // A ray-tracing structure (dimension 11): where it is.
        View::Shader(0, Some(words)) if words[1] == 11 => {
            format!("structure at {:#x}", wide(words, 4))
        }
        View::Shader(owner, _) => {
            texture(*owner).unwrap_or_else(|| format!("buffer {:?}", range()))
        }
        View::Unordered(resource, ..) => match texture(*resource) {
            Some(words) => format!("uav texture {words}"),
            None => format!("uav resource {resource:#x} buffer {:?}", range()),
        },
        View::Placed(unordered, resource, words) => {
            let (dimension, width, height) = (resource[0], wide(resource, 4), resource[6]);
            let (format, layout, memory) = (resource[8], resource[11], wide(words, 10));
            format!(
                "placed uav={unordered} dim {dimension} {width}x{height} f{format} layout {layout:#x} at {memory:#x}"
            )
        }
        // Four floats, as the constants of a colour rectangle hold them,
        // read through the kernel rather than in place.
        &View::Constant(address, size)
            if size >= 16 && crate::texture::committed(address as *const u8, 16) =>
        {
            let mut raw = [0u8; 16];
            crate::host::read_into(address as *const u8, &mut raw);
            let floats: [f32; 4] = std::array::from_fn(|i| {
                let at = 4 * i;
                f32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
            });
            format!("Constant({address:#x}, {size}) {floats:?}")
        }
        other => format!("{other:?}").chars().take(60).collect(),
    }
}
