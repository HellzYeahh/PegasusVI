//! A pipeline's bind on the host list before a draw or dispatch: the view
//! and sampler heaps, the root signature and the pipeline state, then for
//! each stage of the pipeline what its translated program reads: the table
//! lists, the user-data words, and every root view, the title's and ours.
//!
//! A `false` from here drops the draw or dispatch: something it reads could
//! not be given to it.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use pegasus_shader::{
    RootType,
    emit::{self, sites},
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ID3D12DescriptorHeap,
};
use windows::core::Interface;

use super::sent::{Arg, HeldArgs};
use super::{CAST_DIRTY, CAST_USE, FindAnswers, PROGRAM_STORES, Root, Seeker, State, UploadBlock};
use crate::askwhy::{self, Ask};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, Stage};
use crate::shadow::{self, Shadow};
use crate::{cardzones, rt};
#[cfg(feature = "diagnostics")]
use crate::{
    descriptor::host::{buffer_null_notes, drawstat},
    nullviews,
};

/// A root view slot a translated program reads, by who fills it.
enum ReadSlot {
    /// Ours: the directory of title memory by address.
    Memory,
    /// Ours: the host top level for structure view `k`.
    Structure(u32),
    /// Ours: the stage's table lists.
    Tables,
    /// Ours: the bound view heap's element strides.
    Strides,
    /// Ours: the bound view heap's raw view shifts.
    Shifts,
    /// The title's root constant buffer or shader resource view.
    Title,
}

impl ReadSlot {
    /// Our slots are all shader resource views; a constant buffer view is
    /// always the title's.
    fn of(slot: u8, srv: bool) -> Self {
        if !srv {
            Self::Title
        } else if slot == emit::SLOT_MEMORY {
            Self::Memory
        } else if sites::is_rtas_slot(slot) {
            Self::Structure(u32::from(slot - sites::SLOT_RTAS))
        } else if slot == emit::SLOT_TABLES {
            Self::Tables
        } else if slot == emit::SLOT_STRIDES {
            Self::Strides
        } else if slot == emit::SLOT_SHIFTS {
            Self::Shifts
        } else {
            Self::Title
        }
    }
}

/// A root unordered access view slot a translated program writes, by who
/// fills it.
enum WriteSlot {
    /// Ours: the positions' pool, or a structure view's instance array.
    Positions,
    /// Ours: comparison mode's counters (`crate::rt`).
    Counters,
    /// Ours: where shaders note the pages they found empty.
    Faults,
    /// The title's.
    Title,
}

impl WriteSlot {
    fn of(slot: u8) -> Self {
        if rt::is_positions_slot(slot) {
            Self::Positions
        } else if slot == sites::SLOT_RT_COUNTS {
            Self::Counters
        } else if slot == emit::SLOT_FAULTS {
            Self::Faults
        } else {
            Self::Title
        }
    }
}

/// What a stage's root views are bound from besides the title's roots.
struct Ours<'a> {
    stage: &'a Stage,
    /// Title memory by address, for a program that reads it so.
    memory: Option<crate::memory::Ready>,
    /// The one-view table of the stage's table lists.
    lists: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// What the shader stores is copied back into title memory.
    writes: bool,
    /// The instance array of each structure view's host top level, from the
    /// same look-up as the top level.
    arrays: [Option<u64>; sites::RTAS_VIEWS as usize],
}

impl State {
    /// Binds `pipeline` on `list` with the compute or the graphics roots.
    /// False: the draw or dispatch must be dropped.
    pub(crate) fn bind(&mut self, list: &HostList, pipeline: &HostPipeline, compute: bool) -> bool {
        let _zone = pegasus_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // A pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left state of its own on the list.
        let state_left = list.plane_pass_state_left();
        if state_left {
            self.forget_host_state(list);
        }
        let by_pipeline = compute || cardzones::draws_by_pipeline();
        if by_pipeline {
            cardzones::mark(list, pipeline.pso.as_raw() as u64, || {
                cardzones::pipeline(pipeline)
            });
        } else {
            cardzones::mark(list, self.targets.zone | 2, || self.targets_name());
        }
        if crate::diag_snapshot::is_recording() {
            self.record_forensic_bind(list, pipeline, compute);
        }
        if CAST_DIRTY.replace(false) {
            CAST_USE.with_borrow_mut(|cast| cast.restart());
        }
        #[cfg(feature = "diagnostics")]
        self.watch_picks(pipeline, compute);
        self.bind_host_objects(list, pipeline, compute);
        for stage in &pipeline.stages {
            if !self.bind_stage(list, stage, compute) {
                return false;
            }
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|cast| cast.read_and_written) {
            crate::formatviews::both_ways(&pipeline.name);
        }
        true
    }

    /// Cold-path metadata capture for the 1-frame `F10` forensic GPU Pass X-Ray.
    #[cold]
    #[inline(never)]
    fn record_forensic_bind(&self, list: &HostList, pipeline: &HostPipeline, compute: bool) {
        use crate::diag_snapshot::passes::{TargetInfo, shaders_of_pipeline};
        let target_info = |guest_addr: usize| -> Option<TargetInfo> {
            let res = crate::resource::host_resource(guest_addr as This)?;
            // SAFETY: live host D3D12 resource.
            let desc = unsafe { res.GetDesc() };
            Some(TargetInfo {
                format: crate::diag_snapshot::passes::dxgi_format_name(desc.Format),
                format_id: desc.Format.0,
                width: desc.Width as u32,
                height: desc.Height,
            })
        };

        let render_targets: Vec<TargetInfo> = if compute {
            Vec::new()
        } else {
            self.targets
                .colour
                .iter()
                .filter_map(|&addr| target_info(addr))
                .collect()
        };
        let depth_target = if compute || self.targets.depth == 0 {
            None
        } else {
            target_info(self.targets.depth)
        };
        let mut uavs: Vec<TargetInfo> = Vec::new();
        if compute {
            let mut seen_addrs: [usize; 8] = [0; 8];
            let mut seen_n = 0usize;
            for root in self.roots_ref(true) {
                if let Root::Table(table) = *root
                    && table != 0
                {
                    for slot in 0u64..32 {
                        let addr = table.wrapping_add(slot * 32);
                        if let Some(crate::descriptor::View::Unordered(r, _, _)) =
                            crate::descriptor::view(addr)
                            && r != 0
                            && !seen_addrs[..seen_n].contains(&r)
                            && let Some(info) = target_info(r)
                        {
                            seen_addrs[seen_n] = r;
                            seen_n += 1;
                            uavs.push(info);
                            if seen_n >= 8 {
                                break;
                            }
                        }
                    }
                    if seen_n >= 8 {
                        break;
                    }
                }
            }
        }
        let shaders = shaders_of_pipeline(pipeline);
        cardzones::set_current_forensic_meta(list, |m| {
            if m.shaders.is_empty() {
                m.shaders = shaders;
            }
            if !render_targets.is_empty() && m.render_targets.is_empty() {
                m.render_targets = render_targets;
            }
            if m.depth_target.is_none() {
                m.depth_target = depth_target;
            }
            if !uavs.is_empty() && m.uav_targets.is_empty() {
                m.uav_targets = uavs;
            }
        });
    }

    /// The descriptor heaps, root signature and pipeline state, each set only
    /// when the host list has another. The heaps come first: a root signature
    /// that indexes heaps directly must be set after them.
    fn bind_host_objects(&mut self, list: &HostList, pipeline: &HostPipeline, compute: bool) {
        if self.host_heaps != self.heaps {
            let mut given: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut given_n = 0;
            let bound = self.heaps.iter().filter(|&&h| h != 0);
            for host in bound.filter_map(|&h| crate::descriptor::heap(h as This).host()) {
                list.keep(&host.heap);
                if let Some(place) = given.get_mut(given_n) {
                    *place = Some(host.heap.clone());
                    given_n += 1;
                }
            }
            if !list.coalesce.push_descriptor_heaps(list, &given[..given_n]) {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { list.d3d_list().SetDescriptorHeaps(&given[..given_n]) };
            }
            self.host_heaps = self.heaps;
            // New heaps unset the root signatures.
            self.host_roots = [0; 2];
        }
        self.bind_root_if_changed(compute, pipeline.root.as_raw() as usize, || {
            if !list
                .coalesce
                .push_root_signature(list, compute, &pipeline.root)
            {
                let cmd = list.d3d_list();
                // SAFETY: an open list and a live root signature.
                unsafe {
                    match compute {
                        true => cmd.SetComputeRootSignature(&pipeline.root),
                        false => cmd.SetGraphicsRootSignature(&pipeline.root),
                    }
                }
            }
        });
        // By host object: a title pipeline released and another made at
        // its address is another host pipeline.
        let pso = pipeline.pso.as_raw() as usize;
        if self.host_pipeline == pso {
            return;
        }
        if !list.coalesce.push_pipeline_state(list, &pipeline.pso) {
            // SAFETY: an open list and a live pipeline.
            unsafe { list.d3d_list().SetPipelineState(&pipeline.pso) };
        }
        self.host_pipeline = pso;
        if self.first_in_list(list.id(), pso) {
            list.used_pipeline_arc(&pipeline.name);
            // The title may release the pipeline before it submits the list.
            list.keep_pair(&pipeline.pso, &pipeline.root);
        }
    }

    /// Whether host pipeline `pso` is set for the first time in list
    /// `list_id`; the set is emptied when another list comes.
    fn first_in_list(&mut self, list_id: u64, pso: usize) -> bool {
        if self.kept_list_id != list_id {
            self.kept_list_id = list_id;
            self.kept_pipelines.clear();
        }
        self.kept_pipelines.insert(pso)
    }

    /// One stage of the pipeline: its table lists, user data and root views.
    fn bind_stage(&mut self, list: &HostList, stage: &Stage, compute: bool) -> bool {
        let code = stage.translated();
        let Stage {
            bind_plan: plan,
            shader: title_shader,
            walks_by_sites: walks_listed,
            heap_holds_structures: heap_structures,
            ..
        } = stage;
        let hash = &title_shader.hash;
        let (by_address, traces) = (plan.reads_memory, plan.traces_structures);
        // Diagnostics, with the fed heap's check: what the stage's roots and
        // tables ask of the fed heap is this program's (for the whole stage).
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Binding::stage(title_shader.stage, hash);
        #[cfg(feature = "diagnostics")]
        if by_address || traces {
            crate::bvh::walker_bound(hash);
        }
        if *walks_listed {
            rt::walks_bound(hash);
        }
        // Structures picked from the view heap are kept for the list, or the
        // dispatch is dropped before the host side is ready.
        if *heap_structures && !rt::heap_structures(list, hash) {
            return false;
        }
        // Title memory read by address with no host structure traced: the
        // console's own structures, which nothing builds.
        if by_address && !traces {
            rt::walks_unbuilt(hash);
        }
        let (lists, listed) = self.stage_tables(list, stage, code, compute);
        let lists_failed = listed.iter().any(|&(_, offset)| offset == u32::MAX);
        if lists_failed {
            once!(
                "draw: dropped, the lists of its tables were not made (an undescribed table, or no scratch \
                 memory or free slot left)"
            );
            return false;
        }
        let writes = code.writes;
        let memory = match by_address {
            false => None,
            // A shader that stores only through its views has no title
            // memory by address copied back (each list compared GBs a frame
            // on the CPU when every one was).
            true => match self.memory_ready(list, compute, writes && code.writes_by_address) {
                Some(ready) => Some(ready),
                None => {
                    once!(
                        "draw: dropped, its shader reads title memory by address and no view heap holds its views"
                    );
                    return false;
                }
            },
        };
        if let Some((param, dwords)) = stage.user_data {
            self.user_data(
                list,
                code,
                compute,
                (param, dwords),
                &listed,
                memory.as_ref(),
            );
        }
        self.scratch.table_dwords = listed;
        let mut ours = Ours {
            stage,
            memory,
            lists,
            writes,
            arrays: [None; sites::RTAS_VIEWS as usize],
        };
        let reads = [(&stage.root_cbvs, false), (&stage.root_srvs, true)];
        for (slot, param, srv) in reads
            .into_iter()
            .flat_map(|(views, srv)| views.iter().map(move |&(s, p)| (s, p, srv)))
        {
            if !self.bind_read(list, &mut ours, slot, param, srv, compute) {
                return false;
            }
        }
        for &(slot, param) in &stage.root_uavs {
            if !self.bind_write(list, &ours, slot, param, compute) {
                return false;
            }
        }
        true
    }

    /// The stage's tables: through lists for a program that reads a view
    /// descriptor through a table (`t<SLOT_TABLES>`, the one-view table
    /// returned), else bound as tables. With them, the user-data words of
    /// the listed tables by root parameter (taken from the scratch vectors;
    /// a `u32::MAX` offset: a list could not be made).
    fn stage_tables(
        &mut self,
        list: &HostList,
        stage: &Stage,
        code: &crate::pipeline::Translated,
        compute: bool,
    ) -> (Option<D3D12_GPU_DESCRIPTOR_HANDLE>, Vec<(u8, u32)>) {
        let table_used = &stage.bind_plan.table_entries;
        PROGRAM_STORES.set(code.writes);
        #[cfg(feature = "diagnostics")]
        nullviews::start_command();
        let mut listed = std::mem::take(&mut self.scratch.table_dwords);
        listed.clear();
        let lists = if stage.bind_plan.tables_by_list {
            let view = self.table_lists(list, code, &stage.bind_plan, compute, &mut listed);
            if view.is_none() {
                // One word no list was made for drops the stage.
                listed.clear();
                listed.push((0, u32::MAX));
            }
            view
        } else {
            #[cfg(feature = "diagnostics")]
            if !table_used.is_empty() {
                drawstat::add(drawstat::LIST_NONE, 1);
            }
            self.sampler_tables(list, table_used, compute);
            None
        };
        #[cfg(feature = "diagnostics")]
        nullviews::end(stage.shader.stage, &stage.shader.hash);
        PROGRAM_STORES.set(true);
        (lists, listed)
    }

    /// The stage's user-data words, set as root constants at `param`.
    fn user_data(
        &mut self,
        list: &HostList,
        code: &crate::pipeline::Translated,
        compute: bool,
        (param, dwords): (u32, u32),
        made: &[(u8, u32)],
        memory: Option<&crate::memory::Ready>,
    ) {
        let n = dwords as usize;
        // Most stages fit on the stack; a longer one borrows the scratch
        // vector and gives it back.
        let mut on_stack = [0u32; 64];
        let mut spilled = (n > on_stack.len()).then(|| {
            let mut spill = std::mem::take(&mut self.scratch.user_words);
            spill.clear();
            spill.resize(n, 0);
            spill
        });
        let words: &mut [u32] = match spilled.as_mut() {
            Some(words) => words,
            None => &mut on_stack[..n],
        };
        for entry in &code.host.user_data {
            let word = match entry.root {
                RootType::Other(emit::USER_VIEW_BIAS) => {
                    let roots = if compute {
                        &self.compute
                    } else {
                        &self.graphics
                    };
                    view_bias(
                        roots,
                        &self.handed_uploads,
                        entry.slot,
                        Some(&mut self.finds),
                    )
                }
                RootType::Other(kind) => {
                    self.host_word(compute, kind, entry.slot, entry.dword, memory)
                }
                RootType::Table => match made.iter().find(|&&(slot, _)| slot == entry.slot) {
                    Some(&(_, offset)) => offset,
                    None => self.user_value(compute, entry.slot, entry.root, entry.dword),
                },
                _ => self.user_value(compute, entry.slot, entry.root, entry.dword),
            };
            words[entry.index as usize] = word;
        }
        // SAFETY: an open list; `words` covers the parameter.
        unsafe { self.on_list.constants(list, compute, param, words) };
        if let Some(words) = spilled {
            self.scratch.user_words = words;
        }
    }

    /// A root constant buffer or shader resource view the program reads.
    fn bind_read(
        &mut self,
        list: &HostList,
        ours: &mut Ours<'_>,
        slot: u8,
        param: u32,
        srv: bool,
        compute: bool,
    ) -> bool {
        let hash = &ours.stage.shader.hash;
        // SAFETY (every `set` below): an open list; what is bound lives as
        // long as the process, or while the list holds it.
        match ReadSlot::of(slot, srv) {
            ReadSlot::Memory => {
                if let Some(directory) = ours.memory.as_ref().map(|m| m.directory) {
                    unsafe { self.on_list.set(list, compute, param, Arg::Srv, directory) };
                }
            }
            ReadSlot::Structure(k) => {
                let user = ours.stage.bind_plan.structure_user[k as usize];
                let title =
                    user.and_then(|(at, dword)| self.structure_view_address(compute, at, dword));
                let Some((top, instances)) = rt::structure(list, title, hash, k) else {
                    return false;
                };
                // For `u<SLOT_INSTANCES + k>`.
                ours.arrays[k as usize] = Some(instances);
                unsafe { self.on_list.set(list, compute, param, Arg::Srv, top) };
            }
            ReadSlot::Tables => {
                if let Some(table) = ours.lists {
                    unsafe {
                        self.on_list
                            .set(list, compute, param, Arg::Table, table.ptr)
                    };
                }
            }
            ReadSlot::Strides => match self.heap_buffers(list) {
                Some(table) => unsafe { self.on_list.set(list, compute, param, Arg::Srv, table) },
                None => {
                    once!("view heap: none is bound, yet a shader picks buffers by index from it")
                }
            },
            ReadSlot::Shifts => match self.view_shifts(list) {
                Some(table) => unsafe { self.on_list.set(list, compute, param, Arg::Srv, table) },
                None => once!("view heap: none bound, a shader reads buffers by place in it"),
            },
            ReadSlot::Title => {
                return self.bind_title_read(list, ours.stage, slot, param, srv, compute);
            }
        }
        true
    }

    /// A root view of the title's that the program reads.
    fn bind_title_read(
        &mut self,
        list: &HostList,
        stage: &Stage,
        slot: u8,
        param: u32,
        srv: bool,
        compute: bool,
    ) -> bool {
        let set = self.roots_ref(compute).get(usize::from(slot));
        let Some(&Root::Address(title, size)) = set else {
            once!(slot, "root view: unset by the title, yet a shader reads it");
            // Undefined: a shader resource view reads zeros.
            return !srv || bind_root_srv(&mut self.on_list, list, None, param, compute);
        };
        match srv {
            true => self.bind_title_srv(list, stage, (slot, param), (title, size), compute),
            false => {
                self.bind_title_cbv(list, param, (title, size), compute);
                true
            }
        }
    }

    /// The title's root SRV at `title` (`size` from the engine's setter).
    fn bind_title_srv(
        &mut self,
        list: &HostList,
        stage: &Stage,
        (slot, param): (u8, u32),
        (title, size): (u64, u64),
        compute: bool,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        nullviews::forget_note();
        // The program adds the bytes a raw view begins early by.
        let at = self.root_srv(list, title, size, stage.bind_plan.slot_biased(slot));
        let given = bind_root_srv(&mut self.on_list, list, at, param, compute);
        #[cfg(feature = "diagnostics")]
        if given {
            nullviews::root_made(stage.shader.stage, &stage.shader.hash);
        }
        given
    }

    /// The title's root CBV at `title`: inside a block the list handed out,
    /// the block's bytes where they lie on 256 bytes; else the host address
    /// [`cbv_address`] gives. Nothing is bound without one.
    fn bind_title_cbv(
        &mut self,
        list: &HostList,
        param: u32,
        (title, size): (u64, u64),
        compute: bool,
    ) {
        let block = self.upload_view(list, title);
        let in_block = block.map(|bytes| bytes.2).filter(|&at| at % 256 == 0);
        if let Some(at) = in_block.or_else(|| cbv_address(list, &mut self.finds, title, size)) {
            // SAFETY: an open list; the address is in live memory.
            unsafe { self.on_list.set(list, compute, param, Arg::Cbv, at) };
        }
    }

    /// A root unordered access view the program writes.
    fn bind_write(
        &mut self,
        list: &HostList,
        ours: &Ours<'_>,
        slot: u8,
        param: u32,
        compute: bool,
    ) -> bool {
        // SAFETY (every `set` below): an open list; what is bound lives as
        // long as the process, or while the list holds it.
        match WriteSlot::of(slot) {
            WriteSlot::Positions => {
                // Structure view k's instance array (a replacement that
                // declares positions), or the positions' pool.
                let target = match rt::instances_view(slot) {
                    Some(k) => ours.arrays[k],
                    None => rt::pool(),
                };
                let Some(target) = target else {
                    once!(
                        slot,
                        "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)"
                    );
                    return false;
                };
                unsafe { self.on_list.set(list, compute, param, Arg::Uav, target) };
            }
            WriteSlot::Counters => {
                let Some(counters) = rt::counters() else {
                    return false;
                };
                unsafe { self.on_list.set(list, compute, param, Arg::Uav, counters) };
            }
            WriteSlot::Faults => {
                if let Some(faults) = ours.memory.as_ref().map(|m| m.faults) {
                    unsafe { self.on_list.set(list, compute, param, Arg::Uav, faults) };
                }
            }
            WriteSlot::Title => {
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Address(at, _)) => Some(at),
                    _ => {
                        once!(
                            slot,
                            "root view: a shader writes through one the title did not set"
                        );
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                nullviews::forget_note();
                if !self.root_uav(list, address, param, compute, ours.writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                nullviews::root_made(ours.stage.shader.stage, &ours.stage.shader.hash);
            }
        }
        true
    }

    /// Binds a root UAV as a one-view table: a raw unordered access view of
    /// the host copy of the title buffer at `address` (from there to its
    /// end), or a null view without an address or a copy shaders can write.
    /// The list keeps one slot per heap and address and the copy it showed;
    /// later binds bring that copy up to date. With `writes`, what the
    /// shader stored is copied back into title memory when the list has run.
    /// False: the draw must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the copy
    /// back cover all that is left of the title's buffer.
    pub(super) fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            bound => Some(crate::descriptor::heap(bound as This)),
        };
        let Some((heap, host)) = heap.and_then(|heap| Some((heap, heap.host()?))) else {
            once!("draw: dropped, its root UAV needs a view heap and none is bound");
            return false;
        };
        let key = (std::ptr::from_ref(heap).addr(), address.unwrap_or(0), 0);
        let (slot, shown) = match self.root_uav_slots.get(&key) {
            Some((slot, copy)) => (*slot, address.zip(copy.clone())),
            None => {
                let shown = address.and_then(|at| writable_copy(at).map(|copy| (at, copy)));
                let Some(slot) = host.dynamic(1) else {
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                {
                    drawstat::add(drawstat::SLOTS_ROOT_UAVS, 1);
                }
                self.dynamic.push((key.0, slot, 1));
                make_root_uav(host, slot, shown.as_ref(), address);
                self.root_uav_slots
                    .insert(key, (slot, shown.as_ref().map(|(_, copy)| copy.clone())));
                (slot, shown)
            }
        };
        if let Some((at, copy)) = &shown {
            let rest = copy.left(*at);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, *at, 0, rest, copy.left(*at));
            copy.refresh(list, *at, rest, Ask::sizeless(askwhy::Who::RootUav));
            if writes {
                copy.gpu_writes(list, *at, rest);
            }
        }
        let table = host.gpu_handle(slot);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            self.on_list
                .set(list, compute, param, Arg::Table, table.ptr)
        };
        true
    }

    /// Where the root SRV at title address `address` is bound
    /// ([`bind_root_srv`]), or None for zeros. Inside a block the list
    /// handed out it is the block's bytes in the host list's upload memory,
    /// with nothing to copy; else the title buffer's host copy, brought up
    /// to date ([`refresh_root_srv`]). A program that adds the bytes a raw
    /// view begins past 16 (`pegasus_shader::emit::USER_VIEW_BIAS`) is
    /// given the 16-byte place below; one that adds nothing gets zeros for
    /// an address off 16 bytes, since its every read would be shifted. So
    /// does a null address, or memory with no host copy.
    ///
    /// The title sets root SRVs by address at every draw. The host binds the
    /// matching address in the copy as a root descriptor: no slot, no view,
    /// and nothing bounds the reads, which may run to the buffer's end.
    /// shortcut: a root view has no size. Without the engine's
    /// (`crate::rootsize`), the whole rest of the buffer is brought up to
    /// date: when 1 MiB was taken instead, 1,452 of a cutscene frame's 2,021
    /// mesh vertex streams reached further and read stale bytes there
    /// (meshes without bodies, exploded triangles).
    pub(super) fn root_srv(
        &mut self,
        list: &HostList,
        address: u64,
        size: u64,
        biased: bool,
    ) -> Option<u64> {
        if shadow::in_null_page(address) {
            return None;
        }
        let Some((at, offset)) = self.root_srv_bytes(list, address, size) else {
            #[cfg(feature = "diagnostics")]
            null_root(buffer_null_notes::NO_COPY);
            return None;
        };
        let past_16 = offset & 15;
        if biased {
            return Some(at - past_16);
        }
        if past_16 == 0 {
            return Some(at);
        }
        once!(
            address = format_args!("{address:#x}"),
            "root SRV: not on 16 bytes, it reads zeros"
        );
        #[cfg(feature = "diagnostics")]
        null_root(buffer_null_notes::ROOT_OFF_16);
        None
    }

    /// Where a root SRV's bytes are on the host: their GPU address and their
    /// offset in the buffer that holds them.
    fn root_srv_bytes(&mut self, list: &HostList, address: u64, size: u64) -> Option<(u64, u64)> {
        if self.in_upload_block(address) {
            let (_, offset, at, _) = self.upload_view(list, address)?;
            return Some((at, offset));
        }
        let copy = self.finds.find(address, 1, Seeker::RootShaderView)?;
        refresh_root_srv(list, &copy, address, size, copy.left(address));
        let at = copy.gpu(address);
        // SAFETY: a live buffer.
        let start = unsafe { copy.buffer.GetGPUVirtualAddress() };
        Some((at, at - start))
    }

    /// Diagnostics, for the frame listing after a dropped dispatch's line:
    /// its group counts and the compute roots it was recorded with (root
    /// constants as hex words, root views with the title buffer they point
    /// into). A program that does not translate binds nothing; these say
    /// what memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    pub(super) fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            let [x, y, z] = groups;
            let mut line = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                root_text(&mut line, slot, root);
            }
            line
        });
    }
}

/// Diagnostics: one root argument as the frame listing gives it.
#[cfg(feature = "diagnostics")]
fn root_text(line: &mut String, slot: usize, root: &Root) {
    use std::fmt::Write;
    let _ = match root {
        Root::None => Ok(()),
        Root::Table(table) => write!(line, " {slot}=table {table:#x}"),
        Root::Constants(words) => write!(
            line,
            " {slot}=constants {:x?}",
            &words[..words.len().min(48)]
        ),
        Root::Address(at, bytes) => {
            let _ = write!(line, " {slot}=view {at:#x}");
            if *bytes != 0 {
                let _ = write!(line, " of {bytes} bytes");
            }
            match shadow::extent(*at) {
                Some((start, len)) => write!(line, " in buffer {start:#x}+{len:#x}"),
                None => write!(line, " in no buffer"),
            }
        }
    };
}

/// Diagnostics: a root view was made null, and why.
#[cfg(feature = "diagnostics")]
fn null_root(why: u8) {
    nullviews::path(nullviews::PATH_ROOT);
    nullviews::made_null(why);
}

/// The host copy at `address` if shaders can write it.
fn writable_copy(address: u64) -> Option<Arc<Shadow>> {
    let copy = shadow::find(address, 1)?;
    let writable = copy.host_shape().1.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
    if !writable {
        once!("root UAV: the host copy of its buffer does not allow unordered access");
    }
    writable.then_some(copy)
}

/// Makes root UAV slot `slot`: a raw view of `shown`'s copy from the title
/// address on, or a null view.
fn make_root_uav(
    host: &crate::descriptor::host::HostHeap,
    slot: u32,
    shown: Option<&(u64, Arc<Shadow>)>,
    address: Option<u64>,
) {
    let Some((at, copy)) = shown else {
        host.null_raw_uav_at(slot);
        #[cfg(feature = "diagnostics")]
        if let Some(at) = address {
            nullviews::path(nullviews::PATH_ROOT);
            let why = if shadow::find(at, 1).is_some() {
                buffer_null_notes::NOT_WRITABLE
            } else {
                buffer_null_notes::NO_COPY
            };
            nullviews::made_null(why);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = address;
        return;
    };
    // SAFETY: a live buffer.
    let start = unsafe { copy.buffer.GetGPUVirtualAddress() };
    let offset = copy.gpu(*at) - start;
    // A raw view starts on 16 bytes: from the 16 below, and the shader adds
    // the rest to its offsets (`pegasus_shader::emit::USER_VIEW_BIAS`).
    let below = offset & 15;
    host.raw_uav_at(slot, &copy.buffer, offset - below, copy.left(*at) + below);
}

/// The host address of a root constant buffer view at `title`: in its
/// buffer's host copy where that lies on 256 bytes; for a buffer the GPU
/// owns, a copy of the bytes on the card where the list stands; else a copy
/// in upload memory filled at submission. (The console needs 16 bytes.)
/// shortcut: root views carry no size, so a constant buffer is read as up
/// to 64 KiB, or to the end of its buffer if that comes first.
///
/// `set_size`: the bytes the engine's setter stored for the view, or 0.
fn cbv_address(list: &HostList, memo: &mut FindAnswers, title: u64, set_size: u64) -> Option<u64> {
    // A null title reads what a null view reads: zeros, not a copy of the
    // memory from 0 on.
    if shadow::in_null_page(title) {
        return shadow::null_page();
    }
    let copy = memo.find_ref(title, 1, Seeker::RootConstantView)?;
    let bytes = copy.left(title).min(64 << 10);
    let at = copy.gpu(title);
    // With the engine's size, the reader may read that much.
    let ask = match set_size {
        0 => Ask::sizeless(askwhy::Who::RootCbv),
        bytes_set => Ask::sized(askwhy::Who::RootCbv, bytes_set),
    };
    if at % 256 == 0 {
        copy.refresh(list, title, bytes, ask);
        return Some(at);
    }
    // A buffer the GPU owns: its bytes from the host copy, placed on the
    // card that runs the list.
    if copy.owned() {
        copy.refresh(list, title, bytes, ask);
        if let Some(card) = list.card_constants(copy, title, bytes) {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Relaxed);
            return Some(card);
        }
        crate::regions::refused(
            crate::regions::FellBack::Constants,
            title as usize,
            bytes as usize,
        );
    }
    let (upload, fill) = list.scratch(bytes)?;
    list.defer_fill(
        fill,
        title as *const u8,
        bytes as usize,
        crate::host::StepSource::RootFill,
    );
    Some(upload)
}

/// The user-data word `USER_VIEW_BIAS` for the root view at `slot` of
/// `roots`: the bytes it begins past 16, in the block of `blocks` the list
/// handed out that holds it (16-byte places agree in title memory and the
/// list's upload memory) or in the host copy its address finds (`memo`'s
/// if given), as `State::root_uav` and `State::root_srv` bind it.
/// shortcut: found again here, not taken from the slot the list bound.
pub(super) fn view_bias(
    set: &[Root],
    handed_out: &[UploadBlock],
    slot: u8,
    memo: Option<&mut FindAnswers>,
) -> u32 {
    let Some(&Root::Address(title, _)) = set.get(usize::from(slot)) else {
        return 0;
    };
    let in_block = |block: &UploadBlock| title >= block.start && title - block.start < block.len;
    if handed_out.iter().any(in_block) {
        return (title % 16) as u32;
    }
    let past_16 = |copy: &Shadow| {
        // SAFETY: a live buffer.
        let start = unsafe { copy.buffer.GetGPUVirtualAddress() };
        ((copy.gpu(title) - start) & 15) as u32
    };
    let found = match memo {
        Some(memo) => memo
            .find_ref(title, 1, Seeker::RootBias)
            .map(|copy| past_16(copy)),
        None => shadow::find(title, 1).map(|copy| past_16(&copy)),
    };
    found.unwrap_or(0)
}

/// Brings the root SRV at `address` in `copy` up to date for a draw: with
/// the engine's `size` (`crate::rootsize`), that many bytes copied whole at
/// submission with nothing asked of the guards (`Shadow::refresh_exact`);
/// without one, `len` bytes from there, as root views always were. Counted
/// either way in a diagnostics build.
fn refresh_root_srv(list: &HostList, copy: &Arc<Shadow>, address: u64, size: u64, len: u64) {
    let rest = copy.left(address);
    let exact = (size != 0).then(|| size.min(rest));
    #[cfg(feature = "diagnostics")]
    {
        crate::rootsize::used(false, address, size, exact.unwrap_or(len), rest);
        if let Some(bytes) = exact {
            crate::finals::view_bound(address as usize, bytes as usize);
        }
    }
    match exact {
        Some(bytes) => copy.refresh_exact(
            list,
            address,
            bytes,
            Ask::sized(askwhy::Who::RootSrvSized, size),
        ),
        None => copy.refresh(list, address, len, Ask::sizeless(askwhy::Who::RootSrv)),
    }
}

/// Binds host address `at` as the root SRV at `param`, or with none the
/// buffer of zeros (`shadow::null_page`), what a null view reads. False
/// if there is not even that.
fn bind_root_srv(
    sent: &mut HeldArgs,
    list: &HostList,
    at: Option<u64>,
    param: u32,
    compute: bool,
) -> bool {
    let Some(at) = at.or_else(shadow::null_page) else {
        return false;
    };
    // SAFETY: an open list; `at` lies in a buffer the list holds or in the
    // zeros buffer, which is never freed.
    unsafe { sent.set(list, compute, param, Arg::Srv, at) };
    true
}
