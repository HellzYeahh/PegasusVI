//! The root arguments, vertex buffers and index buffer as the title sets
//! them on its list, and the user-data words the translated shaders read
//! out of them.

use pegasus_shader::RootType as Kind;
use pegasus_shader::emit;

use super::{IndexView, State, VertexView, tables, view_bias};
use crate::object::This;

/// One root parameter's argument, as the title last set it.
#[derive(Debug, Clone, Default)]
pub(super) enum Root {
    /// Never set since the list began.
    #[default]
    None,
    /// The heap address of a descriptor table's first descriptor.
    Table(u64),
    /// The parameter's 32-bit constants, grown as far as the title wrote.
    Constants(Vec<u32>),
    /// A root view: its GPU address, and the size the engine's setter
    /// stored for it just before (`crate::rootsize`; 0 when it stored none).
    Address(u64, u64),
}

/// Stores `root` at parameter `slot` of one side's arguments, growing them
/// with unset parameters as needed.
fn put(side: &mut Vec<Root>, slot: u32, root: Root) {
    let at = slot as usize;
    if at >= side.len() {
        side.resize(at + 1, Root::None);
    }
    side[at] = root;
}

impl State {
    /// The compute or the graphics arguments.
    pub(super) fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        match compute {
            true => &self.compute,
            false => &self.graphics,
        }
    }

    fn side_mut(&mut self, compute: bool) -> &mut Vec<Root> {
        match compute {
            true => &mut self.compute,
            false => &mut self.graphics,
        }
    }

    /// The title binds the descriptor table at `handle` to parameter
    /// `slot`, and the parameter's table record learns what describes it
    /// (`crate::tablefill`):
    /// - a fill this thread has just made describes a new table, with that
    ///   fill's layout, whatever the record held;
    /// - with no fill, the same address as before is the same table (the
    ///   title binds a table again unfilled only in the list that filled
    ///   it), so nothing changes;
    /// - another address, or a record nothing described, takes what is
    ///   known of the address now: a persistent table, or nothing yet, in
    ///   which case the next bind asks again (persistent tables are read
    ///   once the title has made them).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let records = &mut self.tables.roots[usize::from(compute)];
        let at = slot as usize;
        if at >= records.len() {
            records.resize_with(at + 1, tables::RootTable::default);
        }
        let record = &mut records[at];
        let mut changed = false;
        match crate::tablefill::noted(handle) {
            Some(fill_layout) => {
                // A build from the previous fill's list may still use it.
                record.list.prior = record.list.made;
                record.table = handle;
                record.described = crate::tablefill::TableSource::Filled(fill_layout);
                record.list.made = false;
                changed = true;
            }
            None if record.table != handle
                || record.described == crate::tablefill::TableSource::Unknown =>
            {
                record.table = handle;
                record.described = crate::tablefill::unfilled(handle);
                record.list.made = false;
                changed = true;
            }
            None => {}
        }
        let side = self.side_mut(compute);
        if !matches!(side.get(at), Some(Root::Table(cur)) if *cur == handle) {
            changed = true;
        }
        put(side, slot, Root::Table(handle));
        if changed {
            self.tables.note_root_table_change(compute);
            self.bump_state_epoch();
        }
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, gpu_address: u64, bytes: u64) {
        let was_table = matches!(
            self.roots_ref(compute).get(slot as usize),
            Some(Root::Table(_))
        );
        let side = self.side_mut(compute);
        let unchanged = matches!(
            side.get(slot as usize),
            Some(Root::Address(a, b)) if *a == gpu_address && *b == bytes
        );
        if unchanged {
            return;
        }
        put(side, slot, Root::Address(gpu_address, bytes));
        if was_table {
            self.tables.note_root_table_change(compute);
        }
        self.bump_state_epoch();
    }

    /// The title writes `values` into parameter `slot`'s constants from
    /// word `offset` on. Any other kind of argument there is replaced by
    /// constants; words not written keep their value (0 when new).
    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let at = slot as usize;
        let was_table = matches!(self.roots_ref(compute).get(at), Some(Root::Table(_)));
        let side = self.side_mut(compute);
        let mut changed = false;
        if !matches!(side.get(at), Some(Root::Constants(_))) {
            put(side, slot, Root::Constants(Vec::new()));
            changed = true;
        }
        let Some(Root::Constants(words)) = side.get_mut(at) else {
            return;
        };
        let span = offset as usize..offset as usize + values.len();
        if words.len() < span.end {
            words.resize(span.end, 0);
            changed = true;
        }
        if !changed && words[span.clone()] == *values {
            return;
        }
        words[span].copy_from_slice(values);
        if was_table {
            self.tables.note_root_table_change(compute);
        }
        self.bump_state_epoch();
    }

    /// The title sets vertex buffers from slot `start` on; those past the
    /// last slot are ignored.
    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (place, view) in self.vertex.iter_mut().skip(start as usize).zip(views) {
            if place.address != view.address
                || place.size != view.size
                || place.stride != view.stride
            {
                *place = *view;
                changed = true;
            }
        }
        self.vertex_key = None;
        if changed {
            self.bump_state_epoch();
        }
    }

    /// The title unbinds `count` vertex buffers from slot `start` on.
    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let slots = self.vertex.len();
        let first = (start as usize).min(slots);
        let end = first.saturating_add(count as usize).min(slots);
        let mut changed = false;
        for slot in &mut self.vertex[first..end] {
            if slot.address != 0 || slot.size != 0 || slot.stride != 0 {
                *slot = VertexView::default();
                changed = true;
            }
        }
        self.vertex_key = None;
        if changed {
            self.bump_state_epoch();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index_key = None;
        let next = match view {
            Some(set) => *set,
            None => IndexView::default(),
        };
        if self.index.address == next.address
            && self.index.size == next.size
            && self.index.format == next.format
        {
            return;
        }
        self.index = next;
        self.bump_state_epoch();
    }

    /// Title `IASetVertexBuffers` with active `HostList`: flushes buffered IA
    /// `MegaIndirect` batches on actual VB change while leaving pure Mesh Shader
    /// batches undisturbed.
    pub(crate) fn set_vertex_buffers_on(
        &mut self,
        list: &crate::host::HostList,
        start: u32,
        views: &[VertexView],
    ) {
        if self.mega_collector.has_ia_draws() {
            let changed =
                self.vertex
                    .iter()
                    .skip(start as usize)
                    .zip(views)
                    .any(|(place, view)| {
                        place.address != view.address
                            || place.size != view.size
                            || place.stride != view.stride
                    });
            if changed {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::InputBuffer,
                );
            }
        }
        self.set_vertex_buffers(start, views);
    }

    /// Title `IASetVertexBuffers(null)` with active `HostList`.
    pub(crate) fn clear_vertex_buffers_on(
        &mut self,
        list: &crate::host::HostList,
        start: u32,
        count: u32,
    ) {
        if self.mega_collector.has_ia_draws() {
            let slots = self.vertex.len();
            let first = (start as usize).min(slots);
            let end = first.saturating_add(count as usize).min(slots);
            let changed = self.vertex[first..end]
                .iter()
                .any(|slot| slot.address != 0 || slot.size != 0 || slot.stride != 0);
            if changed {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::InputBuffer,
                );
            }
        }
        self.clear_vertex_buffers(start, count);
    }

    /// Title `IASetIndexBuffer` with active `HostList`: flushes buffered IA
    /// `MegaIndirect` batches on actual IB change while leaving pure Mesh Shader
    /// batches undisturbed.
    pub(crate) fn set_index_buffer_on(
        &mut self,
        list: &crate::host::HostList,
        view: Option<&IndexView>,
    ) {
        if self.mega_collector.has_ia_draws() {
            let next = match view {
                Some(set) => *set,
                None => IndexView::default(),
            };
            if self.index.address != next.address
                || self.index.size != next.size
                || self.index.format != next.format
            {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::InputBuffer,
                );
            }
        }
        self.set_index_buffer(view);
    }

    /// The heap address of the descriptor table the title bound to compute
    /// parameter `slot`, if a table is what it bound there.
    pub(crate) fn compute_table(&self, slot: usize) -> Option<u64> {
        if let Some(Root::Table(handle)) = self.compute.get(slot) {
            return Some(*handle);
        }
        None
    }

    /// Returns `(heap_id, host_heap)` for the currently bound view heap (`heaps[0]`).
    pub(crate) fn bound_view_heap(
        &self,
    ) -> Option<(usize, &'static crate::descriptor::host::HostHeap)> {
        let bound = self.heaps[0];
        if bound == 0 {
            return None;
        }
        let heap = crate::descriptor::heap(bound as This);
        let host = heap.host()?;
        Some((std::ptr::from_ref(heap) as usize, host))
    }

    /// Returns the translated compute table-list words built for `root_slot` on `list`
    /// and the currently bound view heap, supporting both transient and persistent tables.
    pub(crate) fn compute_table_words(
        &self,
        list: &crate::host::HostList,
        root_slot: usize,
    ) -> Option<&[u32]> {
        let (heap_id, _) = self.bound_view_heap()?;
        let table_handle = self.compute_table(root_slot)?;
        let root_table = self.tables.roots[1].get(root_slot)?;
        if root_table.table != table_handle {
            return None;
        }
        let tl = match root_table.described {
            crate::tablefill::TableSource::Global(idx) => {
                self.tables.persistent.get(&idx)?.as_ref()
            }
            crate::tablefill::TableSource::Filled(_) | crate::tablefill::TableSource::Unknown => {
                root_table.list.as_ref()
            }
        };
        if !tl.made || tl.home.list != list.id() || tl.home.heap != heap_id {
            return None;
        }
        Some(tl.words.as_slice())
    }

    /// Returns the title RTAS address bound for compute structure view `k` (`0 = Near`, `1 = Far`).
    pub(crate) fn compute_structure_title_addr(
        &self,
        pipeline: &crate::pipeline::host::HostPipeline,
        k: usize,
    ) -> Option<u64> {
        let stage = pipeline.stages.first()?;
        let (slot, dword) = stage.bind_plan.structure_user.get(k).copied().flatten()?;
        self.structure_view_address(true, slot, dword)
    }

    /// Returns the compute root constant at parameter `slot` word `dword`,
    /// or `None` if `slot` does not hold root constants.
    pub(crate) fn compute_constant(&self, slot: usize, dword: usize) -> Option<u32> {
        if let Some(Root::Constants(words)) = self.compute.get(slot) {
            return Some(words.get(dword).copied().unwrap_or(0));
        }
        None
    }

    /// Reads the translated compute shader's user-data word at `index` (e.g. `u6`)
    /// from `pipeline`'s `user_data` metadata, returning `None` if not present.
    pub(crate) fn compute_user_data_word(
        &self,
        pipeline: &crate::pipeline::host::HostPipeline,
        index: u32,
    ) -> Option<u32> {
        let stage = pipeline.stages.first()?;
        let entry = stage
            .translated()
            .host
            .user_data
            .iter()
            .find(|u| u.index == index)?;
        match entry.root {
            Kind::Other(kind) => Some(self.host_word(true, kind, entry.slot, entry.dword, None)),
            root => Some(self.user_value(true, entry.slot, root, entry.dword)),
        }
    }

    /// The heap address of the descriptor table the title bound to graphics
    /// parameter `slot`, if a table is what it bound there.
    pub(super) fn graphics_table(&self, slot: usize) -> Option<u64> {
        if let Some(Root::Table(handle)) = self.graphics.get(slot) {
            return Some(*handle);
        }
        None
    }

    /// The bound view or sampler heap that holds `handle`.
    pub(super) fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .into_iter()
            .filter(|&bound| bound != 0)
            .map(|bound| crate::descriptor::heap(bound as This))
            .find(|heap| heap.index(handle).is_some())
    }

    /// The user-data word a translated shader reads for parameter `slot`
    /// (word `dword` of it) of kind `root`: a table's byte offset in its
    /// heap, or a constant. 0 for words the host supplies itself
    /// ([`State::host_word`]) and for arguments the title never set.
    pub(super) fn user_value(&self, compute: bool, slot: u8, root: Kind, dword: u32) -> u32 {
        let argument = self.roots_ref(compute).get(usize::from(slot));
        match root {
            Kind::Other(_) => return 0,
            Kind::Table => {
                if let Some(Root::Table(handle)) = argument {
                    return self.table_offset(*handle);
                }
            }
            Kind::Constants => {
                if let Some(Root::Constants(words)) = argument {
                    return words.get(dword as usize).copied().unwrap_or(0);
                }
            }
            _ => {}
        }
        once!(
            slot,
            ?root,
            "root argument: unset by the title, so the shader reading it gets 0"
        );
        0
    }

    /// A table's byte offset in the bound heap that holds it; 0, said once,
    /// for a table in no bound heap.
    fn table_offset(&self, handle: u64) -> u32 {
        if let Some(heap) = self.heap_of(handle) {
            return (handle - heap.start) as u32;
        }
        once!(
            handle = format_args!("{handle:#x}"),
            "descriptor table: in none of the bound heaps, its offset reads as 0"
        );
        0
    }

    /// The descriptor at word `dword` of the table bound to parameter
    /// `slot`, if a table is bound there.
    fn table_view(&self, compute: bool, slot: u8, dword: u32) -> Option<crate::descriptor::View> {
        match self.roots_ref(compute).get(usize::from(slot))? {
            Root::Table(first) => crate::descriptor::view(first + u64::from(dword) * 4),
            _ => None,
        }
    }

    /// The title address of the ray-tracing structure named by the view at
    /// word `dword` of parameter `slot`'s table (`crate::bvh::structure_view`).
    pub(super) fn structure_view_address(
        &self,
        compute: bool,
        slot: u8,
        dword: u32,
    ) -> Option<u64> {
        let named = self.table_view(compute, slot, dword)?;
        crate::bvh::structure_view(&named)
    }

    /// A user-data word of kind `kind` that the host works out for a
    /// translated shader rather than the title setting it
    /// (`pegasus_shader::emit`).
    pub(super) fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        match kind {
            // Written between the slices of a wide dispatch (`group_base`).
            emit::USER_GROUP_BASE => 0,
            // Runtime-zero offset for NVIDIA mesh-pipeline pixel-shader CBV guard (`USER_ZERO`).
            emit::USER_ZERO => 0,
            // The quad pixels the draw enables ([`State::quad_pipeline`]).
            emit::USER_QUAD_MASK => self.quad.bits(),
            emit::USER_MEMORY_BASE => memory.map_or(0, |ready| ready.base),
            // Without the list's memo here; a bind passes it
            // (`State::bind`, [`view_bias`]).
            emit::USER_VIEW_BIAS => {
                view_bias(self.roots_ref(compute), &self.handed_uploads, slot, None)
            }
            // A ray query traces the host structure view `bind` binds; the
            // shader never reads this word.
            _ if kind.wrapping_sub(emit::sites::USER_RTAS) < u32::from(emit::sites::RTAS_VIEWS) => {
                0
            }
            emit::USER_VIEW_ADDRESS => self.view_address(compute, slot, dword) as u32,
            _ if kind == emit::USER_VIEW_ADDRESS + 1 => {
                (self.view_address(compute, slot, dword) >> 32) as u32
            }
            _ => {
                once!(
                    kind,
                    "host value: a shader reads one this build does not know, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the buffer the view at word `dword` of
    /// parameter `slot`'s table shows, or of the ray-tracing structure it
    /// names (passes that walk structures read those address words as plain
    /// numbers). 0, said once, when there is none.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        let view = self.table_view(compute, slot, dword);
        let address =
            view.as_ref()
                .and_then(|shown| match crate::descriptor::host::buffer_range(shown) {
                    Some((start, _)) => Some(start),
                    None => crate::bvh::structure_view(shown),
                });
        let address = address.unwrap_or(0);
        if address == 0 {
            once!(
                slot,
                dword,
                view = ?view,
                "buffer view address: a shader takes it of a view that is not there, it reads 0"
            );
        }
        address
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_word_handles_user_zero_for_graphics_and_compute() {
        let state = State::default();
        assert_eq!(state.host_word(false, emit::USER_ZERO, 0, 0, None), 0);
        assert_eq!(state.host_word(true, emit::USER_ZERO, 0, 0, None), 0);
    }
}
