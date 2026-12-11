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
        match crate::tablefill::noted(handle) {
            Some(fill_layout) => {
                // A build from the previous fill's list may still use it.
                record.list.prior = record.list.made;
                record.table = handle;
                record.described = crate::tablefill::TableSource::Filled(fill_layout);
                record.list.made = false;
            }
            None if record.table != handle
                || record.described == crate::tablefill::TableSource::Unknown =>
            {
                record.table = handle;
                record.described = crate::tablefill::unfilled(handle);
                record.list.made = false;
            }
            None => {}
        }
        put(self.side_mut(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, gpu_address: u64, bytes: u64) {
        put(
            self.side_mut(compute),
            slot,
            Root::Address(gpu_address, bytes),
        );
    }

    /// The title writes `values` into parameter `slot`'s constants from
    /// word `offset` on. Any other kind of argument there is replaced by
    /// constants; words not written keep their value (0 when new).
    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let side = self.side_mut(compute);
        let at = slot as usize;
        if !matches!(side.get(at), Some(Root::Constants(_))) {
            put(side, slot, Root::Constants(Vec::new()));
        }
        let Some(Root::Constants(words)) = side.get_mut(at) else {
            return;
        };
        let span = offset as usize..offset as usize + values.len();
        if words.len() < span.end {
            words.resize(span.end, 0);
        }
        words[span].copy_from_slice(values);
    }

    /// The title sets vertex buffers from slot `start` on; those past the
    /// last slot are ignored.
    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        self.vertex_key = None;
        for (place, view) in self.vertex.iter_mut().skip(start as usize).zip(views) {
            *place = *view;
        }
    }

    /// The title unbinds `count` vertex buffers from slot `start` on.
    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        self.vertex_key = None;
        let slots = self.vertex.len();
        let first = (start as usize).min(slots);
        let end = first.saturating_add(count as usize).min(slots);
        self.vertex[first..end].fill(VertexView::default());
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index_key = None;
        self.index = match view {
            Some(set) => *set,
            None => IndexView::default(),
        };
    }

    /// The heap address of the descriptor table the title bound to compute
    /// parameter `slot`, if a table is what it bound there.
    pub(crate) fn compute_table(&self, slot: usize) -> Option<u64> {
        if let Some(Root::Table(handle)) = self.compute.get(slot) {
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
