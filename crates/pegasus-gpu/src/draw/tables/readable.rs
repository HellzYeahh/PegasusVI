//! Making a view's memory readable for the command being recorded.
//!
//! A buffer view reads title memory through a host copy: the host list
//! either holds the copy (the layer owns its card buffer) or gets a refresh
//! step that brings the copy up to date at submission; unordered access
//! also tells the copy that shaders may write it. A texture view moves its
//! host texture into the state the use needs, handles a view the title
//! placed in another format over a texture the host writes (an alias), and
//! for unordered access to a depth texture holds its colour twin.

use pegasus_shader::ResourceType;

use super::Keeps;
use super::marks::Ready;
use crate::askwhy::{self, Ask};
use crate::descriptor::{View, stage};
use crate::draw::{CAST_DIRTY, CAST_USE, PROGRAM_STORES};
use crate::host::HostList;
use crate::object::This;

/// `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
const STATE_UNORDERED: u32 = 0x8;
/// Pixel and non-pixel shader resource states together.
const STATE_SHADER_READ: u32 = 0x80 | 0x40;
/// `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
const FLAG_DEPTH: u32 = 0x2;

/// How long the work behind `ready` stands; with no answer it is owed at
/// every read.
pub(in crate::draw) fn lasts_of(ready: Option<Ready>) -> Keeps {
    match ready {
        Some(ready) => ready.keeps(),
        None => Keeps::Epochs,
    }
}

/// Makes `view`'s memory readable for a use of `class` in `list`.
///
/// `taken`: the taken view the list took for it, whose making already
/// resolved the buffer copy or the texture's host host_side; those answers are
/// used instead of resolving again, leaving here only what belongs to the
/// list and the command (the note of the use, an alias's copy, the cast,
/// the twin).
///
/// Returns what a later use of the same view in the same list still needs
/// ([`Ready`]); none means all of this is done again at every use. A copy
/// the host list holds stands while the list does, or for a buffer
/// object's copy until a write lock opens; any other copy until the
/// list's refreshes are emptied. Unordered access through a copy whose
/// writes do not stay is declared at every use.
pub(in crate::draw) fn readable(
    list: &HostList,
    class: ResourceType,
    view: &View,
    taken: Option<&crate::descriptor::stage::TakenSlot>,
) -> Option<Ready> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat as ds;
    #[cfg(feature = "diagnostics")]
    let _timed = ds::span(ds::READABLE, ds::READABLE_T);
    #[cfg(feature = "diagnostics")]
    {
        crate::texevents::picked(view);
        if let View::Shader(texture, _) = view
            && crate::descriptor::host::is_texture_view(view)
        {
            crate::texevents::drawn_object(*texture as This);
        }
    }
    // What the ask seen_as, for the report.
    #[cfg(feature = "diagnostics")]
    let mut seen_as = ds::OTHER;
    // Nothing behind the view: nothing to do now or later.
    if stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        ds::add(seen_as, 1);
        return Some(Ready::AnyUntilRefresh);
    }
    let resolved = taken.and_then(crate::descriptor::stage::TakenSlot::texture);
    #[cfg(feature = "diagnostics")]
    if let Some(resolved) = resolved {
        ds::add(ds::TEXTURE_KEPT, 1);
        crate::descriptor::host::kept_texture_check::compare(view, resolved);
    }
    // A view the title placed stands for the view it was resolved to.
    let looked_up;
    let placed = match resolved {
        Some(resolved) => resolved.resolved_view.as_ref(),
        None => {
            looked_up = crate::descriptor::host::placed_texture(view);
            looked_up.as_ref()
        }
    };
    let shown = placed.unwrap_or(view);
    let mut answer = buffer_side(
        list,
        class,
        shown,
        taken,
        resolved.is_some(),
        #[cfg(feature = "diagnostics")]
        &mut seen_as,
    );
    #[cfg(feature = "diagnostics")]
    if seen_as == ds::OTHER && shown.views_buffer() {
        seen_as = ds::BUFFER_NONE;
    }
    let asked;
    match (shown, class) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            if seen_as == ds::OTHER {
                seen_as = ds::TEXTURE;
            }
            let host_side = match resolved {
                Some(resolved) => &resolved.host_objects,
                None => {
                    asked =
                        crate::descriptor::host::TextureHostObjects::of(shown, placed.is_some());
                    &asked
                }
            };
            if texture_read(list, *resource, host_side, placed.is_some()) {
                answer = Some(Ready::UntilTextureWrite);
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            {
                if seen_as == ds::OTHER {
                    seen_as = ds::TEXTURE_UNORDERED;
                }
                crate::capture::note_target(*resource as This);
            }
            let host_side = match resolved {
                Some(resolved) => &resolved.host_objects,
                None => {
                    asked =
                        crate::descriptor::host::TextureHostObjects::of(shown, placed.is_some());
                    &asked
                }
            };
            texture_write(list, *resource, host_side);
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    ds::add(seen_as, 1);
    answer
}

/// The buffer part of [`readable`]: the view's host copy (resolved by the
/// taken view, or seen_as now unless it is a texture's) refreshed or held,
/// and for unordered access the shader's writes declared.
fn buffer_side(
    list: &HostList,
    class: ResourceType,
    view: &View,
    taken: Option<&crate::descriptor::stage::TakenSlot>,
    texture: bool,
    #[cfg(feature = "diagnostics")] seen_as: &mut usize,
) -> Option<Ready> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat as ds;
    let looked_up;
    let copy = if let Some((answer, _taken_at, _watched)) =
        taken.and_then(crate::descriptor::stage::TakenSlot::answer)
    {
        #[cfg(feature = "diagnostics")]
        {
            ds::add(ds::RESOLVED_STAGED, 1);
            let (copy_of, address, len) = answer;
            let found_now = crate::descriptor::host::buffer_copy(view);
            super::super::kept_check::compare(
                super::super::Seeker::TableBuffer.words(),
                "the taken view",
                address,
                len,
                _taken_at,
                Some(_watched),
                Some((copy_of, address, len)),
                found_now
                    .as_ref()
                    .map(|(found, at, bytes)| (&**found, *at, *bytes)),
            );
        }
        answer.0.reused_answer();
        answer
    } else if texture {
        // A texture view has no buffer copy.
        return None;
    } else {
        #[cfg(feature = "diagnostics")]
        if crate::descriptor::host::buffer_range(view).is_some_and(|(_, bytes)| bytes > 0) {
            ds::add(ds::FINDS + super::super::Seeker::TableBuffer as usize, 1);
        }
        looked_up = crate::descriptor::host::buffer_copy(view);
        let Some((copy_of, address, len)) = looked_up.as_ref() else {
            return None;
        };
        (&**copy_of, *address, *len)
    };
    let (copy_of, address, len) = copy;
    let who = match class {
        ResourceType::Srv => askwhy::Who::TableSrv,
        ResourceType::Uav => askwhy::Who::TableUav,
        ResourceType::Cbv => askwhy::Who::TableCbv,
        _ => askwhy::Who::TableOther,
    };
    let ask = Ask::sized(who, len);
    // Writes through the fed heap's copy stay in its buffer; through any
    // other copy they are declared at every use.
    let declared = class == ResourceType::Uav && !copy_of.writes_stay();
    let lasting = if copy_of.only_held() {
        let _first = copy_of.owned_use(list, address, len, ask);
        let uploaded = copy_of.uploaded();
        let held_answer = if declared {
            None
        } else if uploaded {
            Some(Ready::Object)
        } else {
            Some(Ready::Kept {
                for_writes: copy_of.writes_stay(),
            })
        };
        #[cfg(feature = "diagnostics")]
        {
            *seen_as = ds::BUFFER_OWNED;
            ds::add(
                if _first {
                    ds::OWNED_FIRST
                } else {
                    ds::OWNED_AGAIN
                },
                1,
            );
            ds::add(
                ds::OWNED_OBJECT,
                u64::from(matches!(held_answer, Some(Ready::Object))),
            );
        }
        held_answer
    } else {
        copy_of.refresh(list, address, len, ask);
        #[cfg(feature = "diagnostics")]
        {
            *seen_as = ds::BUFFER_REFRESH;
            ds::add(ds::REFRESHES, 1);
        }
        (!declared).then_some(Ready::UntilRefresh)
    };
    #[cfg(feature = "diagnostics")]
    ds::add(ds::UNORDERED_DECLARED, u64::from(declared));
    if class == ResourceType::Uav {
        // A shader with no buffer stores leaves the range as it was: there
        // is nothing to look for afterwards.
        if PROGRAM_STORES.get() {
            copy_of.gpu_writes(list, address, len);
        } else {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
            }
        }
    }
    lasting
}

/// A shader read of texture `texture` with host side `host_side`. Returns
/// whether the read stands until a texture of the list is written: not for
/// a view the title placed, an alias's copy or a depth texture, which a
/// draw in between may write.
fn texture_read(
    list: &HostList,
    texture: usize,
    host_side: &crate::descriptor::host::TextureHostObjects,
    placed: bool,
) -> bool {
    let title_texture = texture as This;
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(
        crate::descriptor::host::drawstat::TEXTURE_RESOLVED,
        u64::from(host_side.host_copy.is_some()),
    );
    // A view placed in another format over memory of a texture the host
    // writes: that texture's texels, copied on the host.
    let alias_of = host_side.shares_with.map(|source| source as This);
    let alias_copied =
        alias_of.is_some_and(|source| crate::texture::alias(list, title_texture, source));
    #[cfg(feature = "diagnostics")]
    if !alias_copied
        && let Some(host_copy) = &host_side.host_copy
        && host_copy.title_fills()
    {
        crate::texture::used(title_texture);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = alias_copied;
    let mut stands = false;
    if let Some(copy) = &host_side.host_copy {
        // Read through a view in another format by a command that also
        // writes the texture: its use is the write, as the console reads
        // the memory as it is.
        let writes_too = host_side.other_format && cast_read(texture);
        if !writes_too {
            list.uses(title_texture, copy, STATE_SHADER_READ);
        }
        stands = !placed && alias_of.is_none() && copy.bind_flags() & FLAG_DEPTH == 0;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(copy) = &host_side.host_copy {
        // SAFETY: a live texture.
        let desc = unsafe { copy.texture.GetDesc() };
        crate::skinstat::read(texture, &desc);
        if desc.Flags.0 & 7 == 0 {
            tracing::trace!(
                resource = format_args!("{texture:#x}"),
                ?desc,
                "texture read: a texture with none of the target bits, filled by the title, is sampled"
            );
        }
    }
    stands
}

/// Whether the command already moved `resource` to unordered access, for a
/// read through a cast view. Diagnostics builds always look (to count reads
/// and writes of the same texture); others only once a write was noted.
#[inline]
fn cast_read(resource: usize) -> bool {
    #[cfg(feature = "diagnostics")]
    {
        CAST_DIRTY.set(true);
        CAST_USE.with_borrow_mut(|cast| cast.cast_read(resource))
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        CAST_DIRTY.get() && CAST_USE.with_borrow_mut(|cast| cast.cast_read(resource))
    }
}

/// Unordered access to texture `texture` with host side `host_side`.
fn texture_write(
    list: &HostList,
    texture: usize,
    host_side: &crate::descriptor::host::TextureHostObjects,
) {
    #[cfg(feature = "diagnostics")]
    if let Some(copy) = &host_side.host_copy {
        crate::descriptor::host::drawstat::add(
            crate::descriptor::host::drawstat::TEXTURE_RESOLVED,
            1,
        );
        // SAFETY: a live texture.
        let desc = unsafe { copy.texture.GetDesc() };
        crate::skinstat::written(texture, &desc);
    }
    let Some(copy) = &host_side.host_copy else {
        return;
    };
    list.uses(texture as This, copy, STATE_UNORDERED);
    if let Some(twin) = &host_side.colour_twin {
        // Unordered access to a depth texture goes to its colour twin, which
        // holds the texture's contents from the title's barrier on, as
        // `HostList::twin_in` has it.
        list.keep_twin(twin);
    } else {
        CAST_DIRTY.set(true);
        CAST_USE.with_borrow_mut(|cast| cast.to_unordered(texture));
    }
}

/// Textures one command moves to unordered access, against which reads
/// through a cast view are checked ([`CAST_USE`]).
pub(in crate::draw) struct CastTextures {
    pub(in crate::draw) unordered: Vec<usize>,
    /// Diagnostics: textures read through a cast view, and whether one was
    /// both read so and written (`crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    pub(in crate::draw) cast_reads: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    pub(in crate::draw) read_and_written: bool,
}

impl CastTextures {
    /// Nothing seen yet; usable in a `thread_local!` initialiser.
    pub(in crate::draw) const fn new() -> CastTextures {
        CastTextures {
            unordered: Vec::new(),
            #[cfg(feature = "diagnostics")]
            cast_reads: Vec::new(),
            #[cfg(feature = "diagnostics")]
            read_and_written: false,
        }
    }

    /// Forgets the textures of the previous command.
    pub(in crate::draw) fn restart(&mut self) {
        self.unordered.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.cast_reads.clear();
            self.read_and_written = false;
        }
    }

    /// `texture` is read through a cast view: whether it was written already.
    pub(in crate::draw) fn cast_read(&mut self, texture: usize) -> bool {
        let written_first = self.unordered.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read_and_written |= written_first;
            self.cast_reads.push(texture);
        }
        written_first
    }

    /// `texture` moves to unordered access.
    pub(in crate::draw) fn to_unordered(&mut self, texture: usize) {
        #[cfg(feature = "diagnostics")]
        {
            self.read_and_written |= self.cast_reads.contains(&texture);
        }
        self.unordered.push(texture);
    }
}
