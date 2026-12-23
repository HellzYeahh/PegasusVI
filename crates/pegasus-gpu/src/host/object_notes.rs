//! Notes on large host objects, for reading card fault reports.
//!
//! A fault report lists every memory range that ever held the faulting
//! address, with when it was bound and unbound, but not what the range
//! was. With `PEGASUS_NOTE_BUFFERS=1` each host buffer or texture of 1 MiB
//! or more gets a log line when it is made and another when the host
//! destroys it. The second comes from a [`Farewell`]: a tiny COM object
//! stored in the resource's private data, which the host releases when it
//! destroys the resource (after giving back its memory, as vkd3d-proton's
//! `d3d12_resource_destroy` and D3D12 both do).
//!
//! Diagnostics builds use the same object for two more watches: textures
//! `crate::shows` records, and textures a held slot's null let go of.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Whether notes are on (`PEGASUS_NOTE_BUFFERS` set to exactly `1`).
fn noting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(
        || matches!(pegasus_core::env::var_os("PEGASUS_NOTE_BUFFERS"), Some(value) if value == "1"),
    )
}

/// Objects smaller than this are not noted.
const NOTED_FROM: u64 = 1 << 20;

/// Notes a host buffer as it is made: what it is for, its size and its
/// address on the card.
pub(crate) fn note_buffer(what: &'static str, resource: &ID3D12Resource, bytes: u64) {
    if bytes < NOTED_FROM || !noting() {
        return;
    }
    // SAFETY: a plain query of a live buffer.
    let gpu_va = unsafe { resource.GetGPUVirtualAddress() };
    tracing::debug!(
        what,
        size = bytes,
        at = format_args!("{gpu_va:#x}"),
        "noted host objects: a buffer made"
    );
    Farewell::attach(
        resource,
        &NOTE_KEY,
        what,
        format!("size={bytes} at={gpu_va:#x}"),
    );
}

/// [`note_buffer`] for a host texture, by its allocation size. A texture
/// has no address of its own on the card; fault reports name its range by
/// its dimensions, levels and format, so those are noted instead.
pub(crate) fn note_texture(what: &'static str, image: &ID3D12Resource) {
    if !noting() {
        return;
    }
    let Some(host) = super::host() else { return };
    // SAFETY: plain queries of a live texture and of the device.
    let (desc, bytes) = unsafe {
        let desc = image.GetDesc();
        let info = host.device.GetResourceAllocationInfo(0, &[desc]);
        (desc, info.SizeInBytes)
    };
    if bytes < NOTED_FROM {
        return;
    }
    let (width, height, depth) = (desc.Width, desc.Height, desc.DepthOrArraySize);
    let (levels, format, flags) = (desc.MipLevels, desc.Format.0, desc.Flags.0);
    let described = format!(
        "size={bytes} {width}x{height}x{depth} levels={levels} format={format} flags={flags:#x}"
    );
    tracing::debug!(what, "noted host objects: a texture made, {described}");
    Farewell::attach(image, &NOTE_KEY, what, described);
}

/// The private data keys the farewells are stored under: an object holds
/// one farewell per key.
const NOTE_KEY: GUID = GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f14);
#[cfg(feature = "diagnostics")]
const LET_GO_KEY: GUID = GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f15);
#[cfg(feature = "diagnostics")]
const SHOWN_KEY: GUID = GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f16);

/// The three `IUnknown` methods, the whole method table of a [`Farewell`].
#[repr(C)]
struct UnknownMethods {
    query_interface:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_reference: unsafe extern "system" fn(*mut c_void) -> u32,
    drop_reference: unsafe extern "system" fn(*mut c_void) -> u32,
}

static FAREWELL_METHODS: UnknownMethods = UnknownMethods {
    query_interface: farewell_query,
    add_reference: farewell_add_ref,
    drop_reference: farewell_release,
};

/// A minimal COM object that says what an object was when its last
/// reference goes, which is when the host destroys the object holding it.
#[repr(C)]
struct Farewell {
    /// First, as COM lays an object out.
    methods: &'static UnknownMethods,
    references: AtomicU32,
    what: &'static str,
    message: String,
    /// The watched object's address, as the diagnostics records key it.
    #[cfg(feature = "diagnostics")]
    watched: usize,
}

impl Farewell {
    /// Stores a farewell saying `what` and `shape` in `object`'s private
    /// data under `key`.
    fn attach(resource: &ID3D12Resource, key: &GUID, what: &'static str, told: String) {
        let farewell = Farewell {
            methods: &FAREWELL_METHODS,
            references: AtomicU32::new(1),
            what,
            message: told,
            #[cfg(feature = "diagnostics")]
            watched: resource.as_raw() as usize,
        };
        let raw = Box::into_raw(Box::new(farewell));
        // SAFETY: a COM-shaped object of ours; the wrapper takes over the
        // reference it was made with.
        let unknown = unsafe { IUnknown::from_raw(raw.cast()) };
        // SAFETY: a plain call on a live resource, which adds its own
        // reference to the farewell.
        let stored = unsafe { resource.SetPrivateDataInterface(key, &unknown) };
        if let Err(error) = stored {
            tracing::warn!(%error, what, "noted host objects: an object refuses private data, so its end goes unsaid");
        }
    }

    /// Says the farewell, as the last reference goes.
    #[allow(clippy::boxed_local)]
    fn say(self: Box<Farewell>) {
        #[cfg(feature = "diagnostics")]
        if self.what == crate::shows::WHAT {
            crate::shows::gone(self.watched, &self.message);
            return;
        }
        tracing::debug!(
            what = self.what,
            "noted host objects: one gone, {}",
            self.message
        );
        #[cfg(feature = "diagnostics")]
        if self.what == LET_GO_WHAT {
            forget_let_go(self.watched);
        }
    }
}

unsafe extern "system" fn farewell_query(
    this: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: COM passes an interface id (or null) and a place for the answer.
    unsafe {
        let wants_unknown = !iid.is_null() && *iid == IUnknown::IID;
        if !wants_unknown {
            *out = std::ptr::null_mut();
            return E_NOINTERFACE;
        }
        farewell_add_ref(this);
        out.write(this);
    }
    S_OK
}

unsafe extern "system" fn farewell_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: COM calls this on a live farewell.
    let farewell = unsafe { &*this.cast::<Farewell>() };
    1 + farewell.references.fetch_add(1, Ordering::Relaxed)
}

unsafe extern "system" fn farewell_release(this: *mut c_void) -> u32 {
    // SAFETY: COM calls this on a live farewell.
    let remaining = unsafe { &*this.cast::<Farewell>() }
        .references
        .fetch_sub(1, Ordering::AcqRel)
        - 1;
    if remaining > 0 {
        return remaining;
    }
    // SAFETY: the last reference to what `Farewell::attach` boxed.
    unsafe { Box::from_raw(this.cast::<Farewell>()) }.say();
    0
}

/// Diagnostics: a resource `crate::shows` records (written into a
/// descriptor for the first time) reports its end there, with `described`.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_shown(resource: &ID3D12Resource, described: String) {
    Farewell::attach(resource, &SHOWN_KEY, crate::shows::WHAT, described);
}

#[cfg(feature = "diagnostics")]
use let_go::{LET_GO_WHAT, forget_let_go};
#[cfg(feature = "diagnostics")]
pub(crate) use let_go::{let_go_at_null, shown_after_let_go};

/// Diagnostics: textures that a held slot's null let go of.
///
/// When a freed title slot is made null while it is still held back from
/// the title's pool (`crate::descriptor::host`, `HostHeap::make_from`;
/// `crate::slotfree`), the texture its host slot showed is recorded here
/// until the host destroys it. Card fault dumps have named destroyed
/// textures of the sizes such nulls let go, read by a program half a minute
/// later; these lines tell whether the null is what ends the texture (and
/// who else holds it then), when the host destroys it, and whether a slot
/// is made of it again in between. The texture's debug name carries the
/// null too, so a dump shows whether its texture is one of these.
#[cfg(feature = "diagnostics")]
mod let_go {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows::core::Interface;

    use super::super::{FastMap, name, references};
    use super::{Farewell, LET_GO_KEY};

    pub(super) const LET_GO_WHAT: &str = "a texture let go at a held slot's null";

    /// What was said of each such texture, by its address.
    static NOTED_TEXTURES: Mutex<Option<FastMap<usize, String>>> = Mutex::new(None);
    /// How many [`NOTED_TEXTURES`] holds, to skip its lock when it holds none.
    static NOTED_TEXTURES_COUNT: AtomicUsize = AtomicUsize::new(0);

    fn recorded() -> std::sync::MutexGuard<'static, Option<FastMap<usize, String>>> {
        NOTED_TEXTURES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The host destroyed a recorded texture.
    pub(super) fn forget_let_go(object: usize) {
        let mut recorded = recorded();
        if let Some(map) = recorded.as_mut() {
            map.remove(&object);
            NOTED_TEXTURES_COUNT.store(map.len(), Ordering::Relaxed);
        }
    }

    /// Whether this frame may still walk a heap for [`let_go_at_null`]'s
    /// `others`: eight walks a frame.
    fn may_walk(frame: u64) -> bool {
        const WALKS_A_FRAME: u64 = 8;
        static WALKS: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
        let mut walks = WALKS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if walks.0 != frame {
            *walks = (frame, 0);
        }
        walks.1 += 1;
        walks.1 <= WALKS_A_FRAME
    }

    /// Host slot `slot` of the title slot at `handle` is made null while the
    /// title's pool lacks the slot, letting go of `texture`, which it
    /// showed (the caller holds `texture` by a reference of its own).
    /// `others` gives the heap's other slots that keep the texture, their
    /// count and which; it walks the heap, so it is asked only when
    /// something besides the slot holds the texture, and within the
    /// frame's walks.
    pub(crate) fn let_go_at_null(
        texture: &ID3D12Resource,
        slot: u32,
        handle: u64,
        showed: &str,
        others: impl FnOnce() -> (usize, Vec<u32>),
    ) {
        const LINES_MOST: u64 = 4000;
        static LINES: AtomicU64 = AtomicU64::new(0);
        let object = texture.as_raw() as usize;
        let frame = crate::frame::frame_index();
        // Less the slot's reference and the caller's.
        let besides = references(texture).saturating_sub(2);
        // SAFETY: the texture is live (the caller holds it); a plain query.
        let desc = unsafe { texture.GetDesc() };
        let (width, height, depth) = (desc.Width, desc.Height, desc.DepthOrArraySize);
        let described = format!(
            "{width}x{height}x{depth} levels={} format={} flags={:#x}",
            desc.MipLevels, desc.Format.0, desc.Flags.0
        );
        let keepers = match besides {
            0 => "none looked for".to_owned(),
            _ if may_walk(frame) => {
                let (count, which) = others();
                format!("{count} {which:?}")
            }
            _ => "not looked for (the frame's walks are spent)".to_owned(),
        };
        let line = format!(
            "slot {slot} at {handle:#x}, frame {frame}, {described}, object {object:#x}; it showed {showed}; \
             references besides the slot's {besides} (other slots of the heap, lists, staged views, the texture's \
             owner); other slots that keep it: {keepers}"
        );
        let first_time = {
            let mut recorded = recorded();
            let map = recorded.get_or_insert_with(Default::default);
            let fresh = map.insert(object, line.clone()).is_none();
            NOTED_TEXTURES_COUNT.store(map.len(), Ordering::Relaxed);
            fresh
        };
        if LINES.fetch_add(1, Ordering::Relaxed) < LINES_MOST {
            let again = if first_time {
                ""
            } else {
                " (another such null let it go before)"
            };
            tracing::trace!(
                "freed view slots: a held slot's null lets go of a host texture{again}: {line}"
            );
        }
        if first_time {
            name(texture, || {
                format!("let go at null: slot {slot} frame {frame} {described}")
            });
            Farewell::attach(texture, &LET_GO_KEY, LET_GO_WHAT, line);
        }
    }

    /// Host slot `slot` is made of `texture` (by `by`): said when a held
    /// slot's null let go of that texture and the host has not destroyed
    /// it since.
    pub(crate) fn shown_after_let_go(image: &ID3D12Resource, slot: u32, made_by: &str) {
        if NOTED_TEXTURES_COUNT.load(Ordering::Relaxed) == 0 {
            return;
        }
        static LINES: AtomicU64 = AtomicU64::new(0);
        let recorded = recorded();
        let object = image.as_raw() as usize;
        if let Some(line) = recorded.as_ref().and_then(|map| map.get(&object))
            && LINES.fetch_add(1, Ordering::Relaxed) < 400
        {
            let frame = crate::frame::frame_index();
            tracing::debug!(
                "freed view slots: slot {slot} is made ({made_by}) of a host texture that a held slot's null let go of (frame {frame}): {line}"
            );
        }
    }
}
