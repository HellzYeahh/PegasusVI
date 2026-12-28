//! PegasusVI mip-streaming & loaded-texture handle bridge (`pegasus_hle::mips`).
//!
//! Replaces the title's mip-streaming, texture view, loaded-texture placement,
//! and CPU texture reader routines so texture storage is managed through opaque
//! host handles rather than console virtual addresses:
//! - [`mip_residency`]: mip job residency updates, level commits/drops/releases/swaps.
//! - [`views`]: GPU address resolution and placed/rewritten SRV descriptors.
//! - [`loaded`]: loaded-texture initialization, release, CPU sampler views,
//!   colour ramps, row readers, and wind readback caches.
//! - [`plain_layout`]: ABI-compatible linear `LinearLayout` object and vtable.

mod loaded;
mod mip_residency;
mod plain_layout;
mod views;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering as AtomicOrd};
use std::sync::{LazyLock, Mutex as StdMutex, OnceLock};

use pegasus_game::hooks::Function as TitleFn;
use pegasus_hle::mips::{self as hle_mips, RangeAsk as MipRange, RangeKind as MipRangeKind};

use crate::title_mem::{
    AlignedBuf, TitleImage, unpoison_mutex, verify_call_site, verify_function_prologues,
};

pub(super) const TEXINFO_PTR_MASK: u64 = 0x1FFF_FFFF_FFFF_FFF8;

pub(super) struct MipRuntime {
    pub(super) spec: &'static pegasus_game::mips::Mips,
    pub(super) img: TitleImage,
}

static MIP_RUNTIME: OnceLock<MipRuntime> = OnceLock::new();

pub(super) fn runtime() -> &'static MipRuntime {
    MIP_RUNTIME
        .get()
        .expect("mip_bridge::install_bridge must initialize MIP_RUNTIME before title startup")
}

impl MipRuntime {
    pub(super) fn release_pool_bytes(&self, bytes: u64) {
        // SAFETY: Calls title `xmem_stream_pool_release(bytes)`.
        unsafe {
            let _ = self.img.call1(self.spec.calls.pool_release, bytes);
        }
    }

    pub(super) fn round_alloc_size(&self, bytes: u32) -> u32 {
        // SAFETY: Calls title `xmem_mip_round_alloc_size(bytes) -> u32`.
        unsafe { self.img.call1(self.spec.calls.round_size, u64::from(bytes)) as u32 }
    }

    pub(super) fn texinfo_name_hash(&self, texinfo_ptr: usize) -> u64 {
        // SAFETY: Calls title `tex_mip_texinfo_name_hash(texinfo_ptr)`.
        unsafe {
            self.img
                .call1(self.spec.calls.name_hash, texinfo_ptr as u64)
        }
    }

    pub(super) fn issue_stream_read(
        &self,
        texinfo_ptr: usize,
        entry_idx: u32,
        extra_off: u32,
        dst_ptr: *mut u8,
        byte_len: u32,
    ) {
        let calls = &self.spec.calls;
        // SAFETY: Queries file offset/object for `texinfo_ptr` and invokes 5-arg stream reader.
        unsafe {
            let file_off = self
                .img
                .call2(calls.file_offset, texinfo_ptr as u64, u64::from(entry_idx))
                .wrapping_add(u64::from(extra_off));
            let file_idx = u64::from(TitleImage::read::<u8>(texinfo_ptr + 4));
            let file_obj = self.img.call1(calls.file_object, file_idx);
            type StreamReadFn = extern "system" fn(u64, u64, u64, u64, u64) -> u64;
            let read_fn: StreamReadFn = self.img.fn_at(calls.read);
            read_fn(file_obj, file_off, dst_ptr as u64, 0, u64::from(byte_len));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_or_skip(
        &self,
        handle: u64,
        needs_read: bool,
        texinfo_ptr: usize,
        entry_idx: u32,
        extra_off: u32,
        dst_offset: u32,
        byte_len: u32,
    ) {
        if needs_read {
            let dst = hle_mips::read_into(handle, u64::from(dst_offset), u64::from(byte_len));
            self.issue_stream_read(texinfo_ptr, entry_idx, extra_off, dst, byte_len);
        } else {
            hle_mips::not_read(u64::from(byte_len));
        }
    }

    pub(super) fn take_texture_storage(&self, target_tex: u64, src_tex: u64) {
        // SAFETY: Calls title `tex_take_storage_or_release_deferred_q`.
        unsafe {
            let _ = self
                .img
                .call2(self.spec.calls.take_storage, target_tex, src_tex);
        }
    }

    pub(super) fn release_texture_ref(&self, tex: u64) {
        // SAFETY: Calls title `tex_release_ref`.
        unsafe {
            let _ = self.img.call1(self.spec.calls.release_ref, tex);
        }
    }

    pub(super) fn set_texture_min_mip(&self, tex: u64, first_mip: u32) {
        // SAFETY: Calls title `desc_texture_srv_set_min_mip(tex, 2, first_mip)`.
        unsafe {
            let _ = self
                .img
                .call3(self.spec.calls.set_min_mip, tex, 2, u64::from(first_mip));
        }
    }

    pub(super) fn set_slot_min_mip(&self, texinfo_ptr: usize, first_mip: u32) {
        // SAFETY: Calls title `tex_mip_slot_srv_set_min_mip(slot_idx, first_mip)`.
        unsafe {
            let slot_idx = u64::from(TitleImage::read::<u16>(texinfo_ptr + 6));
            let _ = self.img.call2(
                self.spec.calls.slot_set_min_mip,
                slot_idx,
                u64::from(first_mip),
            );
        }
    }

    pub(super) fn create_placed_texture(
        &self,
        owner_hash: u64,
        mip_class: MipClass,
        handle_addr: u64,
        view_bytes: u64,
    ) -> u64 {
        let mut placement = AlignedBuf::<48>::zeroed();
        placement.set_u64(0x10, handle_addr);
        placement.set_u64(0x18, view_bytes);
        let clear_val = AlignedBuf::<16>::zeroed();
        // SAFETY: Invokes 10-arg `tex_create_thunk` with live aligned stack blocks.
        unsafe {
            type CreateTexFn =
                extern "system" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
            let create_fn: CreateTexFn = self.img.fn_at(self.spec.calls.create_texture);
            create_fn(
                owner_hash,
                mip_class.desc_addr() as u64,
                1,
                2,
                placement.addr() as u64,
                8,
                0,
                clear_val.addr() as u64,
                0,
                0,
            )
        }
    }

    pub(super) fn build_d3d_desc(&self, out: &mut AlignedBuf<56>, desc_addr: usize, bind: u16) {
        // SAFETY: Calls title `tex_desc_to_d3d_desc_thunk(out, desc, bind, 1)`.
        unsafe {
            let _ = self.img.call4(
                self.spec.calls.d3d_desc,
                out.mut_addr() as u64,
                desc_addr as u64,
                u64::from(bind),
                1,
            );
        }
    }

    pub(super) fn is_state_tracked(&self, tex_addr: usize) -> bool {
        // SAFETY: Compares texture track index (`+0x12`) against title global tracked count.
        unsafe {
            let idx = TitleImage::read::<u16>(tex_addr + 0x12);
            let limit: u16 = self.img.global_unaligned(self.spec.globals.tracked);
            idx.wrapping_sub(1) < limit
        }
    }

    pub(super) fn class_for_key(&self, key: u32) -> MipClass {
        let base = self.img.rva(self.spec.globals.classes);
        MipClass(base + 56 * ((key as usize) & 0x0FFF))
    }

    pub(super) fn class_of(&self, texinfo_ptr: usize) -> MipClass {
        // SAFETY: First dword of `texinfo` holds class key.
        let key = unsafe { TitleImage::read::<u32>(texinfo_ptr) };
        self.class_for_key(key)
    }

    pub(super) fn content_identity(&self, texinfo_ptr: usize) -> Option<hle_mips::ContentName> {
        // SAFETY: Reads file record from global file table indexed by `texinfo+4`.
        unsafe {
            let file_idx = usize::from(TitleImage::read::<u8>(texinfo_ptr + 4));
            let file_rec = TitleImage::read::<usize>(
                self.img.rva(self.spec.globals.files) + size_of::<usize>() * file_idx,
            );
            if file_rec == 0 {
                return None;
            }
            let first_info = TitleImage::read::<usize>(file_rec);
            let byte_delta = texinfo_ptr.checked_sub(first_info)? & 0x7_FFFF_FFF8;
            let path_hash = TitleImage::read::<u32>(file_rec + 36);
            Some(hle_mips::ContentName {
                path_hash,
                index: (byte_delta / 8) as u32,
            })
        }
    }

    pub(super) fn slot_of(&self, texinfo_ptr: usize) -> MipSlot {
        // SAFETY: Global slots pointer indexed by 16-bit slot index at `texinfo+6`.
        unsafe {
            let slots_base: usize = self.img.global_unaligned(self.spec.globals.slots);
            let slot_idx = usize::from(TitleImage::read::<u16>(texinfo_ptr + 6));
            MipSlot(slots_base + 16 * slot_idx)
        }
    }
}

// === Typed Views of Title Mip-Streaming Structures ===

#[derive(Clone, Copy)]
pub(super) struct MipClass(pub(super) usize);

impl MipClass {
    fn word_at(self, off: usize) -> u16 {
        // SAFETY: Offset lies within 56-byte title class table record.
        unsafe { TitleImage::read(self.0 + off) }
    }

    pub(super) fn key(self) -> u32 {
        // SAFETY: Class record header dword.
        unsafe { TitleImage::read(self.0) }
    }

    fn flags_dword(self) -> u32 {
        // SAFETY: Class record dword `+4`.
        unsafe { TitleImage::read(self.0 + 4) }
    }

    pub(super) fn whole_reload_cap(self) -> u32 {
        (self.flags_dword() >> 24) & 7
    }

    pub(super) fn defers_view_update(self) -> bool {
        (self.flags_dword() & 0x0800_0000) != 0
    }

    pub(super) fn level_entry_count(self) -> u32 {
        (self.flags_dword() & 7) + u32::from(self.key() >= 0x1000_0000)
    }

    pub(super) fn first_entry_for(self, count: u32) -> u32 {
        self.level_entry_count().wrapping_sub(count)
    }

    pub(super) fn entry_offset_4k(self, entry: u32) -> u16 {
        self.word_at(24 + 2 * (entry as usize))
    }

    pub(super) fn entry_pages_4k(self, entry: u32) -> u16 {
        self.word_at(32 + 2 * (entry as usize))
    }

    pub(super) fn slice_count(self) -> u16 {
        self.word_at(40)
    }

    pub(super) fn slice_stride_4k(self) -> u16 {
        self.word_at(42)
    }

    pub(super) fn full_bytes(self) -> u32 {
        // SAFETY: Class record dword `+44`.
        unsafe { TitleImage::read(self.0 + 44) }
    }

    pub(super) fn in_place_base_off(self) -> u16 {
        self.word_at(48)
    }

    pub(super) fn desc_addr(self) -> usize {
        self.0.wrapping_add(8)
    }
}

#[derive(Clone, Copy)]
pub(super) struct MipSlot(usize);

impl MipSlot {
    pub(super) fn texture(self) -> u64 {
        // SAFETY: 16-byte mip slot `+0`.
        unsafe { TitleImage::read(self.0) }
    }

    pub(super) fn set_texture(self, tex: u64) {
        // SAFETY: 16-byte mip slot `+0`.
        unsafe { TitleImage::write(self.0, tex) };
    }

    pub(super) fn clear_texture(self) {
        self.set_texture(0);
    }

    pub(super) fn state_dword(self) -> u32 {
        // SAFETY: 16-byte mip slot `+8`.
        unsafe { TitleImage::read(self.0 + 8) }
    }

    pub(super) fn pending_loads(self) -> &'static AtomicU8 {
        // SAFETY: Title mutates slot `+11` atomically with `lock` instructions.
        unsafe { &*(self.0.wrapping_add(11) as *const AtomicU8) }
    }

    pub(super) fn requested_levels(self) -> u8 {
        // SAFETY: 16-byte mip slot `+12`.
        unsafe { TitleImage::read(self.0 + 12) }
    }

    pub(super) fn set_requested_levels(self, levels: u32) {
        // SAFETY: 16-byte mip slot `+12`.
        unsafe { TitleImage::write(self.0 + 12, levels as u8) };
    }

    pub(super) fn resident_levels(self) -> u8 {
        // SAFETY: 16-byte mip slot `+14`.
        unsafe { TitleImage::read(self.0 + 14) }
    }

    pub(super) fn set_resident_levels(self, levels: u32) {
        // SAFETY: 16-byte mip slot `+14`.
        unsafe { TitleImage::write(self.0 + 14, levels as u8) };
    }

    pub(super) fn visible_first_mip(self, mip_class: MipClass) -> u32 {
        let active = self.requested_levels().min(self.resident_levels());
        if active != 0 {
            mip_class.first_entry_for(u32::from(active))
        } else {
            15
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct MipJobEntry(pub(super) usize);

impl MipJobEntry {
    pub(super) fn header_word(self) -> u64 {
        // SAFETY: 16-byte job entry `+0`.
        unsafe { TitleImage::read(self.0) }
    }

    pub(super) fn texinfo(self) -> usize {
        (self.header_word() & TEXINFO_PTR_MASK) as usize
    }

    pub(super) fn current_levels(self) -> u32 {
        (self.header_word() & 7) as u32
    }

    pub(super) fn target_levels(self) -> u32 {
        (self.header_word() >> 61) as u32
    }

    pub(super) fn mem_handle(self) -> u64 {
        // SAFETY: 16-byte job entry `+8`.
        unsafe { TitleImage::read(self.0 + 8) }
    }

    pub(super) fn set_mem_handle(self, val: u64) {
        // SAFETY: 16-byte job entry `+8`.
        unsafe { TitleImage::write(self.0 + 8, val) };
    }
}

// === Common Texture Helpers, Diagnostics, & Handle Accounting ===

#[inline]
pub(super) fn read_tex_memory(tex: u64) -> u64 {
    // SAFETY: Live title texture object `+0x18`.
    unsafe { TitleImage::read(tex as usize + 0x18) }
}

#[inline]
pub(super) fn write_tex_memory(tex: u64, val: u64) {
    // SAFETY: Live title texture object `+0x18`.
    unsafe { TitleImage::write(tex as usize + 0x18, val) };
}

pub(super) fn resolve_texture_gpu_addr(tex_addr: usize) -> u64 {
    // SAFETY: Live title texture object; checks optional D3D resource at `+0x20`.
    unsafe {
        let d3d_res = TitleImage::read::<usize>(tex_addr + 0x20);
        if d3d_res != 0 {
            type GpuAddrFn = extern "system" fn(usize) -> u64;
            let get_addr: GpuAddrFn = TitleImage::vtable_fn(d3d_res, 0x58);
            get_addr(d3d_res)
        } else {
            TitleImage::read::<u64>(tex_addr + 0x18)
        }
    }
}

#[inline]
pub(super) fn is_block_format(fmt: u8) -> bool {
    fmt.wrapping_sub(70) < 15 || fmt.wrapping_sub(94) < 6 || fmt.wrapping_sub(121) < 4
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum WarningKind {
    InvalidHandle = 0,
    SmallSizeDrift = 1,
    GpuAddrOnMipHandle = 2,
    AliasViewOnHandle = 3,
    CpuReaderHandle = 4,
    CpuReaderFit = 5,
    LoadedMemUnexpected = 6,
    LoadedLayoutDrift = 7,
    LoadedCopyDest = 8,
    CpuViewLayoutDrift = 9,
    ColourRampNoHandle = 10,
}

static WARN_FLAGS: [AtomicBool; 11] = [const { AtomicBool::new(false) }; 11];

pub(super) fn warn_once(kind: WarningKind, msg: impl FnOnce() -> String) {
    if !WARN_FLAGS[kind as usize].swap(true, AtomicOrd::Relaxed) {
        tracing::warn!("mip_bridge: {}", msg());
    }
}

pub(super) fn abort_untranscribed(title_va: u64, reason: &str) -> ! {
    tracing::error!(
        va = format_args!("{title_va:#x}"),
        reason,
        "mip_bridge: hit untranscribed title branch; aborting"
    );
    std::process::abort()
}

static SMALL_HANDLE_BYTES: LazyLock<StdMutex<HashMap<u64, u32>>> =
    LazyLock::new(|| StdMutex::new(HashMap::new()));
static SMALL_HANDLE_COUNT: AtomicUsize = AtomicUsize::new(0);
static CPU_READER_HANDLES: LazyLock<StdMutex<HashSet<u64>>> =
    LazyLock::new(|| StdMutex::new(HashSet::new()));
static CPU_READER_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(super) fn is_small_range(rounded_bytes: u32) -> bool {
    (rounded_bytes as u16) != 0
}

pub(super) fn is_cpu_reader_handle(handle: u64) -> bool {
    if CPU_READER_COUNT.load(AtomicOrd::Acquire) == 0 {
        return false;
    }
    unpoison_mutex(&CPU_READER_HANDLES).contains(&handle)
}

pub(super) fn allocate_mip_handle(
    rt: &MipRuntime,
    range_kind: MipRangeKind,
    texinfo_ptr: usize,
    mip_class: MipClass,
    first_entry: u32,
    byte_len: u32,
    name_hash: u64,
) -> u64 {
    let mut d3d_desc = AlignedBuf::<56>::zeroed();
    rt.build_d3d_desc(&mut d3d_desc, mip_class.desc_addr(), 8);
    let is_cpu_read = name_hash == rt.spec.globals.readback_hash;

    let d_addr = mip_class.desc_addr();
    // SAFETY: Reads texture description fields inside class table record.
    let (arr_sz, dim_kind, mip_cnt, flags12, flags13_signed) = unsafe {
        (
            TitleImage::read::<u16>(d_addr + 4),
            TitleImage::read::<u8>(d_addr + 6),
            TitleImage::read::<u8>(d_addr + 0x0A),
            TitleImage::read::<u8>(d_addr + 0x0C),
            TitleImage::read::<i8>(d_addr + 0x0D),
        )
    };
    let shifted_cube = range_kind == MipRangeKind::Whole
        && dim_kind == 2
        && arr_sz < 7
        && flags13_signed >= 0
        && (flags12 & 0x10) == 0
        && first_entry != u32::from(mip_cnt).wrapping_sub(1);

    // SAFETY: First 8 bytes of class entry hold its packed class header.
    let class_qword = unsafe { TitleImage::read::<u64>(mip_class.0) };
    let range_spec = MipRange {
        kind: range_kind,
        texinfo_label: texinfo_ptr,
        class_key: class_qword,
        console_desc: std::array::from_fn(|i| d3d_desc.get_u32(4 * i)),
        first_level: first_entry,
        size: u64::from(byte_len),
        cpu_reads_level0: is_cpu_read,
        starts_at_first: shifted_cube,
        content_name: rt.content_identity(texinfo_ptr),
        name_hash,
    };
    let out_handle = hle_mips::hand_out(&range_spec);
    if is_cpu_read {
        let mut readers = unpoison_mutex(&CPU_READER_HANDLES);
        if readers.insert(out_handle) {
            CPU_READER_COUNT.store(readers.len(), AtomicOrd::Release);
        }
    }
    out_handle
}

pub(super) fn allocate_whole_handle_counted(
    rt: &MipRuntime,
    texinfo_ptr: usize,
    mip_class: MipClass,
    first_entry: u32,
    rounded_bytes: u32,
    name_hash: u64,
    small_counter: &mut i32,
) -> u64 {
    let handle = allocate_mip_handle(
        rt,
        MipRangeKind::Whole,
        texinfo_ptr,
        mip_class,
        first_entry,
        rounded_bytes,
        name_hash,
    );
    if is_small_range(rounded_bytes) {
        let mut smalls = unpoison_mutex(&SMALL_HANDLE_BYTES);
        smalls.insert(handle, rounded_bytes);
        SMALL_HANDLE_COUNT.store(smalls.len(), AtomicOrd::Release);
        *small_counter = small_counter.wrapping_add(rounded_bytes as i32);
    }
    handle
}

pub(super) fn release_whole_handle(handle: u64, rounded_bytes: u32) -> Option<u32> {
    if !hle_mips::is_handle(handle) {
        warn_once(WarningKind::InvalidHandle, || {
            format!("whole release given non-handle {handle:#x}")
        });
        return None;
    }
    let tracked = if SMALL_HANDLE_COUNT.load(AtomicOrd::Acquire) != 0 {
        let mut smalls = unpoison_mutex(&SMALL_HANDLE_BYTES);
        let removed = smalls.remove(&handle);
        if removed.is_some() {
            SMALL_HANDLE_COUNT.store(smalls.len(), AtomicOrd::Release);
        }
        removed
    } else {
        None
    };
    if CPU_READER_COUNT.load(AtomicOrd::Acquire) != 0 {
        let mut readers = unpoison_mutex(&CPU_READER_HANDLES);
        if readers.remove(&handle) {
            CPU_READER_COUNT.store(readers.len(), AtomicOrd::Release);
        }
    }
    hle_mips::release(handle);
    match tracked {
        Some(prev_sz) if prev_sz != rounded_bytes => {
            warn_once(WarningKind::SmallSizeDrift, || {
                format!("small handle released at {rounded_bytes:#x} B (tracked {prev_sz:#x} B)")
            });
            Some(prev_sz)
        }
        Some(prev_sz) => Some(prev_sz),
        None if is_small_range(rounded_bytes) => {
            warn_once(WarningKind::SmallSizeDrift, || {
                format!("small handle released at {rounded_bytes:#x} B without tracked count")
            });
            Some(rounded_bytes)
        }
        None => None,
    }
}

pub(super) fn release_in_place_handle(handle: u64) {
    if !hle_mips::is_handle(handle) {
        warn_once(WarningKind::InvalidHandle, || {
            format!("in-place release given non-handle {handle:#x}")
        });
        return;
    }
    if CPU_READER_COUNT.load(AtomicOrd::Acquire) != 0 {
        let mut readers = unpoison_mutex(&CPU_READER_HANDLES);
        if readers.remove(&handle) {
            CPU_READER_COUNT.store(readers.len(), AtomicOrd::Release);
        }
    }
    hle_mips::release(handle);
}

pub(super) fn set_in_place_levels(handle: u64, first_entry: u32) {
    if hle_mips::is_handle(handle) {
        hle_mips::set_levels(handle, first_entry);
    } else {
        warn_once(WarningKind::InvalidHandle, || {
            format!("in-place level update on non-handle {handle:#x}")
        });
    }
}

// === Transactional Installer ===

/// Verifies and replaces all mip-streaming, texture view, loaded-texture, and
/// CPU reader entry points plus both colour-ramp call sites before title startup.
pub fn install_bridge(build_hash: &str, img: TitleImage) -> Result<(), String> {
    let Some(spec) = pegasus_game::mips::mips(build_hash) else {
        return Err(String::from(
            "mip_bridge hook table unavailable for this build; handle-backed textures cannot run",
        ));
    };

    let mut hook_table: Vec<(&str, &TitleFn, usize)> = vec![
        (
            "tex_mip_residency_update_q",
            &spec.residency_update,
            mip_residency::hook_residency_update as *const () as usize,
        ),
        (
            "tex_mip_release_levels_q",
            &spec.release_levels,
            mip_residency::hook_release_levels as *const () as usize,
        ),
        (
            "tex_mip_release_ready_q",
            &spec.release_ready,
            mip_residency::hook_release_ready as *const () as usize,
        ),
        (
            "tex_mip_drop_ready_q",
            &spec.drop_ready,
            mip_residency::hook_drop_ready as *const () as usize,
        ),
        (
            "tex_mip_swap_in_levels",
            &spec.swap_in,
            mip_residency::hook_swap_in as *const () as usize,
        ),
        (
            "tex_mip_slot_free_memory_q",
            &spec.slot_free_memory,
            mip_residency::hook_slot_free_memory as *const () as usize,
        ),
        (
            "tex_get_gpu_address",
            &spec.gpu_address,
            views::hook_gpu_address as *const () as usize,
        ),
        (
            "desc_write_texture_srv",
            &spec.write_view,
            views::hook_write_view as *const () as usize,
        ),
        (
            "desc_rewrite_texture_srv_mip_range",
            &spec.rewrite_view,
            views::hook_rewrite_view as *const () as usize,
        ),
        (
            "tex_hashed_texture_readback_once_q",
            &spec.readback_once,
            loaded::hook_readback_once as *const () as usize,
        ),
        (
            "tex_init_loaded_q",
            &spec.init_loaded,
            loaded::hook_init_loaded as *const () as usize,
        ),
        (
            "tex_release",
            &spec.release,
            loaded::hook_tex_release as *const () as usize,
        ),
        (
            "tex_bc_readback_sync_level0_q",
            &spec.bc_level0,
            loaded::hook_bc_level0 as *const () as usize,
        ),
        (
            "tex_wind_entry_level_readbacks_create_q",
            &spec.wind_levels,
            loaded::hook_wind_levels as *const () as usize,
        ),
        (
            "tex_rows_u32_read_from_memory_q",
            &spec.rows_from_memory,
            loaded::hook_rows_from_memory as *const () as usize,
        ),
    ];
    for (&(label, hook_fn), fill_spec) in loaded::CPU_VIEW_FILL_HOOKS.iter().zip(&spec.fills) {
        hook_table.push((label, &fill_spec.function, hook_fn as *const () as usize));
    }

    // SAFETY: Image mapped and idle prior to title execution.
    if let Err((label, rva)) = unsafe { verify_function_prologues(img, &hook_table) } {
        return Err(format!(
            "mip_bridge prologue mismatch for {label} at title+{rva:#x}"
        ));
    }

    let ramp_calls = [
        (
            "tex_cpu_address_of_q",
            &spec.ramp_address,
            loaded::hook_ramp_address as *const () as usize,
        ),
        (
            "tex_xg_layout_create_q",
            &spec.ramp_layout,
            loaded::hook_ramp_layout as *const () as usize,
        ),
    ];
    for &(label, call_site, _) in &ramp_calls {
        // SAFETY: Image mapped and readable at call site.
        if !unsafe { verify_call_site(img, call_site) } {
            let rva = call_site.rva;
            return Err(format!(
                "mip_bridge colour-ramp call mismatch for {label} at title+{rva:#x}"
            ));
        }
    }

    let _ = MIP_RUNTIME.set(MipRuntime { spec, img });

    for (label, call_site, target_fn) in ramp_calls {
        let rva = call_site.rva;
        // SAFETY: Direct call sites verified above prior to startup.
        if let Err(err) = unsafe { img.install_call_site(call_site, target_fn) } {
            let msg = format!(
                "mip_bridge colour-ramp call patch failed for {label} at title+{rva:#x}: {err}"
            );
            panic!("{msg}");
        }
        tracing::debug!("mip_bridge: retargeted colour-ramp {label} at title+{rva:#x}");
    }

    for (label, func, target_fn) in hook_table {
        let rva = func.rva;
        // SAFETY: Prologues verified above; no title threads running yet.
        if let Err(err) = unsafe { img.install_replace(func, target_fn) } {
            let msg = format!(
                "mip_bridge replace failed after verification for {label} at title+{rva:#x}: {err}"
            );
            panic!("{msg}");
        }
        tracing::debug!("mip_bridge: replaced {label} at title+{rva:#x}");
    }

    Ok(())
}
