//! Memory-management, paging, write-combined heap, range-allocator, BVH arena,
//! and descriptor-slot hooks for the mapped title image.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use pegasus_game::hooks::{Function as TitleFn, ReadbackCalls};
use pegasus_hle::{
    bvh as hle_bvh,
    modules::{dstorage as hle_dstorage, xmem as hle_xmem},
    pager as hle_pager, pieces as hle_pieces, slotfree as hle_slotfree, streamed as hle_streamed,
    texevents as hle_texevents, wcdemand as hle_wcdemand, wcheap as hle_wcheap,
};

use crate::title_mem::{AlignedBuf, TitleImage, TrampolineSlot, verify_function_prologues};

// === Constant Buffer Upload Alignment (16 B -> 256 B) ===

/// Patches transient-pool constant buffer uploads from 16-byte to 256-byte
/// alignment (`mov r8d, 0x10` -> `mov r8d, 0x100`) so table CBVs bind in place.
pub fn constant_uploads(build_hash: &str, img: TitleImage) {
    let Some(cfg) =
        pegasus_game::hooks::hooks(build_hash).filter(|h| !h.constant_alignments.is_empty())
    else {
        tracing::warn!("title_hooks: no constant alignment table for this build");
        return;
    };
    let mut patched = 0usize;
    for &rva in cfg.constant_alignments {
        // SAFETY: Exact build hash verified; replaces 6-byte `mov r8d, 0x10` with `0x100`.
        let patch_res = unsafe {
            img.install_patch(
                rva,
                &[0x41, 0xB8, 0x10, 0x00, 0x00, 0x00],
                &[0x41, 0xB8, 0x00, 0x01, 0x00, 0x00],
            )
        };
        match patch_res {
            Ok(()) => patched += 1,
            Err(err) => {
                tracing::warn!(
                    "title_hooks: constant alignment patch failed at title+{rva:#x}: {err}"
                );
            }
        }
    }
    tracing::debug!(
        patched,
        total = cfg.constant_alignments.len(),
        "title_hooks: patched constant buffer uploads to 256-byte alignment"
    );
}

// === Write-Combined Heap & Alias Pool Capacity Expansion ===

const EXPANDED_WC_HEAP_BYTES: u64 = 0xF000_0000;
const EXPANDED_ALIAS_PAGES: u32 = 0x8000;

static WC_ALLOC_ORIG: TrampolineSlot = TrampolineSlot::empty();
static WC_FREE_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_wc_heap_alloc(allocator: u64, size: u64, align: u64) -> u64 {
    // SAFETY: Matches 3-arg `xmem_extheap_alloc_vfn`.
    let orig: extern "system" fn(u64, u64, u64) -> u64 = unsafe { WC_ALLOC_ORIG.load_fn() };
    let ptr = orig(allocator, size, align);
    hle_wcdemand::allocated(allocator as usize, ptr as usize, size as usize);
    ptr
}

extern "system" fn hook_wc_heap_free(allocator: u64, addr: u64) -> u64 {
    hle_wcdemand::freeing(allocator as usize, addr as usize);
    // SAFETY: Matches 2-arg `xmem_extheap_free_vfn`.
    let orig: extern "system" fn(u64, u64) -> u64 = unsafe { WC_FREE_ORIG.load_fn() };
    orig(allocator, addr)
}

fn encode_rip_lea7(
    inst_addr: usize,
    opcode_prefix: [u8; 3],
    target_addr: usize,
) -> Option<[u8; 7]> {
    let disp = i32::try_from(target_addr as i64 - (inst_addr + 7) as i64).ok()?;
    let mut encoded = [0u8; 7];
    encoded[..3].copy_from_slice(&opcode_prefix);
    encoded[3..7].copy_from_slice(&disp.to_le_bytes());
    Some(encoded)
}

/// Expands the write-combined heap reservation (with demand commit), relocates
/// the alias pool page table to accommodate 2 GiB (`0x8000` pages), and arms
/// transient draw/constant/descriptor chunk pool expansion (`PEGASUS_TRANSIENT_CHUNKS`).
pub fn capacities(build_hash: &str, img: TitleImage) {
    transient_pool(build_hash, img);
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.capacities.as_ref())
    else {
        tracing::warn!("title_hooks: no capacity table for this build");
        return;
    };
    pegasus_hle::note_title_wc_allocator(img.rva(cfg.wc_heap_allocator));

    let wc_hooks: [(&str, &TitleFn, usize, &TrampolineSlot); 2] = [
        (
            "xmem_extheap_alloc_vfn",
            &cfg.wc_heap_alloc,
            hook_wc_heap_alloc as *const () as usize,
            &WC_ALLOC_ORIG,
        ),
        (
            "xmem_extheap_free_vfn",
            &cfg.wc_heap_free,
            hook_wc_heap_free as *const () as usize,
            &WC_FREE_ORIG,
        ),
    ];
    let wc_check: [(&str, &TitleFn, usize); 2] = [
        (wc_hooks[0].0, wc_hooks[0].1, wc_hooks[0].2),
        (wc_hooks[1].0, wc_hooks[1].1, wc_hooks[1].2),
    ];

    // SAFETY: Mapped image prior to title startup.
    let prologues_ok = unsafe { verify_function_prologues(img, &wc_check) };
    match prologues_ok {
        Err((label, rva)) => {
            tracing::warn!(
                "title_hooks: capacities prologue mismatch for {label} at title+{rva:#x}"
            );
        }
        Ok(()) => {
            let mut all_ok = true;
            for (label, func, hook_fn, slot) in wc_hooks {
                // SAFETY: Verified prologues before title startup.
                if let Err(err) = unsafe { img.install_detour(func, hook_fn, slot) } {
                    tracing::warn!(
                        "title_hooks: detour failed for {label} at title+{:#x}: {err}",
                        func.rva
                    );
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                hle_wcdemand::arm(img.rva(cfg.wc_heap_allocator));
                tracing::debug!("title_hooks: write-combined heap demand-commit armed");
            }
        }
    }

    let mut patched_rows = 0usize;
    for &(rva, stock_size) in &cfg.wc_heap {
        // SAFETY: Verified table entry inside mapped image.
        let patch_res = unsafe {
            img.install_patch(
                rva,
                &stock_size.to_le_bytes(),
                &EXPANDED_WC_HEAP_BYTES.to_le_bytes(),
            )
        };
        match patch_res {
            Ok(()) => patched_rows += 1,
            Err(err) => {
                tracing::warn!("title_hooks: WC heap size patch failed at title+{rva:#x}: {err}");
            }
        }
    }
    tracing::debug!(
        patched_rows,
        total = cfg.wc_heap.len(),
        bytes = format_args!("{EXPANDED_WC_HEAP_BYTES:#x}"),
        "title_hooks: expanded write-combined heap capacity"
    );

    let new_table = match pegasus_loader::near_data(
        img.rva(cfg.alias_page_table),
        (EXPANDED_ALIAS_PAGES as usize) * size_of::<u64>(),
    ) {
        Ok(addr) => addr,
        Err(err) => {
            tracing::warn!("title_hooks: alias page table relocation skipped: {err}");
            return;
        }
    };

    let orig_table = img.rva(cfg.alias_page_table);
    let mut retargeted = 0usize;
    for &(rva, prefix) in &cfg.alias_page_table_uses {
        let site_addr = img.rva(rva);
        let outcome = match (
            encode_rip_lea7(site_addr, prefix, orig_table),
            encode_rip_lea7(site_addr, prefix, new_table),
        ) {
            (Some(old_code), Some(new_code)) => {
                // SAFETY: Rewrites RIP-relative `lea` to point to relocated near-data table.
                unsafe { img.install_patch(rva, &old_code, &new_code) }.map_err(|e| e.to_string())
            }
            _ => Err("relocated alias table exceeds RIP-relative i32 range".to_owned()),
        };
        if let Err(err) = outcome {
            tracing::warn!(
                "title_hooks: alias page table retarget failed at title+{rva:#x}: {err}"
            );
            break;
        }
        retargeted += 1;
    }

    if retargeted < cfg.alias_page_table_uses.len() {
        for &(rva, prefix) in &cfg.alias_page_table_uses[..retargeted] {
            let site_addr = img.rva(rva);
            if let (Some(old_code), Some(new_code)) = (
                encode_rip_lea7(site_addr, prefix, orig_table),
                encode_rip_lea7(site_addr, prefix, new_table),
            ) {
                // SAFETY: Rolls back partial retargeting before title startup.
                let _ = unsafe { img.install_patch(rva, &new_code, &old_code) };
            }
        }
        return;
    }

    let mut patched_counts = 0usize;
    for &(rva, opcode, stock_pages) in &cfg.alias_pages {
        let build_mov = |imm: u32| -> [u8; 5] {
            let mut buf = [opcode; 5];
            buf[1..5].copy_from_slice(&imm.to_le_bytes());
            buf
        };
        // SAFETY: Replaces 5-byte `mov reg, imm32` page count immediate.
        let patch_res = unsafe {
            img.install_patch(
                rva,
                &build_mov(stock_pages),
                &build_mov(EXPANDED_ALIAS_PAGES),
            )
        };
        match patch_res {
            Ok(()) => patched_counts += 1,
            Err(err) => {
                tracing::warn!(
                    "title_hooks: alias page count patch failed at title+{rva:#x}: {err}"
                );
            }
        }
    }
    if patched_counts > 0 {
        pegasus_hle::alias_pool_pages(EXPANDED_ALIAS_PAGES as usize);
    }
    tracing::debug!(
        pages = format_args!("{EXPANDED_ALIAS_PAGES:#x}"),
        mib = (EXPANDED_ALIAS_PAGES as usize) >> 4,
        patched_counts,
        table = format_args!("{new_table:#x}"),
        "title_hooks: expanded alias pool capacity"
    );
}

// === 16-Bit Range Allocator Concurrency & Sentinel Hardening ===

struct RangeAllocatorState {
    lock_obj: usize,
    lock_fn: usize,
    unlock_fn: usize,
    capacity_addr: usize,
    watermark_addr: usize,
    head_a_addr: usize,
    head_b_addr: usize,
}

static RANGE_STATE: OnceLock<RangeAllocatorState> = OnceLock::new();
static SLOT_ENSURE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static RANGE_GEOM_LOGGED: AtomicBool = AtomicBool::new(false);

fn log_range_geometry_once(state: &RangeAllocatorState) {
    if RANGE_GEOM_LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    // SAFETY: Reads four static title allocator globals inside mapped image.
    let (cap_val, wm_val, ha_val, hb_val) = unsafe {
        (
            TitleImage::read_volatile::<u32>(state.capacity_addr),
            TitleImage::read_volatile::<u16>(state.watermark_addr),
            TitleImage::read_volatile::<u16>(state.head_a_addr),
            TitleImage::read_volatile::<u16>(state.head_b_addr),
        )
    };
    tracing::info!(
        capacity = cap_val,
        watermark = wm_val,
        head_a = ha_val,
        head_b = hb_val,
        adjacent_heads = ha_val.wrapping_add(1) == hb_val,
        "title_hooks: range allocator live geometry"
    );
}

unsafe extern "system" fn hook_slot_ensure_serialized(me: usize, len: u32, at: usize) -> usize {
    let state = RANGE_STATE
        .get()
        .expect("RANGE_STATE initialized prior to detour installation");
    log_range_geometry_once(state);
    // SAFETY: Lock/unlock pointers and trampoline target verified before detour placement.
    unsafe {
        let acquire: unsafe extern "system" fn(usize) = std::mem::transmute(state.lock_fn);
        let release: unsafe extern "system" fn(usize) = std::mem::transmute(state.unlock_fn);
        let orig: unsafe extern "system" fn(usize, u32, usize) -> usize =
            SLOT_ENSURE_ORIG.load_fn();
        acquire(state.lock_obj);
        let res = orig(me, len, at);
        release(state.lock_obj);
        res
    }
}

/// Serializes the title's 16-bit range allocator slot-ensure path under its own
/// recursive critical section and hardens `is_free_node` (`je` -> `jbe`) against
/// `-1` sentinel nodes.
pub fn range_allocator(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.range_allocator.as_ref())
    else {
        tracing::warn!("title_hooks: no range allocator table for this build");
        return;
    };
    let _ = RANGE_STATE.set(RangeAllocatorState {
        lock_obj: img.rva(cfg.lock_object),
        lock_fn: img.rva(cfg.lock),
        unlock_fn: img.rva(cfg.unlock),
        capacity_addr: img.rva(cfg.capacity),
        watermark_addr: img.rva(cfg.watermark),
        head_a_addr: img.rva(cfg.head_a),
        head_b_addr: img.rva(cfg.head_b),
    });

    let ensure_fn = &cfg.slot_ensure;
    // SAFETY: Verified 15-byte prologue with no RIP-relative operands prior to title startup.
    let ensure_res = unsafe {
        img.install_detour(
            ensure_fn,
            hook_slot_ensure_serialized as *const () as usize,
            &SLOT_ENSURE_ORIG,
        )
    };
    match ensure_res {
        Ok(()) => tracing::info!(
            rva = format_args!("{:#x}", ensure_fn.rva),
            "title_hooks: serialized range allocator slot_ensure under recursive lock"
        ),
        Err(err) => tracing::warn!(
            "title_hooks: range allocator slot_ensure detour failed at title+{:#x}: {err}",
            ensure_fn.rva
        ),
    }

    let head_patch = &cfg.is_free_node_head;
    // SAFETY: Same-length 1-byte conditional branch hardening (`je` -> `jbe`).
    let patch_res = unsafe { img.install_patch(head_patch.rva, head_patch.old, head_patch.new) };
    match patch_res {
        Ok(()) => tracing::info!(
            rva = format_args!("{:#x}", head_patch.rva),
            "title_hooks: hardened range allocator free-node sentinel check"
        ),
        Err(err) => tracing::warn!(
            "title_hooks: range allocator free-node patch failed at title+{:#x}: {err}",
            head_patch.rva
        ),
    }
}

// === Streamed Chunks & Pager Window Tracking ===

static RELEASE_CHUNK_ORIG: TrampolineSlot = TrampolineSlot::empty();
static RELEASE_MAP_ORIG: TrampolineSlot = TrampolineSlot::empty();
static VERTEX_FILL_ORIGS: [TrampolineSlot; 3] = [const { TrampolineSlot::empty() }; 3];
static PAGER_WINDOW_ADDRS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

pub(super) fn pager_windows_ready() -> bool {
    PAGER_WINDOW_ADDRS[0].load(Ordering::Relaxed) != 0
}

pub(super) fn current_pager_windows() -> hle_streamed::PagerWindows {
    // SAFETY: Three 8-byte global addresses inside the mapped title image.
    let load_word = |idx: usize| unsafe {
        TitleImage::read_volatile::<usize>(PAGER_WINDOW_ADDRS[idx].load(Ordering::Relaxed))
    };
    hle_streamed::PagerWindows {
        cpu_window: load_word(0),
        span: load_word(1),
        gpu_window: load_word(2),
    }
}

/// # Safety
/// `map` must point to a live `rage_resource_map` passed by the title.
unsafe fn extract_physical_chunks(map: *const u8) -> Vec<(usize, usize)> {
    // SAFETY: Header bytes `+0` (virtual count) and `+1` (physical count), followed by
    // 24-byte `{src, dst, size}` records starting at `+16`.
    unsafe {
        let virt_cnt = usize::from(map.read());
        let phys_cnt = usize::from(map.add(1).read());
        let mut out = Vec::with_capacity(phys_cnt);
        for idx in virt_cnt..(virt_cnt + phys_cnt) {
            let entry = (map as usize) + 16 + 24 * idx;
            let dst = TitleImage::read::<u64>(entry + 8) as usize;
            let len = TitleImage::read::<u64>(entry + 16) as usize;
            out.push((dst, len));
        }
        out
    }
}

extern "system" fn hook_chunks_placed(map: *const u8) {
    // SAFETY: Live title resource map.
    let chunks = unsafe { extract_physical_chunks(map) };
    hle_streamed::placed(current_pager_windows(), &chunks);
}

extern "system" fn hook_chunk_released(addr: u64, byte_len: u64, is_physical: u64) -> u64 {
    // SAFETY: Matches 3-arg `xmem_stream_free_single_chunk_q`.
    let orig: extern "system" fn(u64, u64, u64) -> u64 = unsafe { RELEASE_CHUNK_ORIG.load_fn() };
    if (is_physical & 0xFF) != 0 {
        let rel_kind = hle_streamed::ChunkRelease::SingleChunk;
        hle_streamed::released(
            current_pager_windows(),
            addr as usize,
            byte_len as usize,
            rel_kind,
        );
    }
    orig(addr, byte_len, is_physical)
}

extern "system" fn hook_map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: Matches 2-arg `xmem_resource_map_release_q`.
    let orig: extern "system" fn(usize, *const u8) -> u64 = unsafe { RELEASE_MAP_ORIG.load_fn() };
    // SAFETY: Live resource map header & chunks.
    let (all_pages, chunks) = unsafe {
        (
            TitleImage::read::<u16>((map as usize) + 2) != 0,
            extract_physical_chunks(map),
        )
    };
    let wins = current_pager_windows();
    let rel_kind = hle_streamed::ChunkRelease::MapReturn;
    for (addr, len) in chunks {
        if addr != 0 && (all_pages || len < 0x801) {
            hle_streamed::released(wins, addr, len, rel_kind);
        }
    }
    orig(manager, map)
}

fn dispatch_vertex_copy_fill<const IDX: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: Matches 4-arg vertex copy filler routine.
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { VERTEX_FILL_ORIGS[IDX].load_fn() };
    let ret = orig(owner, b, c, d);
    // SAFETY: Reads owner -> active copy (+32) -> vertex buffer (+32).
    let (mem, len) = unsafe {
        let copy_ptr = TitleImage::read::<usize>(owner as usize + 32);
        let buf_ptr = if copy_ptr == 0 {
            0
        } else {
            TitleImage::read::<usize>(copy_ptr + 32)
        };
        if buf_ptr == 0 {
            (0usize, 0usize)
        } else {
            let desc = read_buffer_desc(buf_ptr as *const u8);
            (desc.address, desc.bytes)
        }
    };
    hle_streamed::filled(current_pager_windows(), mem, len);
    ret
}

extern "system" fn hook_vertex_fill_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    dispatch_vertex_copy_fill::<0>(owner, b, c, d)
}
extern "system" fn hook_vertex_fill_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    dispatch_vertex_copy_fill::<1>(owner, b, c, d)
}
extern "system" fn hook_vertex_fill_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    dispatch_vertex_copy_fill::<2>(owner, b, c, d)
}

/// Detours streamed chunk placement/release and vertex-copy fills so the GPU
/// layer knows when physical streamed memory becomes immutable.
pub fn streamed_final(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.streamed) else {
        tracing::warn!("title_hooks: no streamed-chunk table for this build");
        return;
    };
    PAGER_WINDOW_ADDRS[0].store(img.rva(cfg.window_a), Ordering::Relaxed);
    PAGER_WINDOW_ADDRS[1].store(img.rva(cfg.window_size), Ordering::Relaxed);
    PAGER_WINDOW_ADDRS[2].store(img.rva(cfg.window_b), Ordering::Relaxed);

    let fill_specs = [
        (
            "gbuf_vertex_copy_fill_q",
            hook_vertex_fill_0 as *const () as usize,
        ),
        (
            "gbuf_vertex_copy_fill_from_editor_q",
            hook_vertex_fill_1 as *const () as usize,
        ),
        (
            "gbuf_vertex_copy_fill_b_q",
            hook_vertex_fill_2 as *const () as usize,
        ),
    ];
    for (((label, hook_fn), func), slot) in fill_specs
        .into_iter()
        .zip(&cfg.vertex_copy_fills)
        .zip(&VERTEX_FILL_ORIGS)
    {
        // SAFETY: Verified build hash mapped in `img`; no title threads running.
        let res = unsafe { img.install_detour(func, hook_fn, slot) };
        match res {
            Ok(()) => tracing::debug!("title_hooks: detoured {label} at title+{:#x}", func.rva),
            Err(err) => tracing::warn!(
                "title_hooks: vertex-fill detour failed for {label} at title+{:#x}: {err}",
                func.rva
            ),
        }
    }

    let release_specs: [(&str, &TitleFn, usize, &TrampolineSlot); 2] = [
        (
            "xmem_stream_free_single_chunk_q",
            &cfg.release,
            hook_chunk_released as *const () as usize,
            &RELEASE_CHUNK_ORIG,
        ),
        (
            "xmem_resource_map_release_q",
            &cfg.release_map,
            hook_map_released as *const () as usize,
            &RELEASE_MAP_ORIG,
        ),
    ];
    for (label, func, hook_fn, slot) in release_specs {
        // SAFETY: Verified build hash; release detours must precede placement hook.
        let res = unsafe { img.install_detour(func, hook_fn, slot) };
        match res {
            Ok(()) => tracing::debug!("title_hooks: detoured {label} at title+{:#x}", func.rva),
            Err(err) => {
                tracing::warn!(
                    "title_hooks: release detour failed for {label} at title+{:#x}: {err}",
                    func.rva
                );
                return;
            }
        }
    }

    let place_fn = &cfg.place;
    // SAFETY: Replaces `xmem_pager_writeback_ranges_if_unaliased_q` whole.
    let place_res =
        unsafe { img.install_replace(place_fn, hook_chunks_placed as *const () as usize) };
    match place_res {
        Ok(()) => {
            tracing::debug!(
                "title_hooks: replaced xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x}",
                place_fn.rva
            );
        }
        Err(err) => tracing::warn!(
            "title_hooks: failed replacing chunk placement at title+{:#x}: {err}",
            place_fn.rva
        ),
    }
}

// === Streaming Pager Allocator & Readback Destination Replacement ===

struct PagerEnv {
    win_a: usize,
    win_size: usize,
    win_b: usize,
    pre_base_addr: usize,
    pre_size_addr: usize,
    readback_calls: ReadbackCalls,
    img: TitleImage,
}

static PAGER_ENV: OnceLock<PagerEnv> = OnceLock::new();

fn pager_env() -> &'static PagerEnv {
    PAGER_ENV
        .get()
        .expect("stream_pager must initialize PAGER_ENV before title startup")
}

extern "system" fn hook_pager_init(window_bytes: u64, _pool_bytes: u64) -> u64 {
    let env = pager_env();
    // SAFETY: Reads title pager window globals inside mapped image.
    let existing_a = unsafe { TitleImage::read_volatile::<u64>(env.win_a) };
    if existing_a != 0 {
        return 0;
    }
    let (pre_base, pre_len) = unsafe {
        (
            TitleImage::read_volatile::<u64>(env.pre_base_addr),
            TitleImage::read_volatile::<u64>(env.pre_size_addr),
        )
    };
    let span = if pre_base != 0 && pre_len != 0 {
        pre_len as usize
    } else {
        window_bytes as usize
    };

    const XMEM_RESERVE_FLAG: u32 = 0x2000;
    const XMEM_RW_PROTECT: u32 = 4;
    let mapped_arena = hle_xmem::XMemVirtualAlloc(
        std::ptr::null_mut(),
        span,
        XMEM_RESERVE_FLAG,
        0x21,
        XMEM_RW_PROTECT,
    );
    if mapped_arena.is_null() {
        hle_pager::not_reserved(span);
        return 0;
    }
    hle_pager::open(mapped_arena as usize, span);

    let pieces_range = hle_xmem::XMemVirtualAlloc(
        std::ptr::null_mut(),
        span,
        XMEM_RESERVE_FLAG,
        0x21,
        XMEM_RW_PROTECT,
    );
    if pieces_range.is_null() {
        hle_pieces::not_reserved(span);
    } else {
        hle_pieces::open(pieces_range as usize, span);
    }

    // SAFETY: Publishes shared arena base/size into title pager globals before return.
    unsafe {
        TitleImage::write_volatile::<u64>(env.win_size, span as u64);
        TitleImage::write_volatile::<u64>(env.win_b, mapped_arena as u64);
        TitleImage::write_volatile::<u64>(env.win_a, mapped_arena as u64);
    }
    1
}

extern "system" fn hook_pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: Live title resource map passed by caller.
    u64::from(unsafe { hle_pager::alloc_map(map) })
}

extern "system" fn hook_pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: Live title resource map passed by caller.
    unsafe { hle_pager::free_map(map) };
}

extern "system" fn hook_pager_span_encode(_addr: u64, _size: u64) -> u64 {
    0
}

#[inline]
fn is_block_compressed_format(fmt: u32) -> bool {
    (fmt.wrapping_sub(0x46) as u8) < 0x0F
        || (fmt.wrapping_sub(0x5E) as u8) < 6
        || (fmt.wrapping_sub(0x79) as u8) < 4
}

extern "system" fn hook_readback_alloc_dest(item_ptr: *mut u8) -> u64 {
    let env = pager_env();
    let calls = &env.readback_calls;
    let item = item_ptr as usize;

    // SAFETY: Verified title helper signatures and `rage_tex_readback_item` layout.
    unsafe {
        let substitute: extern "system" fn(u32) -> u32 = env.img.fn_at(calls.substitute);
        let blocks_fn: extern "system" fn(u32, u32, u32) -> u32 = env.img.fn_at(calls.blocks);
        let bits_fn: extern "system" fn(u32) -> u32 = env.img.fn_at(calls.bits);
        let make_getter: extern "system" fn(*mut u8) -> usize = env.img.fn_at(calls.getter);
        let assign_getter: extern "system" fn(*mut u8, usize) = env.img.fn_at(calls.set_getter);
        let wants_copy: extern "system" fn(usize, u8) -> u64 = env.img.fn_at(calls.copy_wanted);
        let alloc16: extern "system" fn(u64) -> u64 = env.img.fn_at(calls.new16);
        let calc_plain: extern "system" fn(*mut u8) -> u32 = env.img.fn_at(calls.plain_size);

        let mut fmt = u32::from(TitleImage::read::<u8>(item + 0x0F));
        if (fmt <= 0x37 && ((0x0080_0100_0010_0000u64 >> fmt) & 1) != 0) || fmt == 0x76 {
            fmt = substitute(fmt);
            TitleImage::write::<u8>(item + 0x0F, fmt as u8);
        }

        let tex = TitleImage::read::<usize>(item + 0x30);
        let bc_shift = u32::from(is_block_compressed_format(fmt)) * 2;
        let width_blks = blocks_fn(u32::from(TitleImage::read::<u16>(item + 0x08)), fmt, 0);
        let height_blks = blocks_fn(u32::from(TitleImage::read::<u16>(item + 0x0A)), fmt, 0);

        let raw_row = (bits_fn(fmt).wrapping_mul(width_blks) >> ((bc_shift ^ 3) & 31))
            .wrapping_add(0xFF)
            & 0xFFFF_FF00;
        let row_pitch = raw_row.max(0x100);
        TitleImage::write::<u32>(item + 0x58, row_pitch);

        let depth = if TitleImage::read::<u8>(item + 0x0E) == 3 {
            u32::from(TitleImage::read::<u16>(item + 0x0C))
        } else {
            1
        };
        let slice_bytes = depth
            .wrapping_mul(height_blks)
            .wrapping_mul(row_pitch >> bc_shift);
        TitleImage::write::<u32>(item + 0x24, slice_bytes);
        TitleImage::write::<u64>(item + 0x50, 0);

        let d3d_res = TitleImage::read::<usize>(tex + 0x20);
        if crate::tex_readback::is_gpu_written(d3d_res) {
            let mut desc_blk = AlignedBuf::<32>::zeroed();
            desc_blk.copy_from_title::<14>(0, item + 0x08);
            desc_blk.set_u8(0x08, 0);
            let cur_flags = desc_blk.bytes_mut()[0x0C];
            desc_blk.set_u8(0x0C, cur_flags & !0x10);
            desc_blk.set_u8(0x0E, TitleImage::read::<u8>(tex + 0x10) & 3);
            desc_blk.set_u32(0x18, u32::from(TitleImage::read::<u16>(tex + 0x0E)));
            desc_blk.set_u8(0x1C, TitleImage::read::<u8>(item + 0x48));
            let layout = make_getter(desc_blk.bytes_mut().as_mut_ptr());
            assign_getter(item_ptr, layout);
            return crate::tex_readback::allocate_item_block(item, d3d_res, layout);
        }

        let mut desc_blk = AlignedBuf::<32>::zeroed();
        desc_blk.set_u64(0x00, TitleImage::read::<u64>(tex + 0x38));
        desc_blk.set_u64(0x06, TitleImage::read::<u64>(tex + 0x3E));
        desc_blk.set_u8(0x0E, TitleImage::read::<u8>(tex + 0x10) & 3);
        desc_blk.set_u64(0x10, TitleImage::read::<u64>(item + 0x40));
        desc_blk.set_u32(0x18, u32::from(TitleImage::read::<u16>(tex + 0x0E)));
        desc_blk.set_u8(0x1C, TitleImage::read::<u8>(item + 0x48));
        let layout = make_getter(desc_blk.bytes_mut().as_mut_ptr());
        assign_getter(item_ptr, layout);

        let mut mem_addr = TitleImage::read::<u64>(tex + 0x18);
        if mem_addr == 0 {
            type GpuAddrFn = extern "system" fn(usize) -> u64;
            let query_gpu_addr: GpuAddrFn = TitleImage::vtable_fn(d3d_res, 88);
            mem_addr = query_gpu_addr(d3d_res);
        }

        let total_bytes = u32::from(TitleImage::read::<u16>(tex + 0x0C) & 0x0FFF)
            .wrapping_mul(TitleImage::read::<u32>(tex + 0x08));
        if wants_copy(
            TitleImage::read::<usize>(tex + 0x30),
            TitleImage::read::<u8>(tex + 0x44),
        ) != 0
        {
            mem_addr = alloc16(u64::from(total_bytes));
            TitleImage::write::<u64>(item + 0x50, mem_addr);
        }
        TitleImage::write::<u64>(item + 0x18, mem_addr);

        let final_bytes = if total_bytes != 0 {
            total_bytes
        } else {
            calc_plain(item_ptr.add(0x08))
        };
        TitleImage::write::<u32>(item + 0x24, final_bytes);
        u64::from(final_bytes)
    }
}

/// Replaces all five streaming-pager entry points transactionally before title startup.
pub fn stream_pager(build_hash: &str, img: TitleImage, budget: Option<u64>) -> Result<(), String> {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.stream_pager) else {
        return Err("stream_pager hook table unavailable for this build".to_owned());
    };
    let hook_table: [(&str, &TitleFn, usize); 5] = [
        (
            "xmem_pager_init",
            &cfg.init,
            hook_pager_init as *const () as usize,
        ),
        (
            "xmem_pager_alloc_resource_map",
            &cfg.alloc_map,
            hook_pager_alloc_map as *const () as usize,
        ),
        (
            "xmem_pager_free_resource_map",
            &cfg.free_map,
            hook_pager_free_map as *const () as usize,
        ),
        (
            "xmem_pager_span_encode",
            &cfg.span_encode,
            hook_pager_span_encode as *const () as usize,
        ),
        (
            "xmem_readback_item_alloc_dest_q",
            &cfg.readback_dest,
            hook_readback_alloc_dest as *const () as usize,
        ),
    ];

    // SAFETY: Image mapped and idle prior to title startup.
    if let Err((label, rva)) = unsafe { verify_function_prologues(img, &hook_table) } {
        return Err(format!(
            "stream_pager prologue mismatch for {label} at title+{rva:#x}"
        ));
    }

    let _ = PAGER_ENV.set(PagerEnv {
        win_a: img.rva(cfg.window_a),
        win_size: img.rva(cfg.window_size),
        win_b: img.rva(cfg.window_b),
        pre_base_addr: img.rva(cfg.prereserved),
        pre_size_addr: img.rva(cfg.prereserved_size),
        readback_calls: cfg.readback_calls,
        img,
    });

    let pager_title = hle_pager::Title {
        lock_global: img.rva(cfg.lock),
        lock_call: img.rva(cfg.lock_fn),
        unlock_call: img.rva(cfg.unlock_fn),
        bytes_used: img.rva(cfg.used),
        byte_budget: img.rva(cfg.budget),
        starved_count: img.rva(cfg.starved),
        peak_bytes: img.rva(cfg.peak),
        category_table: img.rva(cfg.categories),
    };
    hle_pager::install(pager_title, hle_dstorage::destination_in_flight, budget);

    for (label, func, target_fn) in hook_table {
        // SAFETY: Prologues verified above; no title code running yet.
        if let Err(err) = unsafe { img.install_replace(func, target_fn) } {
            let msg = format!(
                "stream_pager replace failed after verification for {label} at title+{:#x}: {err}",
                func.rva
            );
            panic!("{msg}");
        }
        tracing::debug!("title_hooks: replaced {label} at title+{:#x}", func.rva);
    }

    Ok(())
}

// === Write-Combined Heap Lifecycle & Ring Hooks ===

#[cfg(feature = "diagnostics")]
static RING_LOCK_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TEX_UNLOCK_ORIG: TrampolineSlot = TrampolineSlot::empty();
static RELEASE_PARTS_ORIG: TrampolineSlot = TrampolineSlot::empty();
static RING_FILL_ORIG: TrampolineSlot = TrampolineSlot::empty();
static BUFFER_RELEASE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TAKEN_RING_ORIGS: [TrampolineSlot; 4] = [const { TrampolineSlot::empty() }; 4];
static OBJECT_RING_ORIGS: [TrampolineSlot; 1] = [const { TrampolineSlot::empty() }; 1];
#[cfg(feature = "diagnostics")]
static WATCHED_RING_SLOTS: [(AtomicUsize, AtomicUsize); 2] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 2];

/// Reads buffer header metadata (`memory_flags`, `bind_flags`, `address`, `bytes`) from a live
/// `rage_gpu_resource` object.
///
/// # Safety
/// `res_ptr` must point to a live RAGE resource header of at least `0x20` bytes.
pub(crate) unsafe fn read_buffer_desc(res_ptr: *const u8) -> hle_wcheap::TitleResource {
    let base = res_ptr as usize;
    // SAFETY: Caller guarantees valid RAGE resource header.
    unsafe {
        let count = TitleImage::read::<u32>(base + 0x08) as usize;
        let stride = usize::from(TitleImage::read::<u16>(base + 0x0C) & 0x0FFF);
        hle_wcheap::TitleResource {
            memory_flags: TitleImage::read::<u16>(base + 0x10),
            bind_flags: TitleImage::read::<u16>(base + 0x0E),
            address: TitleImage::read::<u64>(base + 0x18) as usize,
            bytes: count.wrapping_mul(stride),
        }
    }
}

/// Reads lock metadata from a live `rage_tex_lock` structure.
///
/// # Safety
/// `lock_ptr` must point to a live 64-byte `rage_tex_lock` whose optional resource pointer is valid.
pub(crate) unsafe fn read_lock_desc(lock_ptr: *const u8) -> hle_wcheap::TitleLock {
    let base = lock_ptr as usize;
    // SAFETY: Caller guarantees live lock structure.
    unsafe {
        let res_addr = TitleImage::read::<u64>(base + 0x30) as *const u8;
        hle_wcheap::TitleLock {
            address: TitleImage::read::<u64>(base) as usize,
            bytes: TitleImage::read::<u32>(base + 0x18) as usize,
            mode: TitleImage::read::<u8>(base + 0x3C),
            locked_resource: (!res_addr.is_null()).then(|| read_buffer_desc(res_addr)),
        }
    }
}

#[cfg(feature = "diagnostics")]
extern "system" fn hook_ring_lock_write(ring_ptr: usize, lock: *mut u8) -> u64 {
    // SAFETY: Matches 2-arg `gbuf_ring_lock_write`.
    let orig: extern "system" fn(usize, *mut u8) -> u64 = unsafe { RING_LOCK_ORIG.load_fn() };
    let ret = orig(ring_ptr, lock);
    if (ret & 0xFF) != 0 {
        for (global_slot, rva_slot) in &WATCHED_RING_SLOTS {
            let global_addr = global_slot.load(Ordering::Relaxed);
            // SAFETY: Global pointer inside mapped title image.
            if global_addr == 0
                || unsafe { TitleImage::read_volatile::<usize>(global_addr) } != ring_ptr
            {
                continue;
            }
            // SAFETY: `ring_ptr` and `lock` are live during the ring-lock call.
            unsafe {
                let ring_flags = TitleImage::read::<u32>(ring_ptr + 0x18);
                let count: u8 = if (ring_flags & 2) != 0 { 3 } else { 2 };
                let locked_res = TitleImage::read::<usize>(lock as usize + 0x30);
                let mut ring_members = [0usize; 3];
                let mut locked_idx = None;
                for i in 0..(count as usize) {
                    let buf = TitleImage::read::<usize>(ring_ptr + 8 * i);
                    if buf != 0 {
                        ring_members[i] = TitleImage::read::<usize>(buf + 0x18);
                    }
                    if buf == locked_res {
                        locked_idx = Some(i as u8);
                    }
                }
                let counter = TitleImage::read::<u64>(ring_ptr + 0x20);
                hle_wcheap::watched_ring_locked(
                    rva_slot.load(Ordering::Relaxed),
                    ring_ptr,
                    locked_idx,
                    ring_members,
                    count,
                    counter,
                );
            }
            break;
        }
    }
    ret
}

extern "system" fn hook_tex_unlock(lock: *mut u8) -> u64 {
    // SAFETY: Matches 1-arg `tex_unlock`.
    let orig: extern "system" fn(*mut u8) -> u64 = unsafe { TEX_UNLOCK_ORIG.load_fn() };
    // SAFETY: `lock` is live for the unlock call.
    let info = unsafe { read_lock_desc(lock) };
    hle_wcheap::unlocking(info);
    hle_texevents::unlocking(Some(info.mode));
    let ret = orig(lock);
    hle_texevents::unlocking(None);
    ret
}

extern "system" fn hook_buffer_release(buffer: *const u8) -> u64 {
    // SAFETY: Matches 1-arg `gbuf_release`.
    let orig: extern "system" fn(*const u8) -> u64 = unsafe { BUFFER_RELEASE_ORIG.load_fn() };
    // SAFETY: `buffer` is live prior to release.
    let desc = unsafe { read_buffer_desc(buffer) };
    hle_pieces::ended(buffer as usize, desc.address);
    hle_wcheap::buffer_releasing(desc);
    orig(buffer)
}

extern "system" fn hook_ring_fill(ring: *mut u8, flags: u32, factory: *const u8) -> u64 {
    // SAFETY: Matches 3-arg `gbuf_ring_fill`.
    let orig: extern "system" fn(*mut u8, u32, *const u8) -> u64 =
        unsafe { RING_FILL_ORIG.load_fn() };
    hle_wcheap::ring_filling(true);
    let ret = orig(ring, flags, factory);
    hle_wcheap::ring_filling(false);
    ret
}

extern "system" fn hook_taken_ring_ctor<const IDX: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: Matches original ring constructor.
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { TAKEN_RING_ORIGS[IDX].load_fn() };
    hle_wcheap::taken_rings_making(true);
    let ret = orig(a, b, c, d);
    hle_wcheap::taken_rings_making(false);
    ret
}

extern "system" fn hook_object_ring_ctor<const IDX: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: Matches original object-ring constructor.
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { OBJECT_RING_ORIGS[IDX].load_fn() };
    hle_wcheap::object_rings_making(true);
    let ret = orig(a, b, c, d);
    hle_wcheap::object_rings_making(false);
    ret
}

extern "system" fn hook_release_parts(parts: *const u8) -> u64 {
    // SAFETY: Matches 1-arg `gbuf_release_parts`.
    let orig: extern "system" fn(*const u8) -> u64 = unsafe { RELEASE_PARTS_ORIG.load_fn() };
    // SAFETY: `parts` holds backing memory at `+0x18` and CPU kind at `+0x10`.
    let (mem_addr, cpu_kind) = unsafe {
        (
            TitleImage::read::<u64>(parts as usize + 0x18) as usize,
            TitleImage::read::<u8>(parts as usize + 0x10),
        )
    };
    crate::title_hooks::native_seams::on_buffer_released(mem_addr as u64);
    hle_wcheap::released(mem_addr, cpu_kind);
    orig(parts)
}

/// Detours write-combined heap lifecycle functions and arms lock/create callbacks
/// inside [`crate::stream_buffers`].
pub fn wcheap_final(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.wcheap) else {
        tracing::warn!("title_hooks: no write-combined heap table for this build");
        return;
    };
    let core_detours: [(&str, &TitleFn, usize, &TrampolineSlot); 3] = [
        (
            "gbuf_release_parts",
            &cfg.release,
            hook_release_parts as *const () as usize,
            &RELEASE_PARTS_ORIG,
        ),
        (
            "tex_unlock",
            &cfg.unlock,
            hook_tex_unlock as *const () as usize,
            &TEX_UNLOCK_ORIG,
        ),
        (
            "gbuf_ring_fill",
            &cfg.ring_fill,
            hook_ring_fill as *const () as usize,
            &RING_FILL_ORIG,
        ),
    ];

    for (idx, (label, func, hook_fn, slot)) in core_detours.into_iter().enumerate() {
        // SAFETY: Verified build hash mapped in `img`; no title threads running.
        let res = unsafe { img.install_detour(func, hook_fn, slot) };
        match res {
            Ok(()) => tracing::debug!("title_hooks: detoured {label} at title+{:#x}", func.rva),
            Err(err) => {
                tracing::warn!(
                    "title_hooks: WC heap detour failed for {label} at title+{:#x}: {err}",
                    func.rva
                );
                if idx == 2 {
                    crate::stream_buffers::notify_wcheap_hooks_active(false);
                }
                return;
            }
        }
    }
    crate::stream_buffers::notify_wcheap_hooks_active(true);

    let taken_fns = [
        hook_taken_ring_ctor::<0> as *const () as usize,
        hook_taken_ring_ctor::<1> as *const () as usize,
        hook_taken_ring_ctor::<2> as *const () as usize,
        hook_taken_ring_ctor::<3> as *const () as usize,
    ];
    for ((func, hook_fn), slot) in cfg.taken_rings.iter().zip(taken_fns).zip(&TAKEN_RING_ORIGS) {
        // SAFETY: Verified build hash prior to title startup.
        if let Err(err) = unsafe { img.install_detour(func, hook_fn, slot) } {
            tracing::warn!(
                "title_hooks: taken-ring detour failed at title+{:#x}: {err}",
                func.rva
            );
        }
    }

    let obj_fns = [hook_object_ring_ctor::<0> as *const () as usize];
    for ((func, hook_fn), slot) in cfg.object_rings.iter().zip(obj_fns).zip(&OBJECT_RING_ORIGS) {
        // SAFETY: Verified build hash prior to title startup.
        if let Err(err) = unsafe { img.install_detour(func, hook_fn, slot) } {
            tracing::warn!(
                "title_hooks: object-ring detour failed at title+{:#x}: {err}",
                func.rva
            );
        }
    }

    #[cfg(feature = "diagnostics")]
    {
        let watched = &cfg.watched_rings;
        for ((global_slot, rva_slot), &rva) in WATCHED_RING_SLOTS.iter().zip(watched.rings) {
            global_slot.store(img.rva(rva), Ordering::Relaxed);
            rva_slot.store(rva, Ordering::Relaxed);
        }
        let tls_index = pegasus_loader::title_tls_index();
        let (flags_at, flags_mask) = (watched.thread_flags, watched.thread_mask);
        let ring_watch = hle_wcheap::RingInputs {
            tls_slot: tls_index,
            flags_offset: flags_at,
            flags_bits: flags_mask,
            live_tick_at: img.rva(watched.live_counter),
            snapshot_tick_at: img.rva(watched.snapshot_counter),
        };
        hle_wcheap::watch_rings(ring_watch);
        let rf = &cfg.ring_lock;
        // SAFETY: Diagnostics detour on `gbuf_ring_lock_write`.
        if let Err(err) = unsafe {
            img.install_detour(
                rf,
                hook_ring_lock_write as *const () as usize,
                &RING_LOCK_ORIG,
            )
        } {
            tracing::debug!(
                "title_hooks diag: skipped gbuf_ring_lock_write at title+{:#x}: {err}",
                rf.rva
            );
        }
    }

    let rel_fn = &cfg.buffer_release;
    // SAFETY: Detours `gbuf_release` to notify borrowed releases and piece retirement.
    let rel_res = unsafe {
        img.install_detour(
            rel_fn,
            hook_buffer_release as *const () as usize,
            &BUFFER_RELEASE_ORIG,
        )
    };
    match rel_res {
        Ok(()) => {
            hle_wcheap::release_hook_installed();
            tracing::debug!(
                "title_hooks: detoured gbuf_release at title+{:#x}",
                rel_fn.rva
            );
        }
        Err(err) => {
            tracing::warn!(
                "title_hooks: gbuf_release detour failed at title+{:#x}: {err}",
                rel_fn.rva
            );
        }
    }
}

// === Ray-Tracing BVH Structure Memory Hooks ===

static BVH_ALLOC_ORIG: TrampolineSlot = TrampolineSlot::empty();
static BVH_FREE_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_bvh_alloc(size: u64) -> u64 {
    hle_bvh::structure_block(size, |req| {
        // SAFETY: Matches 1-arg `xmem_alloc_wc_256_or_break`.
        let orig: extern "system" fn(u64) -> u64 = unsafe { BVH_ALLOC_ORIG.load_fn() };
        orig(req)
    })
}

extern "system" fn hook_bvh_free(addr: u64) -> u64 {
    if !hle_bvh::structure_freed(addr) {
        return 0;
    }
    // SAFETY: Matches 1-arg `xmem_free_bvh`.
    let orig: extern "system" fn(u64) -> u64 = unsafe { BVH_FREE_ORIG.load_fn() };
    orig(addr)
}

/// Detours `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` so acceleration
/// structure allocations back onto host D3D12 buffers.
pub fn bvh_memory(build_hash: &str, img: TitleImage) -> bool {
    let build_hooks = pegasus_game::hooks::hooks(build_hash);
    let (Some(alloc_fn), Some(free_fn), Some(arena_rva)) = (
        build_hooks.and_then(|h| h.bvh_alloc),
        build_hooks.and_then(|h| h.bvh_free),
        build_hooks.and_then(|h| h.bvh_arena),
    ) else {
        tracing::warn!("title_hooks: BVH memory table unavailable for this build");
        return false;
    };
    let check_list: [(&str, &TitleFn, usize); 2] = [
        (
            "xmem_alloc_wc_256_or_break",
            &alloc_fn,
            hook_bvh_alloc as *const () as usize,
        ),
        (
            "xmem_free_bvh",
            &free_fn,
            hook_bvh_free as *const () as usize,
        ),
    ];
    // SAFETY: Image mapped and idle prior to startup.
    if let Err((label, rva)) = unsafe { verify_function_prologues(img, &check_list) } {
        tracing::warn!("title_hooks: BVH prologue mismatch for {label} at title+{rva:#x}");
        return false;
    }

    hle_bvh::arena_at(
        img.rva(arena_rva),
        build_hooks
            .and_then(|h| h.bvh_alloc_fail)
            .map(|rva| img.rva(rva)),
    );

    let pairs = [
        (
            "xmem_alloc_wc_256_or_break",
            alloc_fn,
            hook_bvh_alloc as *const () as usize,
            &BVH_ALLOC_ORIG,
        ),
        (
            "xmem_free_bvh",
            free_fn,
            hook_bvh_free as *const () as usize,
            &BVH_FREE_ORIG,
        ),
    ];
    for (label, func, hook_fn, slot) in pairs {
        // SAFETY: Prologues verified above prior to startup.
        let res = unsafe { img.install_detour(&func, hook_fn, slot) };
        match res {
            Ok(()) => tracing::debug!("title_hooks: detoured {label} at title+{:#x}", func.rva),
            Err(err) => {
                tracing::warn!(
                    "title_hooks: BVH detour failed for {label} at title+{:#x}: {err}",
                    func.rva
                );
                return false;
            }
        }
    }
    true
}

// === Descriptor View-Pool Deferred Slot Reclamation ===

static VIEW_POOL_FREE_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_view_pool_free(slot_id: u64) -> u64 {
    pegasus_hle::view_slot_freeing(slot_id);
    hle_slotfree::defer(slot_id);
    pegasus_hle::view_slot_freed(slot_id);
    0
}

/// Detours `desc_view_pool_free` so freed view slots stay quarantined until all
/// in-flight command lists referencing them complete on the GPU.
pub fn view_pool_free(build_hash: &str, img: TitleImage) {
    let Some(func) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.view_pool_free) else {
        tracing::warn!("title_hooks: desc_view_pool_free unavailable for this build");
        return;
    };
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    let hook_res = unsafe {
        img.install_detour(
            &func,
            hook_view_pool_free as *const () as usize,
            &VIEW_POOL_FREE_ORIG,
        )
    };
    match hook_res {
        Ok(()) => {
            hle_slotfree::placed(VIEW_POOL_FREE_ORIG.raw());
            tracing::debug!(
                "title_hooks: detoured desc_view_pool_free at title+{:#x}",
                func.rva
            );
        }
        Err(err) => tracing::warn!(
            "title_hooks: desc_view_pool_free detour failed at title+{:#x}: {err}",
            func.rva
        ),
    }
}

// === Operation RAGE 9 Upgrade B: TTDB Per-Frame Streaming Budget Uncap ===

const TTDB_STOCK_GAMEPLAY: [u32; 3] = [128, 512, 1024];
const TTDB_MID_VRAM_GAMEPLAY: [u32; 3] = [256, 768, 1536];
const TTDB_HIGH_VRAM_GAMEPLAY: [u32; 3] = [512, 1536, 2048];
const TTDB_GIB: u64 = 1 << 30;
const TTDB_MODE_UNSET: u32 = u32::MAX;

static TTDB_SET_MODE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TTDB_LIMITS_ADDR: AtomicUsize = AtomicUsize::new(0);
static TTDB_MODE: AtomicU32 = AtomicU32::new(TTDB_MODE_UNSET);
static TTDB_APPLIED_FIRST: AtomicU32 = AtomicU32::new(0);

fn parse_ttdb_budget_env(raw: Option<&str>) -> bool {
    let Some(word) = raw.map(str::trim) else {
        return true;
    };
    !(word == "0"
        || word.eq_ignore_ascii_case("off")
        || word.eq_ignore_ascii_case("false")
        || word.eq_ignore_ascii_case("no"))
}

fn ttdb_budget_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_OPT_TTDB_BUDGET").ok();
        let on = parse_ttdb_budget_env(raw.as_deref());
        tracing::info!(
            flag = "PEGASUS_OPT_TTDB_BUDGET",
            enabled = on,
            "title_hooks: TTDB per-frame streaming budget uncap toggle"
        );
        on
    })
}

/// Computes the VRAM- and local-VRAM-pressure-tiered TTDB per-frame streaming budgets
/// (`[high, mid, low]`):
/// - `<= 10 GiB` or `PriorityDowngrade`/`EmergencyEvict` local VRAM pressure:
///   stock `[128, 512, 1024]` (`1x`)
/// - `12–16 GiB` (`Normal`) or `>= 20 GiB`/Resident (`SoftCapped`):
///   `[256, 768, 1536]` (`2x` high, `1.5x` mid/low)
/// - `>= 20 GiB` or High-VRAM Resident Mode active (`Normal`):
///   `[512, 1536, 2048]` (`4x` high, `3x` mid, `2x` low — keeps high-priority textures fast
///   without letting 8,192 low-priority texture reads flood `dstorage` and starve bridge LODs)
const fn ttdb_gameplay_tier(
    effective_vram_bytes: u64,
    resident_active: bool,
    vram_pressure: pegasus_hle::resident::Pressure,
) -> [u32; 3] {
    use pegasus_hle::resident::Pressure;
    match vram_pressure {
        Pressure::PriorityDowngrade | Pressure::EmergencyEvict => TTDB_STOCK_GAMEPLAY,
        Pressure::SoftCapped => {
            if resident_active || effective_vram_bytes >= 20 * TTDB_GIB {
                TTDB_MID_VRAM_GAMEPLAY
            } else {
                TTDB_STOCK_GAMEPLAY
            }
        }
        Pressure::Normal => {
            if resident_active || effective_vram_bytes >= 20 * TTDB_GIB {
                TTDB_HIGH_VRAM_GAMEPLAY
            } else if effective_vram_bytes > 10 * TTDB_GIB {
                TTDB_MID_VRAM_GAMEPLAY
            } else {
                TTDB_STOCK_GAMEPLAY
            }
        }
    }
}

fn apply_ttdb_gameplay_tier(force_write: bool) {
    let base = TTDB_LIMITS_ADDR.load(Ordering::Acquire);
    if base == 0 || !ttdb_budget_enabled() {
        return;
    }
    let vram_bytes = pegasus_hle::cardmem::effective_vram_bytes();
    let resident_active = pegasus_hle::resident::is_active();
    let vram_pressure = pegasus_hle::resident::vram_pressure();
    let host_pressure = pegasus_hle::resident::host_memory_pressure();
    let tier = ttdb_gameplay_tier(vram_bytes, resident_active, vram_pressure);
    let prev = TTDB_APPLIED_FIRST.load(Ordering::Relaxed);
    if !force_write && prev == tier[0] {
        return;
    }
    // SAFETY: Verified contiguous 3x `u32` globals inside mapped `.data` (`0x149C3E1C0/C4/C8`).
    unsafe {
        TitleImage::write_volatile::<u32>(base, tier[0]);
        TitleImage::write_volatile::<u32>(base + 4, tier[1]);
        TitleImage::write_volatile::<u32>(base + 8, tier[2]);
    }
    if prev != tier[0] {
        TTDB_APPLIED_FIRST.store(tier[0], Ordering::Relaxed);
        tracing::info!(
            vram_mb = vram_bytes >> 20,
            resident = resident_active,
            vram_pressure = vram_pressure.label(),
            host_pressure = host_pressure.label(),
            high = tier[0],
            mid = tier[1],
            low = tier[2],
            "title_hooks: TTDB per-frame streaming budgets applied"
        );
    }
}

extern "system" fn hook_ttdb_set_mode(mode: u32) {
    // SAFETY: Matches 1-arg `void ttdb_set_streaming_budget_mode(uint32_t load_mode)` at `0x143BDD9B0`.
    let orig: extern "system" fn(u32) = unsafe { TTDB_SET_MODE_ORIG.load_fn() };
    orig(mode);
    TTDB_MODE.store(mode, Ordering::Release);
    if mode == 0 {
        apply_ttdb_gameplay_tier(true);
    }
}

/// Returns a non-destructive snapshot of TTDB streaming budget status for `F10` diagnostics:
/// `(enabled, active_mode, active_budgets)`.
pub fn ttdb_snapshot() -> (bool, Option<u32>, Option<[u32; 3]>) {
    let enabled = ttdb_budget_enabled();
    let raw_mode = TTDB_MODE.load(Ordering::Acquire);
    let mode = (raw_mode != TTDB_MODE_UNSET).then_some(raw_mode);
    let base = TTDB_LIMITS_ADDR.load(Ordering::Acquire);
    let budgets = if base != 0 && TTDB_APPLIED_FIRST.load(Ordering::Relaxed) != 0 {
        // SAFETY: `base` was verified mapped `.data` (`3 x u32`) when `ttdb_budget` installed.
        let (h, m, l) = unsafe {
            (
                std::ptr::read_volatile(base as *const u32),
                std::ptr::read_volatile((base + 4) as *const u32),
                std::ptr::read_volatile((base + 8) as *const u32),
            )
        };
        Some([h, m, l])
    } else {
        None
    };
    (enabled, mode, budgets)
}

/// Re-evaluates the TTDB gameplay budget tier on render frames once the host D3D12
/// adapter's VRAM size or High-VRAM Resident Mode state becomes known (no-op during loads).
pub(super) fn refresh_ttdb_budget_on_frame() {
    if TTDB_LIMITS_ADDR.load(Ordering::Relaxed) == 0 {
        return;
    }
    if TTDB_MODE.load(Ordering::Acquire) == 0 {
        apply_ttdb_gameplay_tier(false);
    }
}

/// Detours `0x143BDD9B0` to scale gameplay per-frame TTDB texture streaming budgets
/// by adapter VRAM tier while preserving load-screen `1,048,576` bursts untouched.
pub fn ttdb_budget(build_hash: &str, img: TitleImage) {
    if !ttdb_budget_enabled() {
        return;
    }
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.ttdb_budget) else {
        tracing::warn!("title_hooks: no ttdb_budget entry for this build");
        return;
    };
    let limits_addr = img.rva(cfg.limits);
    TTDB_LIMITS_ADDR.store(limits_addr, Ordering::Release);
    // SAFETY: Exact 14-byte prologue verified at `0x03BD_D9B0`; gracefully skipped on mismatch.
    let hook_res = unsafe {
        img.install_detour(
            &cfg.set_mode,
            hook_ttdb_set_mode as *const () as usize,
            &TTDB_SET_MODE_ORIG,
        )
    };
    match hook_res {
        Ok(()) => tracing::info!(
            rva = format_args!("{:#x}", cfg.set_mode.rva),
            limits = format_args!("{:#x}", cfg.limits),
            "title_hooks: detoured TTDB streaming budget controller (VRAM-tiered uplift armed)"
        ),
        Err(err) => {
            TTDB_LIMITS_ADDR.store(0, Ordering::Release);
            tracing::warn!(
                "title_hooks: ttdb_budget detour skipped due to byte mismatch at title+{:#x}: {err}",
                cfg.set_mode.rva
            );
        }
    }
}

// === Transient Draw/Constant/Descriptor Chunk Pool Scaling ===

const TRANSIENT_KIB: u32 = 1024;
const TRANSIENT_MIB: u32 = 1024 * 1024;
const TRANSIENT_GIB: u64 = 1u64 << 30;
const TRANSIENT_ALIGN_BYTES: u32 = 64 * TRANSIENT_KIB;

/// Hard lower/upper bounds keeping `slot->budget_word` `u8` fields (`[7:0]` budget,
/// `[15:8]` used, `[23:16]` borrowed) strictly `< 255` and `[0x1475DF1D0]` `u32` total
/// pool byte count `<= 128 MiB`.
const TRANSIENT_MIN_CHUNKS: u32 = 32;
const TRANSIENT_MAX_CHUNKS: u32 = 240;
const TRANSIENT_MIN_CHUNK_SIZE: u32 = 256 * TRANSIENT_KIB;
const TRANSIENT_MAX_CHUNK_SIZE: u32 = 1024 * TRANSIENT_KIB;
const TRANSIENT_MAX_TOTAL_BYTES: u32 = 128 * TRANSIENT_MIB;

const _: () = assert!(
    TRANSIENT_MIN_CHUNK_SIZE.is_multiple_of(TRANSIENT_ALIGN_BYTES)
        && TRANSIENT_MAX_CHUNK_SIZE.is_multiple_of(TRANSIENT_ALIGN_BYTES)
        && TRANSIENT_MAX_CHUNKS < 255
);

/// Verified retail `game_scarlett_master.exe` (v1.0.2.1) `grcDevice::InitTransientPool`
/// (`0x145C5FF00`) 17-byte RIP-free prologue:
/// `push r15; push r14; push rsi; push rdi; push rbx; sub rsp, 0x40; vmovaps [rsp+0x30], xmm6`.
const RETAIL_INIT_TRANSIENT_POOL: TitleFn = TitleFn {
    rva: 0x05C5_FF00,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0xC5, 0xF8, 0x29, 0x74,
        0x24, 0x30,
    ],
    rip_fixups: &[],
};
/// `grcDevice::sm_InitParams + 0x158` (`chunk_size`; retail `0x1443A485E` sets `128 KiB`).
const RETAIL_TRANSIENT_CHUNK_SIZE_RVA: usize = 0x0A94_3910;
/// `grcDevice::sm_InitParams + 0x15C` (`chunk_count`; retail `0x1443A485E` sets `216`).
const RETAIL_TRANSIENT_CHUNK_COUNT_RVA: usize = 0x0A94_3914;
/// Cached `chunk_size` copied at `grcDevice::Init` entry (`0x14247846A`) for dynamic batch clamps.
const RETAIL_TRANSIENT_BATCH_SIZE_RVA: usize = 0x0A94_39A0;

/// Validated transient chunk pool parameters (`chunk_count` x `chunk_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransientPoolConfig {
    pub chunk_count: u32,
    pub chunk_size: u32,
}

impl TransientPoolConfig {
    /// Total transient pool size in bytes (guaranteed `<= 128 MiB`, `u32` safe).
    #[must_use]
    pub const fn total_bytes(self) -> u32 {
        self.chunk_count * self.chunk_size
    }

    /// Per-chunk size in KiB (`256`, `512`, or `1024`).
    #[must_use]
    pub const fn chunk_size_kib(self) -> u32 {
        self.chunk_size >> 10
    }

    /// Total transient pool size in MiB.
    #[must_use]
    pub const fn total_mib(self) -> u32 {
        self.total_bytes() >> 20
    }

    /// Estimated base borrow-pool chunk count computed by `0x1407D1550(total_chunks - 4, workers)`:
    /// `floor((chunk_count - 4) * 0.2)` (before small per-worker rounding remainder).
    #[must_use]
    pub fn est_borrow_pool(self) -> u32 {
        let usable = self.chunk_count.saturating_sub(4);
        ((f64::from(usable) * 0.2).floor() as u32).min(usable)
    }
}

/// Snaps `raw_bytes` to a 64 KiB-aligned power-of-two chunk size within `256 KiB..=1024 KiB`.
const fn normalize_chunk_size(raw_bytes: u32) -> u32 {
    if raw_bytes <= TRANSIENT_MIN_CHUNK_SIZE {
        return TRANSIENT_MIN_CHUNK_SIZE;
    }
    if raw_bytes >= TRANSIENT_MAX_CHUNK_SIZE {
        return TRANSIENT_MAX_CHUNK_SIZE;
    }
    let pow2 = raw_bytes.next_power_of_two();
    if pow2 > TRANSIENT_MAX_CHUNK_SIZE {
        TRANSIENT_MAX_CHUNK_SIZE
    } else if pow2 < TRANSIENT_MIN_CHUNK_SIZE {
        TRANSIENT_MIN_CHUNK_SIZE
    } else {
        pow2
    }
}

/// Clamps `(chunk_count, chunk_size)` to every verified ABI invariant:
/// - `chunk_size` power-of-two, `64 KiB`-aligned, in `256 KiB..=1024 KiB`
/// - `chunk_count` in `32..=240` (`< 255` for `u8` `slot->budget_word` fields)
/// - `chunk_count * chunk_size <= 128 MiB` (`u32` safe for `[0x1475DF1D0]`)
const fn clamp_transient_pool(chunk_count: u32, chunk_size: u32) -> TransientPoolConfig {
    let size = normalize_chunk_size(chunk_size);
    let max_by_bytes = TRANSIENT_MAX_TOTAL_BYTES / size;
    let upper = if max_by_bytes < TRANSIENT_MAX_CHUNKS {
        max_by_bytes
    } else {
        TRANSIENT_MAX_CHUNKS
    };
    let count = if chunk_count < TRANSIENT_MIN_CHUNKS {
        TRANSIENT_MIN_CHUNKS
    } else if chunk_count > upper {
        upper
    } else {
        chunk_count
    };
    TransientPoolConfig {
        chunk_count: count,
        chunk_size: size,
    }
}

/// Default portable RAM-tiered expansion over retail's `216 x 128 KiB = 27 MiB` stock pool.
/// Every tier preserves at least retail's `216` chunk slots (required for ~80 slots/frame
/// across 2-3 frames in flight) while expanding per-chunk capacity to `256 KiB` or `512 KiB`:
/// - `>= 24 GiB` RAM: `240 x 512 KiB = 120 MiB` (`est_borrow_pool = 47+`, `4.44x` total bytes)
/// - `16..24 GiB` RAM: `240 x 256 KiB = 60 MiB` (`est_borrow_pool = 47+`, `2.22x` total bytes)
/// - `< 16 GiB` RAM: `216 x 256 KiB = 54 MiB` (`est_borrow_pool = 42+`, `2.00x` total bytes)
const fn auto_transient_pool_tier(total_ram_bytes: u64) -> TransientPoolConfig {
    if total_ram_bytes >= 24 * TRANSIENT_GIB {
        clamp_transient_pool(240, 512 * TRANSIENT_KIB)
    } else if total_ram_bytes >= 16 * TRANSIENT_GIB {
        clamp_transient_pool(240, 256 * TRANSIENT_KIB)
    } else {
        clamp_transient_pool(216, 256 * TRANSIENT_KIB)
    }
}

fn parse_chunk_size_kib(token: &str) -> Option<u32> {
    let trimmed = token.trim();
    let numeric = trimmed
        .strip_suffix("KiB")
        .or_else(|| trimmed.strip_suffix("kib"))
        .or_else(|| trimmed.strip_suffix("KB"))
        .or_else(|| trimmed.strip_suffix("kb"))
        .or_else(|| trimmed.strip_suffix('K'))
        .or_else(|| trimmed.strip_suffix('k'))
        .unwrap_or(trimmed);
    let kib: u32 = numeric.trim().parse().ok()?;
    if kib == 0 {
        return None;
    }
    Some(kib.saturating_mul(TRANSIENT_KIB))
}

/// Pure portable selector for `PEGASUS_TRANSIENT_CHUNKS`:
/// - `0` / `off` / `stock` / `false` / `no` -> `None` (keeps retail `216 x 128 KiB = 27 MiB`)
/// - `None` / `""` / `auto` / `1` / `on` / `true` -> RAM-tiered default expansion
/// - `<count>` (e.g. `192`, `240`) -> requested chunk count with RAM-tier chunk size
/// - `<count>x<size_kib>` (e.g. `216x512`, `160x256k`) -> explicit count and chunk size
/// - Unrecognized text -> safely falls back to the RAM-tiered auto configuration
#[must_use]
pub(crate) fn select_transient_pool_config(
    total_ram_bytes: u64,
    env_override: Option<&str>,
) -> Option<TransientPoolConfig> {
    let auto = auto_transient_pool_tier(total_ram_bytes);
    let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(auto);
    };
    if raw == "0"
        || raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("stock")
        || raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("no")
    {
        return None;
    }
    if raw == "1"
        || raw.eq_ignore_ascii_case("auto")
        || raw.eq_ignore_ascii_case("on")
        || raw.eq_ignore_ascii_case("true")
        || raw.eq_ignore_ascii_case("yes")
    {
        return Some(auto);
    }
    if let Some((count_part, size_part)) = raw
        .split_once('x')
        .or_else(|| raw.split_once('X'))
        .or_else(|| raw.split_once('×'))
    {
        if let (Ok(count), Some(size_bytes)) = (
            count_part.trim().parse::<u32>(),
            parse_chunk_size_kib(size_part),
        ) && count > 0
        {
            return Some(clamp_transient_pool(count, size_bytes));
        }
        return Some(auto);
    }
    if let Ok(count) = raw.parse::<u32>()
        && count > 0
    {
        return Some(clamp_transient_pool(count, auto.chunk_size));
    }
    Some(auto)
}

fn query_host_ram_bytes() -> u64 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: Plain Win32 POD struct initialized with `dwLength`.
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullTotalPhys != 0 {
            return pegasus_core::sim::clamp_physical_ram(status.ullTotalPhys, status.ullAvailPhys)
                .0;
        }
    }
    0
}

struct TransientPoolState {
    img: TitleImage,
    config: TransientPoolConfig,
}

static TRANSIENT_POOL_STATE: OnceLock<TransientPoolState> = OnceLock::new();
static TRANSIENT_POOL_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TRANSIENT_POOL_ATTEMPTED: AtomicBool = AtomicBool::new(false);

extern "system" fn hook_init_transient_pool() -> u8 {
    // SAFETY: Matches verified 0-arg `bool grcDevice::InitTransientPool()` (`0x145C5FF00`).
    let orig: extern "system" fn() -> u8 = unsafe { TRANSIENT_POOL_ORIG.load_fn() };
    let Some(state) = TRANSIENT_POOL_STATE.get() else {
        return orig();
    };
    let count_addr = state.img.rva(RETAIL_TRANSIENT_CHUNK_COUNT_RVA);
    let size_addr = state.img.rva(RETAIL_TRANSIENT_CHUNK_SIZE_RVA);
    let batch_size_addr = state.img.rva(RETAIL_TRANSIENT_BATCH_SIZE_RVA);
    let cfg = state.config;

    // SAFETY: Mapped title `.bss`/`.data` globals read by `0x145C5FF00` on main startup thread.
    let (orig_count, orig_size, orig_batch_size) = unsafe {
        let oc = TitleImage::read_volatile::<u32>(count_addr);
        let os = TitleImage::read_volatile::<u32>(size_addr);
        let ob = TitleImage::read_volatile::<u32>(batch_size_addr);
        TitleImage::write_volatile::<u32>(count_addr, cfg.chunk_count);
        TitleImage::write_volatile::<u32>(size_addr, cfg.chunk_size);
        if ob == os || ob == 0 {
            TitleImage::write_volatile::<u32>(batch_size_addr, cfg.chunk_size);
        }
        (oc, os, ob)
    };

    let ok = orig();
    if ok != 0 {
        tracing::info!(
            orig_count,
            orig_size_kib = orig_size >> 10,
            chunk_count = cfg.chunk_count,
            chunk_size_kib = cfg.chunk_size_kib(),
            total_mib = cfg.total_mib(),
            est_borrow_pool = cfg.est_borrow_pool(),
            "title_hooks: transient chunk pool expanded in grcDevice::InitTransientPool"
        );
        return ok;
    }

    tracing::warn!(
        chunk_count = cfg.chunk_count,
        chunk_size_kib = cfg.chunk_size_kib(),
        total_mib = cfg.total_mib(),
        "title_hooks: expanded transient pool init failed; restoring stock parameters and retrying"
    );
    // SAFETY: Restores exact stock values before retrying `grcDevice::InitTransientPool`.
    unsafe {
        TitleImage::write_volatile::<u32>(count_addr, orig_count);
        TitleImage::write_volatile::<u32>(size_addr, orig_size);
        TitleImage::write_volatile::<u32>(batch_size_addr, orig_batch_size);
    }
    orig()
}

/// Detours `grcDevice::InitTransientPool` (`0x145C5FF00`) on verified retail builds to
/// expand the global transient draw/constant/descriptor chunk pool (`PEGASUS_TRANSIENT_CHUNKS`).
pub fn transient_pool(build_hash: &str, img: TitleImage) {
    if TRANSIENT_POOL_ATTEMPTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let ram_bytes = query_host_ram_bytes();
    let raw_env = pegasus_core::env::var("PEGASUS_TRANSIENT_CHUNKS").ok();
    let Some(cfg) = select_transient_pool_config(ram_bytes, raw_env.as_deref()) else {
        tracing::info!(
            flag = "PEGASUS_TRANSIENT_CHUNKS",
            host_ram_gib = ram_bytes >> 30,
            "title_hooks: transient chunk pool scaling disabled; keeping retail stock pool"
        );
        return;
    };
    let is_verified_retail = pegasus_game::KNOWN_BUILDS
        .first()
        .is_some_and(|b| build_hash.eq_ignore_ascii_case(b.blake3));
    if !is_verified_retail {
        tracing::warn!(
            build_hash,
            "title_hooks: transient chunk pool detour skipped for unrecognized build hash"
        );
        return;
    }
    let _ = TRANSIENT_POOL_STATE.set(TransientPoolState { img, config: cfg });
    // SAFETY: Verified retail build hash and exact 17-byte RIP-free prologue at `0x05C5_FF00`
    // before title threads start.
    match unsafe {
        img.install_detour(
            &RETAIL_INIT_TRANSIENT_POOL,
            hook_init_transient_pool as *const () as usize,
            &TRANSIENT_POOL_ORIG,
        )
    } {
        Ok(()) => tracing::info!(
            rva = format_args!("{:#x}", RETAIL_INIT_TRANSIENT_POOL.rva),
            host_ram_gib = ram_bytes >> 30,
            chunk_count = cfg.chunk_count,
            chunk_size_kib = cfg.chunk_size_kib(),
            total_mib = cfg.total_mib(),
            est_borrow_pool = cfg.est_borrow_pool(),
            "title_hooks: armed grcDevice::InitTransientPool chunk pool expansion"
        ),
        Err(err) => tracing::warn!(
            rva = format_args!("{:#x}", RETAIL_INIT_TRANSIENT_POOL.rva),
            "title_hooks: grcDevice::InitTransientPool detour skipped due to byte mismatch: {err}"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        RETAIL_INIT_TRANSIENT_POOL, TRANSIENT_ALIGN_BYTES, TRANSIENT_GIB, TRANSIENT_KIB,
        TRANSIENT_MAX_CHUNK_SIZE, TRANSIENT_MAX_CHUNKS, TRANSIENT_MAX_TOTAL_BYTES,
        TRANSIENT_MIN_CHUNK_SIZE, TRANSIENT_MIN_CHUNKS, TTDB_GIB, TTDB_HIGH_VRAM_GAMEPLAY,
        TTDB_MID_VRAM_GAMEPLAY, TTDB_STOCK_GAMEPLAY, TransientPoolConfig, parse_ttdb_budget_env,
        select_transient_pool_config, ttdb_gameplay_tier,
    };

    const RETAIL_BUILD_HASH: &str =
        "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

    fn retail_range_cfg() -> pegasus_game::hooks::RangeAllocator {
        pegasus_game::hooks::hooks(RETAIL_BUILD_HASH)
            .and_then(|h| h.range_allocator)
            .expect("retail build must expose range_allocator hook metadata")
    }

    #[test]
    fn range_allocator_free_node_patch_changes_only_je_to_jbe() {
        let patch = retail_range_cfg().is_free_node_head;
        assert_eq!(patch.old.len(), patch.new.len());
        assert_eq!(patch.old[7], 0x74);
        assert_eq!(patch.new[7], 0x76);
        assert_eq!(&patch.old[..7], &patch.new[..7]);
        assert_eq!(patch.old[8], patch.new[8]);
        let diffs = patch
            .old
            .iter()
            .zip(patch.new)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(diffs, 1);
    }

    #[test]
    fn range_allocator_slot_ensure_prologue_fits_detour_constraints() {
        let func = retail_range_cfg().slot_ensure;
        let len = func.entry.len();
        assert_eq!(len, 15);
        assert!((5..=19).contains(&len));
        assert!(func.rip_fixups.is_empty());
    }

    #[test]
    fn range_allocator_globals_match_verified_offsets() {
        let cfg = retail_range_cfg();
        assert_eq!(cfg.watermark, cfg.capacity + 0x12);
        assert_eq!(cfg.head_a, cfg.capacity + 0x14);
        assert_eq!(cfg.head_b, cfg.capacity + 0x16);
        assert_eq!(cfg.head_b - cfg.head_a, 2);
    }

    #[test]
    fn ttdb_budget_tiers_scale_by_vram_and_respect_kill_switch() {
        use pegasus_hle::resident::Pressure;

        // <= 10 GiB (and pre-probe 0) stay stock 128/512/1024 to protect 8-10 GB GPUs.
        assert_eq!(
            ttdb_gameplay_tier(0, false, Pressure::Normal),
            TTDB_STOCK_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(8 * TTDB_GIB, false, Pressure::Normal),
            TTDB_STOCK_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(10 * TTDB_GIB, false, Pressure::Normal),
            TTDB_STOCK_GAMEPLAY
        );
        // 12-16 GiB scale cleanly to 256/768/1536 under Normal pressure.
        assert_eq!(
            ttdb_gameplay_tier(12 * TTDB_GIB, false, Pressure::Normal),
            TTDB_MID_VRAM_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(16 * TTDB_GIB, false, Pressure::Normal),
            TTDB_MID_VRAM_GAMEPLAY
        );
        // >= 20 GiB (24/32 GB) or Resident Mode scale to 512/1536/2048 under Normal pressure.
        assert_eq!(
            ttdb_gameplay_tier(20 * TTDB_GIB, false, Pressure::Normal),
            TTDB_HIGH_VRAM_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(32 * TTDB_GIB, false, Pressure::Normal),
            TTDB_HIGH_VRAM_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(16 * TTDB_GIB, true, Pressure::Normal),
            TTDB_HIGH_VRAM_GAMEPLAY
        );
        // SoftCapped steps down one tier cleanly; PriorityDowngrade / EmergencyEvict local VRAM
        // pressure drops to stock limits even when Resident Mode is OFF.
        assert_eq!(
            ttdb_gameplay_tier(32 * TTDB_GIB, true, Pressure::SoftCapped),
            TTDB_MID_VRAM_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(16 * TTDB_GIB, false, Pressure::SoftCapped),
            TTDB_STOCK_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(32 * TTDB_GIB, false, Pressure::PriorityDowngrade),
            TTDB_STOCK_GAMEPLAY
        );
        assert_eq!(
            ttdb_gameplay_tier(32 * TTDB_GIB, true, Pressure::EmergencyEvict),
            TTDB_STOCK_GAMEPLAY
        );
        // Host-RAM pressure alone (while local VRAM is Normal on 32 GB GPU) keeps full TTDB tier!
        let split_host_tight = pegasus_hle::resident::classify_pressure_split(
            30 * TTDB_GIB,
            12 * TTDB_GIB,
            32 * TTDB_GIB,
            Some(4 * TTDB_GIB),
            Some(5 * TTDB_GIB),
            Pressure::Normal,
        );
        assert_eq!(split_host_tight.vram, Pressure::Normal);
        assert_eq!(split_host_tight.host, Pressure::PriorityDowngrade);
        assert_eq!(
            ttdb_gameplay_tier(32 * TTDB_GIB, false, split_host_tight.vram),
            TTDB_HIGH_VRAM_GAMEPLAY
        );

        assert!(parse_ttdb_budget_env(None));
        assert!(parse_ttdb_budget_env(Some("1")));
        assert!(parse_ttdb_budget_env(Some("on")));
        assert!(!parse_ttdb_budget_env(Some("0")));
        assert!(!parse_ttdb_budget_env(Some("off")));
        assert!(!parse_ttdb_budget_env(Some("FALSE")));

        let spec = pegasus_game::hooks::hooks(RETAIL_BUILD_HASH)
            .and_then(|h| h.ttdb_budget)
            .expect("retail build must expose ttdb_budget");
        assert_eq!(spec.set_mode.rva, 0x03BD_D9B0);
        assert_eq!(spec.limits, 0x09C3_E1C0);
        assert_eq!(spec.set_mode.entry.len(), 14);
    }

    fn assert_transient_invariants(cfg: TransientPoolConfig) {
        assert!(
            (TRANSIENT_MIN_CHUNKS..=TRANSIENT_MAX_CHUNKS).contains(&cfg.chunk_count),
            "chunk_count {} outside safe u8 budget bounds",
            cfg.chunk_count
        );
        assert!(cfg.chunk_count < 255);
        assert!(
            (TRANSIENT_MIN_CHUNK_SIZE..=TRANSIENT_MAX_CHUNK_SIZE).contains(&cfg.chunk_size),
            "chunk_size {} outside allowed range",
            cfg.chunk_size
        );
        assert!(cfg.chunk_size.is_power_of_two());
        assert!(cfg.chunk_size.is_multiple_of(TRANSIENT_ALIGN_BYTES));
        assert!(cfg.total_bytes() <= TRANSIENT_MAX_TOTAL_BYTES);
    }

    #[test]
    fn transient_pool_config_scales_by_ram_and_respects_stock_kill_switch() {
        // Explicit stock / off kill switches return None.
        for off in ["0", "off", "OFF", "stock", "STOCK", "false", "no"] {
            assert_eq!(
                select_transient_pool_config(32 * TRANSIENT_GIB, Some(off)),
                None
            );
        }

        // >= 24 GiB RAM -> 240 x 512 KiB = 120 MiB.
        let high = select_transient_pool_config(32 * TRANSIENT_GIB, None).unwrap();
        assert_eq!(
            high,
            TransientPoolConfig {
                chunk_count: 240,
                chunk_size: 512 * TRANSIENT_KIB,
            }
        );
        assert_eq!(high.total_mib(), 120);
        assert_eq!(high.est_borrow_pool(), 47);
        assert_transient_invariants(high);

        // 16..24 GiB RAM -> 240 x 256 KiB = 60 MiB.
        let mid = select_transient_pool_config(16 * TRANSIENT_GIB, Some("auto")).unwrap();
        assert_eq!(
            mid,
            TransientPoolConfig {
                chunk_count: 240,
                chunk_size: 256 * TRANSIENT_KIB,
            }
        );
        assert_eq!(mid.total_mib(), 60);
        assert_transient_invariants(mid);

        // < 16 GiB RAM (and unknown 0 fallback) -> 216 x 256 KiB = 54 MiB (never shrinks below retail 216 chunks).
        let low = select_transient_pool_config(12 * TRANSIENT_GIB, None).unwrap();
        assert_eq!(
            low,
            TransientPoolConfig {
                chunk_count: 216,
                chunk_size: 256 * TRANSIENT_KIB,
            }
        );
        assert_eq!(low.total_mib(), 54);
        assert_eq!(low.est_borrow_pool(), 42);
        assert_transient_invariants(low);
        assert_eq!(select_transient_pool_config(0, None), Some(low));
    }

    #[test]
    fn transient_pool_config_clamps_explicit_overrides_to_u8_and_u32_invariants() {
        // Explicit count-only inherits RAM tier chunk size and clamps to [32, 240].
        let tiny = select_transient_pool_config(32 * TRANSIENT_GIB, Some("8")).unwrap();
        assert_eq!(tiny.chunk_count, TRANSIENT_MIN_CHUNKS);
        assert_eq!(tiny.chunk_size, 512 * TRANSIENT_KIB);
        assert_transient_invariants(tiny);

        let huge_count = select_transient_pool_config(32 * TRANSIENT_GIB, Some("999")).unwrap();
        assert_eq!(huge_count.chunk_count, TRANSIENT_MAX_CHUNKS);
        assert_eq!(huge_count.chunk_size, 512 * TRANSIENT_KIB);
        assert_transient_invariants(huge_count);

        // Explicit COUNTxSIZE_KIB enforces power-of-two size and <= 128 MiB total cap.
        let custom = select_transient_pool_config(16 * TRANSIENT_GIB, Some("128x512")).unwrap();
        assert_eq!(
            custom,
            TransientPoolConfig {
                chunk_count: 128,
                chunk_size: 512 * TRANSIENT_KIB,
            }
        );
        assert_eq!(custom.total_mib(), 64);
        assert_transient_invariants(custom);

        // 240 x 1024 KiB would exceed 128 MiB -> clamped to 128 x 1024 KiB = 128 MiB.
        let capped_total =
            select_transient_pool_config(32 * TRANSIENT_GIB, Some("240x1024k")).unwrap();
        assert_eq!(capped_total.chunk_count, 128);
        assert_eq!(capped_total.chunk_size, 1024 * TRANSIENT_KIB);
        assert_eq!(capped_total.total_mib(), 128);
        assert_transient_invariants(capped_total);

        // Non-power-of-two size snaps up cleanly; out-of-range size clamps to [256, 1024] KiB.
        let snapped = select_transient_pool_config(32 * TRANSIENT_GIB, Some("160x300")).unwrap();
        assert_eq!(snapped.chunk_size, 512 * TRANSIENT_KIB);
        assert_eq!(snapped.chunk_count, 160);
        assert_transient_invariants(snapped);

        let over_size = select_transient_pool_config(32 * TRANSIENT_GIB, Some("64x4096")).unwrap();
        assert_eq!(over_size.chunk_size, TRANSIENT_MAX_CHUNK_SIZE);
        assert_eq!(over_size.chunk_count, 64);
        assert_transient_invariants(over_size);

        // Garbage string falls back safely to auto tier.
        assert_eq!(
            select_transient_pool_config(32 * TRANSIENT_GIB, Some("not-a-config")),
            select_transient_pool_config(32 * TRANSIENT_GIB, None)
        );
    }

    #[test]
    fn init_transient_pool_prologue_fits_detour_constraints() {
        assert_eq!(RETAIL_INIT_TRANSIENT_POOL.rva, 0x05C5_FF00);
        assert_eq!(RETAIL_INIT_TRANSIENT_POOL.entry.len(), 17);
        assert!((5..=19).contains(&RETAIL_INIT_TRANSIENT_POOL.entry.len()));
        assert!(RETAIL_INIT_TRANSIENT_POOL.rip_fixups.is_empty());
    }
}
