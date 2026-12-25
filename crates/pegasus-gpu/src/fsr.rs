//! PegasusVI AMD FSR upscaler backend (FSR 3.1 / FSR 4 via `crate::ffx`).
//!
//! Forwards the title's FidelityFX Super Resolution create/query/dispatch calls
//! onto the host PC FidelityFX runtime, remapping console command lists and
//! resources to their host D3D12 counterparts, bracketing mismatched mask states
//! with transitions, applying unified sharpening (`crate::sharpen`), and feeding
//! camera/depth/MV data into `crate::dlssfg`.

use std::ffi::c_void;
use std::sync::atomic::{self, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;

use crate::ffx;
use crate::object::This;

type FfxMsgCallback = unsafe extern "C" fn(msg_type: u32, utf16_msg: *const u16);

#[repr(C)]
#[derive(Clone, Copy)]
struct FfxUpscaleCreateDesc {
    header: ffx::FfxHeader,
    create_flags: u32,
    max_render_dims: [u32; 2],
    max_output_dims: [u32; 2],
    msg_cb: Option<FfxMsgCallback>,
}

#[repr(C)]
struct FfxUpscaleVersionDesc {
    header: ffx::FfxHeader,
    header_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FfxUpscaleDispatchDesc {
    header: ffx::FfxHeader,
    cmd_list: *mut c_void,
    /// `[color, depth, motion_vectors, exposure, reactive, transparency_and_comp, output]`.
    surfaces: [ffx::FfxResource; SURFACE_COUNT],
    jitter_px: [f32; 2],
    mv_scale: [f32; 2],
    render_dims: [u32; 2],
    output_dims: [u32; 2],
    enable_sharpening: u8,
    rcas_sharpness: f32,
    delta_ms: f32,
    pre_exp: f32,
    reset_history: u8,
    clip_planes: [f32; 2],
    fov_y_rad: f32,
    view_space_meters: f32,
    dispatch_flags: u32,
}

const _FFX_UPSCALE_ABI: () = {
    assert!(std::mem::size_of::<ffx::FfxResource>() == 48);
    assert!(std::mem::size_of::<FfxUpscaleCreateDesc>() == 48);
    assert!(std::mem::offset_of!(FfxUpscaleDispatchDesc, jitter_px) == 0x168);
    assert!(std::mem::offset_of!(FfxUpscaleDispatchDesc, rcas_sharpness) == 0x18C);
    assert!(std::mem::offset_of!(FfxUpscaleDispatchDesc, reset_history) == 0x198);
    assert!(std::mem::size_of::<FfxUpscaleDispatchDesc>() == 0x1B0);
};

const SLOT_OUTPUT: usize = 6;
const SURFACE_COUNT: usize = SLOT_OUTPUT + 1;
const REQUIRED: [usize; 4] = [0, 1, 2, SLOT_OUTPUT];

fn resolve_surfaces<T>(mut resolve: impl FnMut(usize, bool) -> T) -> [T; SURFACE_COUNT] {
    std::array::from_fn(|slot| resolve(slot, slot == SLOT_OUTPUT))
}

fn missing_slots<T>(surfaces: &[Option<T>; SURFACE_COUNT]) -> impl Iterator<Item = usize> + '_ {
    REQUIRED
        .into_iter()
        .filter(|&slot| surfaces[slot].is_none())
}

#[test]
fn surfaces_resolve_in_order_and_allow_optional_gaps() {
    let mut order = Vec::new();
    let mut surfaces = resolve_surfaces(|slot, output| {
        order.push((slot, output));
        (slot < 3 || output).then_some(slot)
    });
    assert_eq!(
        order,
        [
            (0, false),
            (1, false),
            (2, false),
            (3, false),
            (4, false),
            (5, false),
            (6, true)
        ]
    );
    assert_eq!(missing_slots(&surfaces).next(), None);
    surfaces[1] = None;
    surfaces[6] = None;
    assert!(missing_slots(&surfaces).eq([1, 6]));
}

const FLAG_MV_DISPLAY_RES: u32 = 1 << 1;
const FLAG_MV_JITTERED: u32 = 1 << 2;
const FLAG_DEPTH_INVERTED: u32 = 1 << 3;

static INIT_RESULT: OnceLock<Result<String, String>> = OnceLock::new();
/// Latches `true` if `amd_fidelityfx_*.dll` triggers a hardware SEH fault so `runtime_ready()`
/// immediately degrades to Native TAA2 instead of re-entering a faulting upscaler DLL.
static RUNTIME_FAULTED: atomic::AtomicBool = atomic::AtomicBool::new(false);

/// Loads the FidelityFX runtime and verifies at least one upscaler provider exists.
pub fn load_ffx_upscaler() -> Result<String, String> {
    INIT_RESULT.get_or_init(probe_upscaler).clone()
}

fn probe_upscaler() -> Result<String, String> {
    let summary = ffx::load_once()?;
    if ffx::versions(ffx::CREATE_UPSCALE).is_empty() {
        Err(format!(
            "FidelityFX runtime exposes no upscaler on this GPU ({summary})"
        ))
    } else {
        Ok(summary)
    }
}

const fn runtime_ready_given(init_ok: bool, faulted: bool) -> bool {
    init_ok && !faulted
}

fn mark_runtime_faulted(reason: &str) {
    if !RUNTIME_FAULTED.swap(true, Ordering::AcqRel) {
        crate::dlss::missing(crate::dlss::FSR, reason);
        crate::dlss::note_backend_fault();
    }
}

/// Returns whether the FSR upscaler backend initialized successfully and has not SEH-faulted.
pub fn runtime_ready() -> bool {
    runtime_ready_given(
        INIT_RESULT.get().is_some_and(Result::is_ok),
        RUNTIME_FAULTED.load(Ordering::Acquire),
    )
}

static ACTIVE_PROVIDER: Mutex<Option<String>> = Mutex::new(None);

/// Returns the running (or newest available) FSR upscaler provider version string.
pub fn runtime_version() -> Option<String> {
    // active FSR provider version string
    let active = ACTIVE_PROVIDER
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    active.or_else(|| {
        runtime_ready()
            .then(|| {
                ffx::versions(ffx::CREATE_UPSCALE)
                    .into_iter()
                    .next()
                    .map(|(_, name)| name)
            })
            .flatten()
    })
}

struct FsrHandle {
    ctx: Mutex<ffx::Context>,
}

// SAFETY: FidelityFX context pointer is serialized behind its Mutex.
unsafe impl Send for FsrHandle {}
unsafe impl Sync for FsrHandle {}

impl Drop for FsrHandle {
    fn drop(&mut self) {
        let Some(table) = ffx::table() else { return };
        let ctx_ptr = self.ctx.get_mut().unwrap_or_else(|p| p.into_inner());
        let rc = ffx::call_guarded("ffxDestroyContext(upscale)", || {
            // SAFETY: handle created by `ffxCreateContext` with all referencing GPU lists retired.
            unsafe { (table.destroy)(ctx_ptr, std::ptr::null()) }
        });
        match rc {
            Ok(ffx::OK) => {}
            Ok(code) => {
                tracing::warn!(rc = code, "pegasus fsr: failed to destroy upscaler context")
            }
            Err(_) => mark_runtime_faulted("FidelityFX upscaler faulted during context teardown"),
        }
        STAT_DESTROYED.fetch_add(1, Ordering::Relaxed);
    }
}

/// FSR context state owned by a title upscaler object.
pub(crate) struct FsrUpscalerContext {
    handle: Option<Arc<FsrHandle>>,
}
pub(crate) use FsrUpscalerContext as Context;

static STAT_CREATED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_DESTROYED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_REFUSED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_DISPATCHED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_FAILED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_SKIPPED: atomic::AtomicU64 = atomic::AtomicU64::new(0);

unsafe extern "C" fn on_ffx_message(severity: u32, utf16_ptr: *const u16) {
    static MSG_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
    if utf16_ptr.is_null() || MSG_COUNT.fetch_add(1, Ordering::Relaxed) >= 50 {
        return;
    }
    let message = windows::core::PCWSTR(utf16_ptr);
    // SAFETY: the runtime supplies a terminated message for the duration of this callback.
    let units = unsafe { message.as_wide() };
    let msg = String::from_utf16_lossy(units);
    let level = if severity == 0 { "error" } else { "warning" };
    tracing::warn!(level, text = msg.trim_end(), "pegasus fsr runtime message");
}

fn find_chained_version(guest_desc: *const u8) -> Option<u32> {
    // SAFETY: caller supplies a valid `FfxUpscaleCreateDesc` starting with `ffx::FfxHeader`.
    let mut cursor = unsafe { guest_desc.cast::<ffx::FfxHeader>().read_unaligned() }.next;
    // Advance only when consuming a node. Even a cyclic chain ends at the budget.
    let headers = std::iter::from_fn(|| {
        let node = std::ptr::NonNull::new(cursor)?;
        // SAFETY: descriptor nodes may be unaligned in title memory.
        let header = unsafe { node.read_unaligned() };
        cursor = header.next;
        Some((node, header.kind))
    });
    let (node, _) = headers
        .take(8)
        .find(|&(_, kind)| kind == ffx::CREATE_UPSCALE_VERSION)?;
    // SAFETY: the matching node carries the version descriptor.
    Some(unsafe { node.cast::<FfxUpscaleVersionDesc>().read_unaligned() }.header_version)
}

#[test]
fn version_search_stops_after_eight_links() {
    let mut root = ffx::FfxHeader::of_kind(ffx::CREATE_UPSCALE);
    let mut nodes: [_; 9] = std::array::from_fn(|_| FfxUpscaleVersionDesc {
        header: ffx::FfxHeader::of_kind(0),
        header_version: 17,
    });
    for i in 1..nodes.len() {
        nodes[i - 1].header.next = (&raw mut nodes[i]).cast();
    }
    nodes[8].header.kind = ffx::CREATE_UPSCALE_VERSION;
    root.next = (&raw mut nodes[0]).cast();
    assert_eq!(find_chained_version((&raw const root).cast()), None);
    root.next = (&raw mut nodes[1]).cast();
    assert_eq!(find_chained_version((&raw const root).cast()), Some(17));
}

/// Creates a host FidelityFX upscaler context mirroring the title's `ffxCreateContextDescUpscale`.
pub(crate) fn create(guest_desc: *const u8) -> (Context, u32) {
    let _zone = pegasus_tracy::zone!("pegasus fsr create");
    // SAFETY: valid title upscale creation descriptor.
    let src = unsafe { guest_desc.cast::<FfxUpscaleCreateDesc>().read_unaligned() };
    let fail = |reason: &str, code: u32| {
        STAT_REFUSED.fetch_add(1, Ordering::Relaxed);
        tracing::error!(
            code,
            reason,
            "pegasus fsr: upscaler context creation failed"
        );
        (
            Context { handle: None },
            if code == ffx::OK { ffx::ERROR } else { code },
        )
    };

    let Some(table) = ffx::table() else {
        return fail("FidelityFX runtime not loaded", ffx::ERROR);
    };
    let Some(mut backend) = ffx::dx12_backend() else {
        return fail("host D3D12 device missing", ffx::ERROR);
    };

    let title_ver = find_chained_version(guest_desc);
    let mut ver_node = FfxUpscaleVersionDesc {
        header: ffx::FfxHeader::of_kind(ffx::CREATE_UPSCALE_VERSION),
        header_version: title_ver.unwrap_or(0),
    };
    if title_ver.is_some() {
        backend.header.next = &mut ver_node.header;
    }
    let mut host_create = FfxUpscaleCreateDesc {
        header: ffx::FfxHeader {
            kind: ffx::CREATE_UPSCALE,
            next: &mut backend.header,
        },
        create_flags: src.create_flags,
        max_render_dims: src.max_render_dims,
        max_output_dims: src.max_output_dims,
        msg_cb: Some(on_ffx_message as FfxMsgCallback),
    };

    if let Some(host) = crate::host::host() {
        host.log_video_memory("before FSR upscaler create");
    }
    let mut raw_ctx: ffx::Context = std::ptr::null_mut();
    let mut rc = match ffx::call_guarded("ffxCreateContext(upscale)", || {
        // SAFETY: stack-live descriptor chain passed to `ffxCreateContext`.
        unsafe { (table.create)(&mut raw_ctx, &mut host_create.header, std::ptr::null()) }
    }) {
        Ok(code) => code,
        Err(fault) => {
            mark_runtime_faulted(&format!(
                "FidelityFX upscaler SEH fault during create ({fault})"
            ));
            return fail(
                "FidelityFX runtime raised SEH exception during create",
                ffx::ERROR,
            );
        }
    };
    // Retry once without the console's chained `CREATE_UPSCALE_VERSION` node in case the host
    // PC FidelityFX loader (e.g. FSR 3.1 on RDNA 2) rejects Xbox's header-version tag.
    if (rc != ffx::OK || raw_ctx.is_null()) && title_ver.is_some() {
        tracing::warn!(
            rc,
            "pegasus fsr: create rejected chained Xbox version header; retrying with host default version"
        );
        backend.header.next = std::ptr::null_mut();
        host_create.header.next = &mut backend.header;
        raw_ctx = std::ptr::null_mut();
        rc = match ffx::call_guarded("ffxCreateContext(upscale-default-ver)", || {
            // SAFETY: stack-live descriptor chain without `ver_node`.
            unsafe { (table.create)(&mut raw_ctx, &mut host_create.header, std::ptr::null()) }
        }) {
            Ok(code) => code,
            Err(fault) => {
                mark_runtime_faulted(&format!(
                    "FidelityFX upscaler SEH fault during create retry ({fault})"
                ));
                return fail(
                    "FidelityFX runtime raised SEH exception during create retry",
                    ffx::ERROR,
                );
            }
        };
    }
    if let Some(host) = crate::host::host() {
        host.log_video_memory("after FSR upscaler create");
    }

    if rc != ffx::OK || raw_ctx.is_null() {
        return fail("runtime rejected upscale context", rc);
    }
    STAT_CREATED.fetch_add(1, Ordering::Relaxed);
    let provider_name = ffx::provider(&mut raw_ctx);
    tracing::info!(
        flags = format_args!("{:#x}", src.create_flags),
        max_render = format_args!("{}x{}", src.max_render_dims[0], src.max_render_dims[1]),
        max_upscale = format_args!("{}x{}", src.max_output_dims[0], src.max_output_dims[1]),
        // The version the title chained, as major.minor.patch (10, 10 and 12 bits).
        headers = title_ver.map_or_else(
            || String::from("none"),
            |packed| format!(
                "{}.{}.{}",
                packed >> 22,
                (packed >> 12) & 0x3ff,
                packed & 0xfff
            )
        ),
        provider = provider_name.as_deref().unwrap_or("?"),
        "pegasus fsr: upscaler context created"
    );
    *ACTIVE_PROVIDER.lock().unwrap_or_else(|p| p.into_inner()) = provider_name;
    (
        Context {
            handle: Some(Arc::new(FsrHandle {
                ctx: Mutex::new(raw_ctx),
            })),
        },
        ffx::OK,
    )
}

/// Forwards jitter/memory queries to the active host FidelityFX upscaler context.
pub(crate) fn query(ctx: &Context, guest_desc: *mut u8) -> Option<u32> {
    let handle = ctx.handle.as_ref()?;
    let table = ffx::table()?;
    // SAFETY: guest query descriptor begins with `ffx::FfxHeader`.
    let kind = unsafe { guest_desc.cast::<ffx::FfxHeader>().read_unaligned() }.kind;
    let byte_len = match kind {
        ffx::QUERY_UPSCALE_JITTER_PHASE_COUNT => 0x20usize,
        ffx::QUERY_UPSCALE_JITTER_OFFSET => 0x28usize,
        ffx::QUERY_UPSCALE_GPU_MEMORY => 0x18usize,
        _ => return None,
    };
    let mut local_buf = [0u64; 5];
    // SAFETY: `byte_len <= 40` fits inside `local_buf`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            guest_desc.cast_const(),
            local_buf.as_mut_ptr().cast::<u8>(),
            byte_len,
        )
    };
    local_buf[1] = 0; // terminate descriptor chain
    let mut raw_ctx = handle.ctx.lock().unwrap_or_else(|p| p.into_inner());
    match ffx::call_guarded("ffxQuery(upscale)", || {
        // SAFETY: valid context handle and unchained copy of the guest query struct.
        unsafe { (table.query)(&mut *raw_ctx, local_buf.as_mut_ptr().cast()) }
    }) {
        Ok(rc) => Some(rc),
        Err(fault) => {
            mark_runtime_faulted(&format!(
                "FidelityFX upscaler SEH fault during query ({fault})"
            ));
            Some(ffx::ERROR)
        }
    }
}

fn ffx_state_to_d3d12_legacy(ffx_bits: u32) -> u32 {
    const TABLE: [(u32, u32); 9] = [
        (ffx::STATE_UNORDERED_ACCESS, 0x0008),
        (ffx::STATE_COMPUTE_READ, 0x0040),
        (1 << 3, 0x0080),
        (1 << 4, 0x0800),
        (1 << 5, 0x0400),
        (1 << 6, 0x0200),
        (1 << 8, 0x0004),
        (1 << 9, 0x0010),
        (1 << 0, 0x0000),
    ];
    let mut out = 0u32;
    for &(mask, d3d) in &TABLE {
        if (ffx_bits & mask) != 0 {
            out |= d3d;
        }
    }
    out
}

#[inline]
fn sanitize_delta_ms(delta_ms: f32) -> f32 {
    if delta_ms.is_finite() && delta_ms > 0.0 {
        delta_ms.clamp(0.1, 1000.0)
    } else {
        16.666_666
    }
}

#[inline]
fn sanitize_pre_exposure(pre_exp: f32) -> f32 {
    if pre_exp.is_finite() && pre_exp > 0.0 {
        pre_exp
    } else {
        1.0
    }
}

#[inline]
fn sanitize_mv_scale(mv_scale: [f32; 2]) -> [f32; 2] {
    mv_scale.map(|s| if s.is_finite() && s != 0.0 { s } else { 1.0 })
}

#[inline]
fn sanitize_jitter(jitter: [f32; 2]) -> [f32; 2] {
    jitter.map(|j| if j.is_finite() { j } else { 0.0 })
}

fn log_dispatch_failure(rc: u32) {
    STAT_FAILED.fetch_add(1, Ordering::Relaxed);
    static WARNED: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::error!(
            what = "dispatching",
            rc,
            "pegasus fsr: dispatch failed (logged once)"
        );
    }
}

/// Records an AMD FSR upscale dispatch onto the host command list for `title_list`.
pub(crate) fn dispatch(
    fsr_ctx: &Context,
    create_flags: u32,
    guest_desc: *const u8,
    title_list: This,
) -> u32 {
    let _zone = pegasus_tracy::zone!("pegasus fsr dispatch");
    // SAFETY: valid title upscale dispatch descriptor.
    let src = unsafe { guest_desc.cast::<FfxUpscaleDispatchDesc>().read_unaligned() };
    let table = match ffx::table() {
        Some(found) => found,
        None => return ffx::ERROR,
    };
    let Some(handle) = fsr_ctx.handle.clone() else {
        STAT_SKIPPED.fetch_add(1, Ordering::Relaxed);
        let err_code = ffx::ERROR;
        return err_code;
    };

    let mut status_out = ffx::ERROR;
    let mut visited_list = false;

    crate::list::with_state(title_list, |cmd_list, draw_state| {
        visited_list = true;
        let guest_ptrs = src.surfaces.map(|r| r.resource as This);
        let required_state = |idx: usize| {
            if idx == SLOT_OUTPUT {
                ffx::STATE_UNORDERED_ACCESS
            } else {
                ffx::STATE_COMPUTE_READ
            }
        };

        let mut bracketed = [None; SURFACE_COUNT];
        for (idx, pair) in bracketed.iter_mut().enumerate() {
            if !guest_ptrs[idx].is_null()
                && crate::resource::host_side(guest_ptrs[idx]).is_some()
                && (src.surfaces[idx].state & required_state(idx)) == 0
            {
                let before = ffx_state_to_d3d12_legacy(src.surfaces[idx].state);
                let during = ffx_state_to_d3d12_legacy(required_state(idx));
                if before != during {
                    *pair = Some((before, during));
                    crate::barriers::title_transition(
                        cmd_list,
                        guest_ptrs[idx] as usize,
                        u32::MAX,
                        before,
                        during,
                    );
                }
            }
        }

        let host_surfaces = resolve_surfaces(|idx, output| {
            if output {
                crate::dlss::output_resource(cmd_list, guest_ptrs[idx])
            } else {
                crate::dlss::input_resource(cmd_list, guest_ptrs[idx])
            }
        });

        let dispatch_rc = if missing_slots(&host_surfaces).next().is_none() {
            let mut patched = src;
            patched.header.next = std::ptr::null_mut();
            patched.cmd_list = cmd_list.d3d_list().as_raw();
            for (idx, dst_slot) in patched.surfaces.iter_mut().enumerate() {
                let effective_state = if bracketed[idx].is_some() {
                    required_state(idx)
                } else {
                    src.surfaces[idx].state
                };
                *dst_slot = host_surfaces[idx].map_or(ffx::FfxResource::NONE, |res| {
                    ffx::resource(res, effective_state)
                });
            }
            let sharp = crate::sharpen::amount();
            patched.enable_sharpening = u8::from(sharp > 0.0);
            patched.rcas_sharpness = sharp;
            patched.jitter_px = sanitize_jitter(src.jitter_px);
            patched.mv_scale = sanitize_mv_scale(src.mv_scale);
            patched.delta_ms = sanitize_delta_ms(src.delta_ms);
            patched.pre_exp = sanitize_pre_exposure(src.pre_exp);

            if crate::diag_snapshot::is_recording() {
                crate::cardzones::own(cmd_list, crate::diag_snapshot::targets::ZONE_DIAG_READBACK);
                crate::diag_snapshot::targets::capture_upscaler_inputs(
                    cmd_list,
                    host_surfaces[0],
                    host_surfaces[1],
                );
            }
            if crate::sentinel::is_enabled() {
                crate::sentinel::tap_pre_upscale_color(cmd_list, host_surfaces[0]);
            }

            crate::cardzones::own(cmd_list, "layer: upscaler (FSR)");
            let mut raw_ctx = handle.ctx.lock().unwrap_or_else(|p| p.into_inner());
            let rc = match ffx::call_guarded("ffxDispatch(upscale)", || {
                // SAFETY: open host command list, live host resources, and locked FFX context.
                unsafe { (table.dispatch)(&mut *raw_ctx, &patched.header) }
            }) {
                Ok(code) => code,
                Err(fault) => {
                    mark_runtime_faulted(&format!(
                        "FidelityFX upscaler SEH fault during dispatch ({fault})"
                    ));
                    ffx::ERROR
                }
            };
            Some(rc)
        } else {
            STAT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            static WARNED_MISSING: atomic::AtomicBool = atomic::AtomicBool::new(false);
            if !WARNED_MISSING.swap(true, Ordering::Relaxed) {
                let missing: Vec<_> = missing_slots(&host_surfaces).collect();
                tracing::warn!(missing = ?missing, "pegasus fsr: skipped dispatch due to missing host surface(s)");
            }
            None
        };

        let fg_packet = crate::dlssfg::FgHandoff {
            depth: guest_ptrs[1],
            depth_read: &|| {
                host_surfaces[1].and_then(|depth| {
                    crate::dlssfg::DepthRead::capture(src.surfaces[1], Some(depth.as_raw()))
                })
            },
            vectors: guest_ptrs[2],
            render: src.render_dims,
            upscale: src.output_dims,
            vectors_scale: src.mv_scale,
            jitter: src.jitter_px,
            reset: src.reset_history != 0,
            planes: src.clip_planes,
            fov: src.fov_y_rad,
            depth_inverted: (create_flags & FLAG_DEPTH_INVERTED) != 0,
            vectors_jittered: (create_flags & FLAG_MV_JITTERED) != 0,
            vectors_at_output: (create_flags & FLAG_MV_DISPLAY_RES) != 0,
        };
        // Capture XeSS-FG before restoring a title UAV or depth-write
        // layout. Preserve the existing handoff order for other generators.
        let early = dispatch_rc == Some(ffx::OK) && crate::dlssfg::capturing_xess();
        if early {
            crate::dlssfg::dispatched(cmd_list, title_list, &fg_packet);
        }

        for (idx, pair) in bracketed.into_iter().enumerate() {
            let Some((before, during)) = pair else {
                continue;
            };
            crate::barriers::title_transition(
                cmd_list,
                guest_ptrs[idx] as usize,
                u32::MAX,
                during,
                before,
            );
        }

        let Some(rc) = dispatch_rc else { return };
        draw_state.after_foreign(cmd_list);
        cmd_list.hold(Box::new(Arc::clone(&handle)));

        if rc != ffx::OK {
            log_dispatch_failure(rc);
            return;
        }
        STAT_DISPATCHED.fetch_add(1, Ordering::Relaxed);
        status_out = ffx::OK;
        crate::dlss::publish_camera_frame_from_dispatch(
            src.render_dims,
            src.output_dims,
            src.clip_planes,
            src.fov_y_rad,
            sanitize_jitter(src.jitter_px),
            (create_flags & FLAG_DEPTH_INVERTED) != 0,
            None,
        );
        if !early {
            crate::dlssfg::dispatched(cmd_list, title_list, &fg_packet);
        }
    });

    if !visited_list {
        STAT_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
    status_out
}

/// Formats periodic FSR upscaler summary (`feature = "diagnostics"`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) -> String {
    let denom = frame_count.max(1.0);
    let rate = |a: &atomic::AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / denom;
    format!(
        "FSR {:.2}/f ok, {:.2}/f fail, {:.2}/f skip (ctx: {} made, {} freed, {} refused)",
        rate(&STAT_DISPATCHED),
        rate(&STAT_FAILED),
        rate(&STAT_SKIPPED),
        STAT_CREATED.load(Ordering::Relaxed),
        STAT_DESTROYED.load(Ordering::Relaxed),
        STAT_REFUSED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_fault_latch_disables_fsr_readiness_cleanly() {
        assert!(runtime_ready_given(true, false));
        assert!(!runtime_ready_given(false, false));
        assert!(!runtime_ready_given(true, true));
        assert!(!runtime_ready_given(false, true));
    }

    #[test]
    fn fsr_dispatch_sanitizes_invalid_temporal_and_motion_inputs() {
        assert!((sanitize_delta_ms(16.666) - 16.666).abs() < 1e-4);
        assert!((sanitize_delta_ms(0.0) - 16.666_666).abs() < 1e-4);
        assert!((sanitize_delta_ms(-1.0) - 16.666_666).abs() < 1e-4);
        assert!((sanitize_delta_ms(f32::NAN) - 16.666_666).abs() < 1e-4);
        assert_eq!(sanitize_delta_ms(0.01), 0.1);
        assert_eq!(sanitize_delta_ms(2500.0), 1000.0);

        assert_eq!(sanitize_pre_exposure(2.5), 2.5);
        assert_eq!(sanitize_pre_exposure(0.0), 1.0);
        assert_eq!(sanitize_pre_exposure(-3.0), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::NAN), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::INFINITY), 1.0);

        assert_eq!(sanitize_mv_scale([-1280.0, 720.0]), [-1280.0, 720.0]);
        assert_eq!(sanitize_mv_scale([0.0, f32::NAN]), [1.0, 1.0]);
        assert_eq!(sanitize_jitter([0.25, f32::NEG_INFINITY]), [0.25, 0.0]);
    }
}
