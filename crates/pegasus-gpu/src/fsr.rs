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
    surfaces: [ffx::FfxResource; 7],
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
const MANDATORY_INPUTS: [usize; 3] = [0, 1, 2];

const FLAG_MV_DISPLAY_RES: u32 = 1 << 1;
const FLAG_MV_JITTERED: u32 = 1 << 2;
const FLAG_DEPTH_INVERTED: u32 = 1 << 3;

static INIT_RESULT: OnceLock<Result<String, String>> = OnceLock::new();

/// Loads the FidelityFX runtime and verifies at least one upscaler provider exists.
pub fn load_ffx_upscaler() -> Result<String, String> {
    // one-time FSR readiness check
    INIT_RESULT
        .get_or_init(|| {
            let summary = ffx::load_once()?;
            let providers = ffx::versions(ffx::CREATE_UPSCALE);
            if providers.is_empty() {
                return Err(format!(
                    "FidelityFX runtime exposes no upscaler on this GPU ({summary})"
                ));
            }
            Ok(summary)
        })
        .clone()
}

/// Returns whether the FSR upscaler backend initialized successfully.
pub fn runtime_ready() -> bool {
    INIT_RESULT.get().is_some_and(Result::is_ok)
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
        // SAFETY: handle created by `ffxCreateContext` with all referencing GPU lists retired.
        let rc = unsafe { (table.destroy)(ctx_ptr, std::ptr::null()) };
        if rc != ffx::OK {
            tracing::warn!(rc, "pegasus fsr: failed to destroy upscaler context");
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
    let mut len = 0usize;
    // SAFETY: runtime-supplied NUL-terminated UTF-16 diagnostic message.
    while unsafe { utf16_ptr.add(len).read() } != 0 {
        len += 1;
    }
    // SAFETY: slice length verified up to NUL terminator.
    let msg = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(utf16_ptr, len) });
    let level = if severity == 0 { "error" } else { "warning" };
    tracing::warn!(level, text = msg.trim_end(), "pegasus fsr runtime message");
}

fn find_chained_version(guest_desc: *const u8) -> Option<u32> {
    // SAFETY: caller supplies a valid `FfxUpscaleCreateDesc` starting with `ffx::FfxHeader`.
    let mut cursor = unsafe { guest_desc.cast::<ffx::FfxHeader>().read_unaligned() }.next;
    for _ in 0..8 {
        if cursor.is_null() {
            return None;
        }
        // SAFETY: chained descriptor node in title memory.
        let hdr = unsafe { cursor.read_unaligned() };
        if hdr.kind == ffx::CREATE_UPSCALE_VERSION {
            // SAFETY: node matches `FfxUpscaleVersionDesc`.
            return Some(
                unsafe { cursor.cast::<FfxUpscaleVersionDesc>().read_unaligned() }.header_version,
            );
        }
        cursor = hdr.next;
    }
    None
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
    // SAFETY: stack-live descriptor chain passed to `ffxCreateContext`.
    let rc = unsafe { (table.create)(&mut raw_ctx, &mut host_create.header, std::ptr::null()) };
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
    // SAFETY: valid context handle and unchained copy of the guest query struct.
    Some(unsafe { (table.query)(&mut *raw_ctx, local_buf.as_mut_ptr().cast()) })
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

        let mut bracketed: Vec<(usize, u32, u32)> = Vec::new();
        for idx in 0..7 {
            if !guest_ptrs[idx].is_null()
                && crate::resource::host_side(guest_ptrs[idx]).is_some()
                && (src.surfaces[idx].state & required_state(idx)) == 0
            {
                let before = ffx_state_to_d3d12_legacy(src.surfaces[idx].state);
                let during = ffx_state_to_d3d12_legacy(required_state(idx));
                bracketed.push((idx, before, during));
                crate::barriers::title_transition(
                    cmd_list,
                    guest_ptrs[idx] as usize,
                    u32::MAX,
                    before,
                    during,
                );
            }
        }

        let host_surfaces: Vec<_> = (0..7)
            .map(|idx| {
                if idx == SLOT_OUTPUT {
                    crate::dlss::output_resource(cmd_list, guest_ptrs[idx])
                } else {
                    crate::dlss::input_resource(cmd_list, guest_ptrs[idx])
                }
            })
            .collect();

        let missing: Vec<usize> = MANDATORY_INPUTS
            .into_iter()
            .chain([SLOT_OUTPUT])
            .filter(|&idx| host_surfaces[idx].is_none())
            .collect();

        let dispatch_rc = if missing.is_empty() {
            let mut patched = src;
            patched.header.next = std::ptr::null_mut();
            patched.cmd_list = cmd_list.d3d_list().as_raw();
            for (idx, dst_slot) in patched.surfaces.iter_mut().enumerate() {
                let effective_state = if bracketed.iter().any(|b| b.0 == idx) {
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

            if crate::diag_snapshot::is_recording() {
                crate::cardzones::own(cmd_list, crate::diag_snapshot::targets::ZONE_DIAG_READBACK);
                crate::diag_snapshot::targets::capture_upscaler_inputs(
                    cmd_list,
                    host_surfaces[0],
                    host_surfaces[1],
                );
            }

            crate::cardzones::own(cmd_list, "layer: upscaler (FSR)");
            let mut raw_ctx = handle.ctx.lock().unwrap_or_else(|p| p.into_inner());
            // SAFETY: open host command list, live host resources, and locked FFX context.
            Some(unsafe { (table.dispatch)(&mut *raw_ctx, &patched.header) })
        } else {
            STAT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            static WARNED_MISSING: atomic::AtomicBool = atomic::AtomicBool::new(false);
            if !WARNED_MISSING.swap(true, Ordering::Relaxed) {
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

        for &(idx, before, during) in &bracketed {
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
