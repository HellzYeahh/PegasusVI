//! Explicit XeSS-SR backend. The guest still owns the FFX query sequence,
//! render rectangle and output texture. Only successful SDK records are
//! advertised and handed to FG.
mod abi;
mod recovery;
mod worker;

use super::{FFX_FLAG_AUTO_EXPOSURE, FFX_FLAG_HDR, This, UpscalerContext, read_field};
use crate::{dlssfg::FgHandoff, ffx, host::HostList};
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};
use windows::Win32::Graphics::{Direct3D12 as d3d, Dxgi::Common as dxgi};
use windows::core::Interface;

static PROBE: OnceLock<Result<(), String>> = OnceLock::new();
static FAILED: AtomicBool = AtomicBool::new(false);
static EPOCH: AtomicU64 = AtomicU64::new(1);
static LAST_GOOD: AtomicU64 = AtomicU64::new(0);
static RECOVERED: AtomicU32 = AtomicU32::new(super::OWN);

pub(super) fn effective_backend() -> u32 {
    if active() {
        super::XESS
    } else {
        RECOVERED.load(Ordering::Acquire)
    }
}

pub(super) fn recovered_with(backend: u32) {
    RECOVERED.store(backend, Ordering::Release);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        let provider = if backend == super::OWN {
            "spatial copy"
        } else {
            super::backend_label(backend)
        };
        tracing::info!(provider, "XeSS SR fallback recorded");
    });
}

pub(super) fn probe(explicit: bool) -> Option<Result<String, String>> {
    let path = pegasus_core::runtime_exe_path()
        .ok()
        .and_then(|exe| abi::library_path(&exe));
    // Avoid following an optional redirected subdirectory even for the
    // cheap presence check. The loader independently validates both entries.
    let installed = path.as_ref().is_some_and(|p| {
        p.parent()
            .and_then(|dir| {
                dir.symlink_metadata()
                    .ok()
                    .map(|m| m.is_dir() && !abi::is_unsafe_reparse_point(dir, &m))
            })
            .unwrap_or(false)
            && p.symlink_metadata().is_ok()
    });
    if !explicit && !installed {
        super::missing(super::XESS, "missing xess/libxess.dll at startup");
        return None;
    }
    Some(
        PROBE
            .get_or_init(|| worker::start(path.ok_or("no absolute runner path")?))
            .clone()
            .map(|()| "SR 2.0.2 device probe passed".into()),
    )
}
pub(super) fn shutdown() {
    if PROBE.get().is_some_and(Result::is_ok) {
        FAILED.store(true, Ordering::Release);
        worker::shutdown();
    }
}
pub(super) fn available() -> bool {
    PROBE.get().is_some_and(Result::is_ok) && !FAILED.load(Ordering::Acquire)
}
pub(super) fn reset_history() {
    RECOVERED.store(super::OWN, Ordering::Release);
    EPOCH.fetch_add(1, Ordering::AcqRel);
}
pub(super) fn active() -> bool {
    available() && LAST_GOOD.load(Ordering::Acquire) == EPOCH.load(Ordering::Acquire)
}

#[derive(Default)]
pub(super) struct Context {
    current: Mutex<Option<worker::Current>>,
    pub(super) backup: OnceLock<crate::fsr::Context>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    render: [u32; 2],
    output: [u32; 2],
    flags: u32,
    format: i32,
    epoch: u64,
}
struct Frame {
    key: Key,
    color: d3d::ID3D12Resource,
    motion: d3d::ID3D12Resource,
    depth: d3d::ID3D12Resource,
    exposure: Option<d3d::ID3D12Resource>,
    out: d3d::ID3D12Resource,
    jitter: [f32; 2],
    velocity: [f32; 2],
    multiplier: f32,
    reset: bool,
}

// Native flag values checked independently against the Intel x64 enum probe.
// The title packet uses different bit positions.
const INVERTED: u32 = 2;
const EXPOSURE: u32 = 4;
const LDR: u32 = 64;
const AUTO_EXPOSURE: u32 = 256;

fn flags(hdr: bool, reversed: bool, auto: bool, texture: bool) -> u32 {
    let depth = if reversed { INVERTED } else { 0 };
    depth
        | if !hdr {
            LDR
        } else if auto || !texture {
            AUTO_EXPOSURE
        } else {
            EXPOSURE
        }
}

fn exposure_multiplier(hdr: bool, pre: f32) -> Result<f32, String> {
    if !hdr {
        return Ok(1.0);
    }
    if !pre.is_finite() || pre <= 0.0 || !pre.recip().is_finite() {
        return Err("invalid HDR pre-exposure".into());
    }
    Ok(pre.recip())
}

fn valid_rect(render: [u32; 2], output: [u32; 2]) -> bool {
    if !(0..2).all(|i| render[i] > 0 && render[i] <= output[i] && output[i] <= 16384) {
        return false;
    }
    // Allow the title's independent axis rounding on the 16px grid.
    let [w, h] = render;
    let [ow, oh] = output;
    (w * oh).abs_diff(h * ow) <= 16 * (ow + oh)
}

fn shape(
    res: &d3d::ID3D12Resource,
    required: [u32; 2],
) -> Result<d3d::D3D12_RESOURCE_DESC, String> {
    // SAFETY: caller holds the host object for the duration of the record.
    let d = unsafe { res.GetDesc() };
    if d.Dimension != d3d::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.SampleDesc.Count != 1
        || d.DepthOrArraySize != 1
        || d.Width < u64::from(required[0])
        || d.Height < required[1]
    {
        return Err("incompatible XeSS SR texture dimensions".into());
    }
    Ok(d)
}

const _: () = {
    assert!(std::mem::size_of::<ffx::FfxResource>() == 48);
    assert!(std::mem::offset_of!(ffx::FfxResource, state) == 40);
};

fn surface(desc: *const u8, slot: usize) -> ffx::FfxResource {
    read_field(desc, 0x18 + slot * std::mem::size_of::<ffx::FfxResource>())
}

// Title textures use enhanced barriers. Host-owned textures are already
// moved by HostList::uses. Reverse exactly the transitions we recorded.
pub(super) struct Transitions<'a> {
    list: &'a HostList,
    changes: Vec<(usize, u32, u32, u32)>,
}
impl<'a> Transitions<'a> {
    fn new(list: &'a HostList) -> Self {
        Self {
            list,
            changes: Vec::new(),
        }
    }
    // A failed XeSS attempt has already restored the guest layouts, or
    // returned before touching them. Re-enter the bracket for NGX only
    // on that recovery path. FSR handles its own descriptor transitions.
    pub(super) fn for_recovery(
        list: &'a HostList,
        desc: *const u8,
    ) -> Result<(Self, d3d::ID3D12Resource), String> {
        let mut states = Self::new(list);
        let depth = states.depth_input(surface(desc, 1))?;
        for slot in [0, 2, 3] {
            let res = surface(desc, slot);
            if slot != 3 || !res.resource.is_null() {
                states.require(res, ffx::STATE_COMPUTE_READ)?;
            }
        }
        states.require(surface(desc, 6), ffx::STATE_UNORDERED_ACCESS)?;
        Ok((states, depth.texture.clone()))
    }

    fn depth_input(
        &mut self,
        res: ffx::FfxResource,
    ) -> Result<std::sync::Arc<crate::resource::HostTexture>, String> {
        let guest = res.resource as This;
        // Resolve aliases first. Check and move only the texture actually
        // bound to the SDK. Host-owned resources use HostList::uses.
        if guest.is_null() {
            return Err("missing XeSS SR depth".into());
        }
        super::resolve_input_alias(self.list, guest);
        let host = crate::resource::host_copy(guest).ok_or("unmapped XeSS SR depth")?;
        if host.resting_state().is_none() {
            let local = self.list.layout_zero_local(&host);
            let twin =
                res.state == ffx::STATE_UNORDERED_ACCESS && crate::resource::uses_depth_twin(guest);
            let change = depth_transition(res.state, local, self.list.is_compute_type(), twin)?;
            if let Some((from, to)) = change {
                self.transition(guest, 0, from, to);
            }
            trace_depth(self.list, &host, res.state, local, change);
        }
        // Register the use after the barrier, on the exact object we bind.
        self.list.uses(guest, &host, 0x40);
        self.list.keep(&host.texture);
        Ok(host)
    }

    fn transition(&mut self, guest: This, subresource: u32, from: u32, to: u32) {
        crate::barriers::title_transition(self.list, guest as usize, subresource, from, to);
        self.changes.push((guest as usize, subresource, from, to));
    }

    fn require(&mut self, res: ffx::FfxResource, needed: u32) -> Result<This, String> {
        let guest = res.resource as This;
        if guest.is_null() {
            return Err("missing XeSS SR surface".into());
        }
        let (tex, _) = crate::resource::host_side(guest).ok_or("unmapped XeSS SR surface")?;
        if tex.resting_state().is_none()
            && let Some((from, to)) = transition_states(res.state, needed)?
        {
            self.transition(guest, u32::MAX, from, to);
        }
        Ok(guest)
    }
    fn input(&mut self, res: ffx::FfxResource) -> Result<d3d::ID3D12Resource, String> {
        let guest = self.require(res, ffx::STATE_COMPUTE_READ)?;
        let tex = super::input_resource(self.list, guest).ok_or("missing XeSS SR input")?;
        self.list.keep(tex);
        Ok(tex.clone())
    }
}
impl Drop for Transitions<'_> {
    fn drop(&mut self) {
        for &(ptr, subresource, from, to) in self.changes.iter().rev() {
            crate::barriers::title_transition(self.list, ptr, subresource, to, from);
        }
    }
}

// Shader reads map to GENERIC_READ. Both XeSS and its NGX recovery
// must keep depth and motion copy-readable until FG finishes recording.
pub(super) fn snapshot_before_restore<T>(states: T, snapshot: impl FnOnce()) {
    snapshot();
    drop(states);
}

// The SDK and FG both consume mip 0, slice 0, depth plane 0. A title
// predecessor can still be waiting for submission while this list records.
// Only an entry on this list can supersede the FFX entry-state contract.
fn depth_transition(
    declared: u32,
    local: Option<u32>,
    compute: bool,
    twin: bool,
) -> Result<Option<(u32, u32)>, String> {
    let Some(layout) = local else {
        return transition_states(declared, ffx::STATE_COMPUTE_READ);
    };
    let at = d3d::D3D12_BARRIER_LAYOUT(layout as i32);
    match at {
        d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE if !compute => Ok(Some((0x10, 0x40))),
        d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ if !compute => Ok(Some((0x20, 0x40))),
        d3d::D3D12_BARRIER_LAYOUT_COMMON if twin && declared == ffx::STATE_UNORDERED_ACCESS => {
            // Depth UAVs backed by a colour twin use COMMON. Keep the
            // title translator's twin synchronization on that path.
            transition_states(declared, ffx::STATE_COMPUTE_READ)
        }
        d3d::D3D12_BARRIER_LAYOUT_COMMON
        | d3d::D3D12_BARRIER_LAYOUT_GENERIC_READ
        | d3d::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        | d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON
        | d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ
        | d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        | d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON
        | d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ
        | d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE => Ok(None),
        d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
        | d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ => {
            Err("graphics depth layout on compute list".into())
        }
        _ => {
            let from = legacy_state(declared)?;
            if crate::barriers::state_layout(from) != layout {
                return Err(format!(
                    "conflicting XeSS depth layout {layout}, FFX {declared:#x}"
                ));
            }
            Ok(Some((from, 0x40)))
        }
    }
}

// Layouts that permit simultaneous non-pixel shader and copy reads.
fn depth_copyable(layout: Option<u32>, compute: bool) -> bool {
    let Some(layout) = layout else { return false };
    match d3d::D3D12_BARRIER_LAYOUT(layout as i32) {
        d3d::D3D12_BARRIER_LAYOUT_COMMON | d3d::D3D12_BARRIER_LAYOUT_GENERIC_READ => true,
        d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON
        | d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ => !compute,
        d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON
        | d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ => compute,
        _ => false,
    }
}

// Submitted layouts cannot establish a corrective barrier's before-state
// while a title predecessor is still being recorded.
fn trace_depth(
    list: &HostList,
    texture: &std::sync::Arc<crate::resource::HostTexture>,
    declared: u32,
    local: Option<u32>,
    change: Option<(u32, u32)>,
) {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    if !*DEBUG.get_or_init(|| pegasus_core::env::var_os("PEGASUS_D3D12_DEBUG").is_some()) {
        return;
    }
    static SEEN: AtomicU32 = AtomicU32::new(0);
    static LOCAL_WRITES: AtomicU32 = AtomicU32::new(0);
    static SUBMITTED_WRITES: AtomicU32 = AtomicU32::new(0);
    if SEEN.load(Ordering::Relaxed) >= 1080 {
        return;
    }
    let seen = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    let submitted = texture.barrier_ranges().first().map(|&(_, at)| at);
    let write = Some(d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32);
    let first = if local == write {
        LOCAL_WRITES.fetch_add(1, Ordering::Relaxed) == 0
    } else if local.is_none() && submitted == write {
        SUBMITTED_WRITES.fetch_add(1, Ordering::Relaxed) == 0
    } else {
        false
    };
    if first || (seen <= 1080 && seen.is_multiple_of(180)) {
        tracing::info!(seen, declared, ?local, ?submitted, ?change,
            after = ?list.layout_zero_local(texture),
            local_writes = LOCAL_WRITES.load(Ordering::Relaxed),
            submitted_only_writes = SUBMITTED_WRITES.load(Ordering::Relaxed),
            "XeSS SR depth plane 0");
    }
}

fn transition_states(current: u32, needed: u32) -> Result<Option<(u32, u32)>, String> {
    if current & needed != 0 {
        return Ok(None);
    }
    Ok(Some((legacy_state(current)?, legacy_state(needed)?)))
}

fn legacy_state(bits: u32) -> Result<u32, String> {
    // Same guest resource-state vocabulary as fsr::ffx_state_to_d3d12_legacy.
    if bits & !0x37f != 0 {
        return Err(format!("unknown FFX input state {bits:#x}"));
    }
    Ok([
        (2, 8),
        (4, 64),
        (8, 128),
        (16, 2048),
        (32, 1024),
        (64, 512),
        (256, 4),
        (512, 16),
    ]
    .into_iter()
    .fold(
        0,
        |v, (mask, state)| if bits & mask != 0 { v | state } else { v },
    ))
}

impl Context {
    pub(super) fn dispatch(
        &self,
        ctx: &UpscalerContext,
        desc: *const u8,
        title: This,
        mut packet: FgHandoff,
        pre: f32,
        dispatch_flags: u32,
    ) -> bool {
        if !available() {
            return false;
        }
        let mut recorded = None;
        crate::list::with_state(title, |list, draw| {
            recorded = Some((|| -> Result<(), String> {
                let epoch = EPOCH.load(Ordering::Acquire);
                if packet.vectors_at_output || packet.vectors_jittered {
                    return Err("XeSS SR needs low-resolution non-jittered motion vectors".into());
                }
                if dispatch_flags != 0
                    || !valid_rect(packet.render, packet.upscale)
                    || !packet
                        .jitter
                        .into_iter()
                        .all(|x| x.is_finite() && x.abs() <= 0.5)
                    || !packet
                        .vectors_scale
                        .into_iter()
                        .all(|x| x.is_finite() && x != 0.0)
                {
                    return Err("unsupported XeSS SR rectangle, flags or motion metadata".into());
                }
                let hdr = ctx.create_flags & FFX_FLAG_HDR != 0;
                let exp = surface(desc, 3);
                let flags = flags(
                    hdr,
                    packet.depth_inverted,
                    ctx.create_flags & FFX_FLAG_AUTO_EXPOSURE != 0,
                    !exp.resource.is_null(),
                );
                let mut states = Transitions::new(list);
                let color = states.input(surface(desc, 0))?;
                let depth_host = states.depth_input(surface(desc, 1))?;
                let depth = depth_host.texture.clone();
                let motion = states.input(surface(desc, 2))?;
                let guest = states.require(surface(desc, 6), ffx::STATE_UNORDERED_ACCESS)?;
                let out = super::output_resource(list, guest).ok_or("missing XeSS SR output")?;
                list.keep(out);
                let in_desc = shape(&color, packet.render)?;
                let out_desc = shape(out, packet.upscale)?;
                let mv = shape(&motion, packet.render)?;
                shape(&depth, packet.render)?;
                if !matches!(
                    mv.Format,
                    dxgi::DXGI_FORMAT_R16G16_FLOAT | dxgi::DXGI_FORMAT_R16G16_TYPELESS
                ) || in_desc.Format != out_desc.Format
                    || !matches!(
                        in_desc.Format,
                        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
                            | dxgi::DXGI_FORMAT_R11G11B10_FLOAT
                            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
                            | dxgi::DXGI_FORMAT_R10G10B10A2_UNORM
                    )
                    || !out_desc
                        .Flags
                        .contains(d3d::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                    || [&color, &depth, &motion].contains(&out)
                {
                    return Err(format!(
                        "unsupported XeSS SR formats color={} motion={} output={}",
                        in_desc.Format.0, mv.Format.0, out_desc.Format.0
                    ));
                }
                let exposure = if flags & EXPOSURE != 0 {
                    let tex = states.input(exp)?;
                    let d = shape(&tex, [1, 1])?;
                    if d.Width != 1
                        || d.Height != 1
                        || !matches!(
                            d.Format,
                            dxgi::DXGI_FORMAT_R32_FLOAT | dxgi::DXGI_FORMAT_R16_FLOAT
                        )
                    {
                        return Err("XeSS SR needs a 1x1 exposure scale".into());
                    }
                    Some(tex)
                } else {
                    None
                };
                let key = Key {
                    render: packet.render,
                    output: packet.upscale,
                    flags,
                    format: out_desc.Format.0,
                    epoch,
                };
                if crate::diag_snapshot::is_recording() {
                    crate::cardzones::own(list, crate::diag_snapshot::targets::ZONE_DIAG_READBACK);
                    // The optional F10 copy needs copy access as well as SRV.
                    // The FFX read contract alone does not prove both.
                    let copy_depth = match depth_host.resting_state() {
                        Some(rest) => rest & 0x840 == 0x840,
                        None => depth_copyable(
                            list.layout_zero_now(&depth_host),
                            list.is_compute_type(),
                        ),
                    };
                    crate::diag_snapshot::targets::capture_upscaler_inputs(
                        list,
                        Some(&color),
                        copy_depth.then_some(&depth),
                    );
                }
                if crate::sentinel::is_enabled() {
                    crate::sentinel::tap_pre_upscale_color(list, Some(&color));
                }
                packet.reset |= LAST_GOOD.load(Ordering::Acquire) != epoch;
                let frame = Frame {
                    key,
                    color,
                    motion,
                    depth,
                    exposure,
                    out: out.clone(),
                    velocity: packet.vectors_scale,
                    jitter: packet.jitter,
                    multiplier: exposure_multiplier(hdr, pre)?,
                    reset: packet.reset,
                };
                crate::cardzones::own(list, "layer: upscaler (XeSS)");
                let rc = worker::record(&self.current, list, frame);
                draw.after_foreign(list);
                if rc.is_err() {
                    // A rejected Execute can already have recorded writes.
                    // Order them before a fallback writes this same UAV.
                    let barrier =
                        crate::barriers::uav_texture_barrier(out, [0; 6], list.is_compute_type());
                    crate::barriers::record_textures_v7(list.d3d_list_v7(), &[barrier]);
                }
                packet.reset |= rc?;
                LAST_GOOD.store(epoch, Ordering::Release);
                super::publish_camera_frame_from_dispatch(
                    packet.render,
                    packet.upscale,
                    packet.planes,
                    packet.fov,
                    packet.jitter,
                    packet.depth_inverted,
                    None,
                );
                if out_desc.Width == u64::from(packet.upscale[0])
                    && out_desc.Height == packet.upscale[1]
                {
                    crate::sharpen::record(list, draw, out.as_raw(), hdr);
                }
                snapshot_before_restore(states, || crate::dlssfg::dispatched(list, title, &packet));
                Ok(())
            })());
        });
        if let Err(why) = recorded.unwrap_or_else(|| Err("missing XeSS SR command list".into())) {
            if !FAILED.swap(true, Ordering::AcqRel) {
                super::missing(super::XESS, &why);
                super::update_reset_dirty();
                tracing::warn!(%why, "XeSS SR failed, recovering this frame and requesting native reset");
            }
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_and_explicit_selection_are_distinct() {
        use super::super::{BACKEND_AUTO, DLSS, FSR, OWN, XESS, resolve_backend};
        for (ready, expected) in [
            (vec![DLSS, FSR, XESS], DLSS),
            (vec![FSR, XESS], FSR),
            (vec![XESS], OWN),
            (vec![], OWN),
        ] {
            assert_eq!(
                resolve_backend(BACKEND_AUTO, |v| ready.contains(&v)),
                expected
            );
            assert_eq!(resolve_backend(OWN, |v| ready.contains(&v)), OWN);
        }
        assert_eq!(resolve_backend(XESS, |v| v == DLSS), OWN);
        assert_eq!(resolve_backend(XESS, |_| true), 3);
        assert_eq!(resolve_backend(99, |_| true), OWN);
    }
    #[test]
    fn exposure_and_depth_bits_do_not_alias_guest_flags() {
        assert_eq!(flags(true, true, false, true), 6);
        assert_eq!(flags(true, false, false, false), 256);
        assert_eq!(flags(true, true, true, true), 258);
        assert_eq!(flags(false, true, true, true), 66);
        assert_eq!(exposure_multiplier(true, 4.0).unwrap(), 0.25);
        assert_eq!(exposure_multiplier(false, 0.0).unwrap(), 1.0);
        assert!(exposure_multiplier(true, f32::NAN).is_err());
        assert!(exposure_multiplier(true, 0.0).is_err());
    }
    #[test]
    fn snapshot_precedes_guard_drop_even_for_recovery() {
        use std::cell::Cell;
        struct Restore<'a>(&'a Cell<bool>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }
        let restored = Cell::new(false);
        snapshot_before_restore(Restore(&restored), || assert!(!restored.get()));
        assert!(restored.replace(false));
        snapshot_before_restore(Some(Restore(&restored)), || assert!(!restored.get()));
        assert!(restored.get());
    }
    #[test]
    fn depth_uses_only_the_current_list_to_override_the_contract() {
        let read = ffx::STATE_COMPUTE_READ;
        let write = d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        let generic = d3d::D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32;
        // No local barrier: even a stale submitted DSV write cannot
        // supply an invented before-layout. Preserve the descriptor.
        assert_eq!(depth_transition(read, None, false, false).unwrap(), None);
        assert_eq!(
            depth_transition(512, None, false, false).unwrap(),
            Some((0x10, 0x40))
        );
        // The same FFX read now conflicts with an actual local write.
        assert_eq!(
            depth_transition(read, Some(write), false, false).unwrap(),
            Some((0x10, 0x40))
        );
        assert_eq!(
            depth_transition(512, Some(generic), false, false).unwrap(),
            None
        );
        assert!(depth_transition(read, Some(write), true, false).is_err());
        assert!(depth_transition(read, Some(u32::MAX), false, false).is_err());
    }

    #[test]
    fn diagnostic_depth_needs_both_read_accesses() {
        assert!(!depth_copyable(None, false));
        assert!(!depth_copyable(
            Some(d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32),
            false
        ));
        assert!(!depth_copyable(
            Some(d3d::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32),
            false
        ));
        assert!(depth_copyable(
            Some(d3d::D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32),
            false
        ));
        let direct = Some(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ.0 as u32);
        assert!(depth_copyable(direct, false));
        assert!(!depth_copyable(direct, true));
    }

    #[test]
    fn depth_preserves_twin_synchronization_and_read_only_dsv() {
        let common = Some(d3d::D3D12_BARRIER_LAYOUT_COMMON.0 as u32);
        let read_only = Some(d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ.0 as u32);
        assert_eq!(
            depth_transition(ffx::STATE_UNORDERED_ACCESS, common, false, true).unwrap(),
            Some((8, 0x40))
        );
        assert_eq!(
            depth_transition(ffx::STATE_COMPUTE_READ, read_only, false, false).unwrap(),
            Some((0x20, 0x40))
        );
    }

    #[test]
    fn snapshot_inputs_use_shader_read_until_restoration() {
        let read = ffx::STATE_COMPUTE_READ;
        // Native state pairs are also used in reverse on bracket exit.
        assert_eq!(transition_states(2, read).unwrap(), Some((0x08, 0x40)));
        assert_eq!(transition_states(512, read).unwrap(), Some((0x10, 0x40)));
        assert_eq!(transition_states(0x0c, read).unwrap(), None);
        assert!(transition_states(0x8000, read).is_err());
    }
    #[test]
    fn effective_rect_and_states() {
        assert!(valid_rect([1920, 1088], [2560, 1440]));
        assert!(!valid_rect([0, 1], [2560, 1440]));
        assert!(!valid_rect([1280, 720], [1920, 1200]));
        assert_eq!(legacy_state(0xc).unwrap(), 0xc0);
        assert_eq!(legacy_state(2).unwrap(), 8);
        assert!(legacy_state(0x8000).is_err());
    }
}
