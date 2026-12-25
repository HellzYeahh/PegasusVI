//! XeSS-FG owns a DXGI proxy. It never enters the DLSS/FSR interpolation pacer.
//! Only the presenter lock may create, drive or destroy a proxy. No DLL calls
//! on guest command lists: snapshot at dispatch, tag after ordered submission.

mod abi;
pub(crate) mod latency;
pub(super) mod summary;

use super::*;
use std::ptr::{null, null_mut};
use windows::Win32::Foundation::HWND;
use windows::core::HRESULT;

pub(super) static GENERATED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
pub(super) static FAILS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static POOL: Mutex<Vec<Arc<SavedInputSurfaces>>> = Mutex::new(Vec::new());
static SHUTDOWN: atomic::AtomicBool = atomic::AtomicBool::new(false);
// All transitions are serialized by Host::presenter. A failed destroy
// retains the native HWND, device users, XeLL and both DLL references.
struct BlockedOwner {
    _fg: usize,
    may_own_window: bool,
    _ll: Arc<latency::Latency>,
}
static BLOCKED_OWNER: Mutex<Option<BlockedOwner>> = Mutex::new(None);
// Failed probes or warm-up never acquired an HWND. Quarantine their
// context, but allow the stock chain to continue or be recreated.
pub(crate) fn retirement_blocked() -> bool {
    lock_unpoison(&BLOCKED_OWNER)
        .as_ref()
        .is_some_and(|owner| owner.may_own_window)
}
fn quarantined() -> bool {
    lock_unpoison(&BLOCKED_OWNER).is_some()
}

struct Warm {
    ctx: Context,
    key: Key,
    frames: u32,
    gaps: u8,
}
static WARM: Mutex<Option<Warm>> = Mutex::new(None);
pub(crate) fn warm_key() -> Option<Key> {
    lock_unpoison(&WARM).as_ref().map(|w| w.key)
}

/// Called only under the submission lock after all queue tails are idle.
pub(crate) fn change_warm(host: &Host, key: Option<Key>) -> Result<(), String> {
    let old = lock_unpoison(&WARM).take();
    drop(old);
    if quarantined() {
        return Err("XeSS-FG retirement blocked, restart required".into());
    }
    let Some(key) = key else { return Ok(()) };
    let mut ctx = Context::create(host)?;
    Arc::get_mut(&mut ctx.ll)
        .ok_or("XeLL already published")?
        .configure(key.interval_us)?;
    ctx.ll.install();
    ctx.installed = true;
    *lock_unpoison(&WARM) = Some(Warm {
        ctx,
        key,
        frames: 0,
        gaps: 0,
    });
    Ok(())
}

fn retain_owner(ctx: &Context, reason: String) {
    *lock_unpoison(&BLOCKED_OWNER) = Some(BlockedOwner {
        _fg: ctx.fg as usize,
        may_own_window: ctx.may_own_window,
        _ll: ctx.ll.clone(),
    });
    fail(reason);
}

pub(super) fn requested() -> bool {
    REQ_GEN.load(Ordering::Relaxed) == XESS
        && requested_count() > 0
        && !SHUTDOWN.load(Ordering::Acquire)
}

static BLOCKED: atomic::AtomicU8 = atomic::AtomicU8::new(0);

pub(super) fn blocked() -> Option<&'static str> {
    match BLOCKED.load(Ordering::Relaxed) {
        1 => Some("XeSS-FG: unsupported swap format"),
        2 => Some("XeSS-FG: incompatible depth, motion or output"),
        3 => Some("XeSS-FG: no matching camera"),
        _ => None,
    }
}

fn warning(op: &str, rc: i32) {
    static FIRST: Once = Once::new();
    FIRST.call_once(|| tracing::warn!(provider = "XeSS", op, rc, "XeSS-FG first warning"));
}

fn check(op: &str, rc: i32) -> Result<(), String> {
    if rc < 0 {
        return Err(format!("{op} failed ({rc})"));
    }
    if rc > 0 {
        warning(op, rc);
    }
    Ok(())
}

fn publish(extra: u32) {
    LIVE_COUNT.store(extra, Ordering::Relaxed);
    LIVE_GEN.store(if extra == 0 { 0 } else { XESS }, Ordering::Relaxed);
}

pub(crate) fn fail(reason: String) {
    FAILS.fetch_add(1, Ordering::Relaxed);
    if active_provider() == Some(FgProvider::Xess) {
        publish(0);
    }
    disable_provider(FgProvider::Xess, reason);
}

pub(crate) fn shutdown() {
    lock_unpoison(&POOL).clear();
    SHUTDOWN.store(true, Ordering::Release);
}

pub(crate) fn release() {
    publish(0);
    clear_cached_inputs();
    lock_unpoison(&POOL).clear();
}

// A title list, a pending submission and the proxy's post-Present fence each
// pin an Arc. Never let another recording overwrite a pending compute copy.
pub(super) fn acquire(
    descs: [d3d12::D3D12_RESOURCE_DESC; 2],
    signature: InputSignature,
) -> Option<Arc<SavedInputSurfaces>> {
    let mut pool = lock_unpoison(&POOL);
    pool.retain(|item| Arc::strong_count(item) > 1 || item.signature == signature);
    if let Some(item) = pool
        .iter()
        .find(|item| item.signature == signature && Arc::strong_count(item) == 1)
    {
        return Some(item.clone());
    }
    if pool.len() >= 12 {
        return None;
    }
    let pair = allocate_pair(descs, signature)?;
    pool.push(pair.clone());
    Some(pair)
}

struct Context {
    fg: abi::Ptr,
    ll: Arc<latency::Latency>,
    cap: u32,
    installed: bool,
    may_own_window: bool,
}

// SAFETY: Presenter is serialized. The only shared part, XeLL, is independently pinned.
unsafe impl Send for Context {}

impl Context {
    fn create(host: &Host) -> Result<Self, String> {
        if quarantined() {
            return Err("previous proxy still in use".into());
        }
        let device = host.device.as_raw();
        let ll = Arc::new(latency::Latency::create(abi::Api::load()?, device)?);
        let mut ctx = Self {
            fg: null_mut(),
            ll,
            cap: 0,
            installed: false,
            may_own_window: false,
        };
        let mut properties = abi::Properties::default();
        // SAFETY: live device, typed out pointers, both contexts have rollback owners.
        unsafe {
            let api = &ctx.ll.api;
            check("XeSS-FG create", (api.create)(device, &mut ctx.fg))?;
            if ctx.fg.is_null() {
                return Err("XeSS-FG returned no context".into());
            }
            check("XeSS-FG XeLL link", (api.latency)(ctx.fg, ctx.ll.handle))?;
            check(
                "XeSS-FG capabilities",
                (api.properties)(ctx.fg, &mut properties),
            )?;
        }
        ctx.cap = properties.max_extra.min(MAX_GENERATED_FRAMES);
        if ctx.cap == 0 {
            return Err("no supported interpolations".into());
        }
        Ok(ctx)
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if self.installed {
            self.ll.detach();
            // Sleep runs without the publication lock. Finish any callbacks
            // that already acquired the old session before unlinking XeLL.
            let deadline = Instant::now() + Duration::from_secs(2);
            while Arc::strong_count(&self.ll) > 1 {
                if Instant::now() >= deadline {
                    retain_owner(
                        self,
                        "XeLL callback drain timed out, restart required".into(),
                    );
                    return;
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        }
        if !self.fg.is_null() {
            // SAFETY: the presenter releases proxy references first. XeLL and
            // the DLLs remain owned while Destroy releases the native chain.
            let rc = unsafe { (self.ll.api.destroy)(self.fg) };
            if rc < 0 {
                retain_owner(self, format!("XeSS-FG destroy ({rc}), restart required"));
            }
        }
    }
}

pub(super) fn probe() -> Result<u32, String> {
    probe_device().inspect_err(|reason| {
        tracing::warn!(
            provider = "XeSS",
            reason,
            "XeSS-FG probe failed, generation disabled"
        );
    })
}

fn probe_device() -> Result<u32, String> {
    if CAMERA_READER.get().is_none() {
        return Err(ERR_NO_CAMERA.into());
    }
    let host = host::host().ok_or("D3D12 device unavailable")?;
    host.probe_xess_fg()
}

/// The caller excludes submissions and has drained all four GPU queues.
pub(crate) fn probe_idle(host: &Host) -> Result<u32, String> {
    let ctx = Context::create(host)?;
    let cap = ctx.cap;
    drop(ctx);
    if quarantined() {
        return Err("XeSS-FG probe cleanup failed".into());
    }
    Ok(cap)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    flags: u32,
    interval_us: u32,
}

fn interval_us(fps: u32, extra: u32) -> u32 {
    // The title setting caps *native* frames. XeLL's cap includes generated frames.
    let rate = u64::from(fps) * (1 + u64::from(extra));
    (1_000_000 + rate / 2)
        .checked_div(rate)
        .map_or(0, |us| us.max(1) as u32)
}

fn supported(format: dxgi::DXGI_FORMAT) -> bool {
    matches!(
        format,
        dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
            | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM
            | dxgi::DXGI_FORMAT_R10G10B10A2_UNORM
    )
}

fn valid_input(input: &FrameInputs, dims: [u32; 2]) -> bool {
    let size = input.mv_dims;
    input.xess
        && input.output_dims == dims
        && !size.contains(&0)
        && (if input.mv_at_output {
            size == dims
        } else {
            size == input.render_dims
        })
        && input
            .surfaces
            .signature
            .iter()
            .all(|&(w, h, ..)| w >= size[0] as u64 && h >= size[1])
        && input.jitter_px.iter().all(|j| (-0.5..=0.5).contains(j))
        && input.mv_scale.iter().all(|s| s.is_finite() && *s != 0.0)
}

// A missing packet is not a configuration change. Keep the native XeLL
// owner through short gaps, without retaining a texture or a submission ID.
fn bridge_gap(gaps: &mut u8, same_interval: bool) -> bool {
    if !same_interval || *gaps >= 8 {
        return false;
    }
    *gaps += 1;
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bypass {
    Readback,
    Menu,
    Geometry,
    Movie,
    Disabled,
    Missing,
    Invalid,
    Camera,
    NoId,
    WrongId,
}

pub(crate) struct Frame {
    pub key: Option<Key>,
    pub target: (FgProvider, u32),
    input: Result<(Arc<FrameInputs>, CameraTransform), Bypass>,
    pub(crate) id: Option<u32>,
}

impl Frame {
    pub fn prepare(previous: Option<Key>, dims: [u32; 2], format: dxgi::DXGI_FORMAT) -> Self {
        let target = resolve_target();
        let mut frame = Self {
            key: None,
            target,
            id: None,
            input: Err(Bypass::Missing),
        };
        if target.0 != FgProvider::Xess {
            return frame;
        }
        // A live provider switch must retire every reference in the old pacer
        // before a proxy can own this HWND, even if the requested probe failed.
        if active_provider().is_some_and(|p| p != FgProvider::Xess) {
            let (mut guard, _) = super::drain_pacer_under_lock(lock_unpoison(&SESSION_LOCK));
            if let Some(session) = guard.as_mut() {
                session.drain_gpu();
                // A timed-out legacy fence still owns its lists and back buffers.
                // Keep them pinned and retry retirement on the next native frame.
                let still_busy = session.pacer_active
                    || unsafe { session.eval_fence.GetCompletedValue() } < session.eval_seq
                    || unsafe { session.present_fence.GetCompletedValue() } < session.present_seq;
                if still_busy {
                    fail("legacy FG queue drain timed out".into());
                    return frame;
                }
            }
            *guard = None;
            drop(guard);
            *lock_unpoison(&INPUT_CACHE) = None;
            crate::reflex::set_fg_active(false);
            publish(0);
        }
        // Live probes run after the legacy pacer has relinquished its queue.
        if requested() && dlss::on() {
            CAPABILITIES[FgProvider::Xess.slot()].get_or_init(probe);
            frame.target.1 = provider_limit(FgProvider::Xess)
                .unwrap_or(0)
                .min(requested_count());
        }
        let ready = lock_unpoison(&READY_INPUTS).take();
        if frame.target.1 == 0 || !dlss::on() || SHUTDOWN.load(Ordering::Acquire) {
            return frame;
        }
        // Splash screens may temporarily use a different format. Keep the
        // explicit request and only create a proxy for a matching scene.
        if !supported(format) {
            BLOCKED.store(1, Ordering::Relaxed);
            if ready.is_some() {
                warning("unsupported swap format", format.0);
            }
            return frame;
        }
        frame.id = latency::eligible_id();
        frame.key = previous;
        let Some(input) = ready else {
            STAT_NO_INPUT.fetch_add(1, Ordering::Relaxed);
            if previous.is_none()
                && latency::active()
                && let Some(warm) = lock_unpoison(&WARM).as_mut()
            {
                let interval = interval_us(crate::frame::target_fps(), frame.target.1);
                if bridge_gap(&mut warm.gaps, interval == warm.key.interval_us) {
                    // choose_chain removes the key before DXGI selection.
                    frame.key = Some(warm.key);
                }
            }
            return frame;
        };
        if !valid_input(&input, dims) {
            frame.input = Err(Bypass::Invalid);
            BLOCKED.store(2, Ordering::Relaxed);
            static MISMATCH: Once = Once::new();
            MISMATCH.call_once(||tracing::warn!(render=?input.render_dims,output=?input.output_dims,
                swap=?dims,motion=?input.mv_dims,resources=?input.surfaces.signature,
                jitter=?input.jitter_px,scale=?input.mv_scale,"XeSS-FG input mismatch, presenting native"));
            STAT_NO_INPUT.fetch_add(1, Ordering::Relaxed);
            return frame;
        }
        let Some(cam) = input
            .cam_snapshot
            .as_ref()
            .and_then(|c| CameraTransform::from_inputs(c, &input))
        else {
            frame.input = Err(Bypass::Camera);
            BLOCKED.store(3, Ordering::Relaxed);
            static NO_CAMERA: Once = Once::new();
            NO_CAMERA
                .call_once(|| tracing::warn!("XeSS-FG missing matching camera, presenting native"));
            STAT_NO_CAM.fetch_add(1, Ordering::Relaxed);
            return frame;
        };
        BLOCKED.store(0, Ordering::Relaxed);
        frame.key = Some(Key {
            flags: u32::from(input.inv_depth)
                | (u32::from(input.mv_at_output) << 2)
                | (u32::from(input.mv_jittered) << 4),
            interval_us: interval_us(crate::frame::target_fps(), frame.target.1),
        });
        frame.input = Ok((input, cam));
        frame
    }

    /// Never carry an old frame ID through a proxy or latency owner change.
    pub fn choose_chain(&mut self, previous: Option<Key>, new_latency: bool) {
        if new_latency {
            // This submission predates the new owner. It cannot qualify
            // for takeover and is not a missed XeLL handoff.
            self.id = None;
            self.key = None;
            return;
        }
        if previous.is_some() {
            if self.key != previous || self.id.is_none() {
                summary::retired(self.key == previous && self.id.is_none());
                self.key = None;
            }
            return;
        }
        let Some(key) = self.key else { return };
        let mut warm = lock_unpoison(&WARM);
        if let Some(w) = warm.as_mut()
            && w.key == key
        {
            let Ok((input, _)) = &self.input else {
                self.key = None;
                return;
            };
            w.gaps = 0;
            if matched_id(self.id, input.submit_id) {
                return;
            }
            w.frames += 1;
            if w.frames >= CONSECUTIVE_BYPASS_WARN_THRESHOLD {
                fail("XeLL handoff missing, restart required".into());
            }
        }
        self.key = None;
    }

    pub fn compute_input(&self) -> bool {
        self.input
            .as_ref()
            .is_ok_and(|(input, _)| input.producer == crate::queues::COMPUTE)
    }
}

fn accepted_id(result: i32) -> bool {
    result == 0
}

fn matched_id(real: Option<u32>, submitted: Option<u32>) -> bool {
    real.is_some() && real == submitted
}

pub(crate) struct Session {
    pub key: Key,
    ctx: Context,
    fence: d3d12::ID3D12Fence,
    serial: u64,
    pending: VecDeque<(u64, Arc<SavedInputSurfaces>)>,
    enabled: bool,
    count: u32,
    last: Option<Instant>,
}

impl Session {
    pub fn create(
        host: &Host,
        key: Key,
        hwnd: HWND,
        desc: &win_dxgi::DXGI_SWAP_CHAIN_DESC1,
        queue: &d3d12::ID3D12CommandQueue,
        factory: &win_dxgi::IDXGIFactory2,
    ) -> Result<(win_dxgi::IDXGISwapChain3, Self), String> {
        let warm = lock_unpoison(&WARM)
            .take()
            .ok_or("XeLL handoff unavailable")?;
        if warm.key != key {
            return Err("XeLL configuration changed".into());
        }
        let mut ctx = warm.ctx;
        let params = abi::Init {
            flags: key.flags,
            max_extra: ctx.cap,
            // Intel's default UI interpolation uses the final composed back buffer.
            ui_mode: 1,
            ..Default::default()
        };
        let mut applied = abi::Init::default();
        let mut raw = null_mut();
        // SAFETY: no outstanding swap chain for this HWND. The queue and
        // device outlive the presenter. No application swap pointer is consumed.
        let fence = unsafe {
            host.device
                .CreateFence::<d3d12::ID3D12Fence>(0, d3d12::D3D12_FENCE_FLAG_NONE)
        }
        .map_err(|e| format!("XeSS-FG fence: {e}"))?;
        // From the first initialization attempt, even partial failure may
        // leave the native chain owned by the context until Destroy succeeds.
        ctx.may_own_window = true;
        let api = &ctx.ll.api;
        // SAFETY: all pointers refer to live COM interfaces and checked Win64 layouts.
        unsafe {
            check(
                "XeSS-FG initialize",
                (api.init)(
                    ctx.fg,
                    hwnd.0,
                    desc,
                    null(),
                    queue.as_raw(),
                    factory.as_raw(),
                    &params,
                ),
            )?;
            check("XeSS-FG read init", (api.params)(ctx.fg, &mut applied))?;
            if applied.max_extra != ctx.cap || applied.flags != key.flags {
                return Err("XeSS-FG initialization parameters changed".into());
            }
            let rc = (api.proxy)(ctx.fg, &win_dxgi::IDXGISwapChain3::IID, &mut raw);
            if raw.is_null() {
                return Err(format!("XeSS-FG proxy unavailable ({rc})"));
            }
            let proxy = win_dxgi::IDXGISwapChain3::from_raw(raw);
            check("XeSS-FG proxy", rc)?;
            let count = ctx.cap;
            Ok((
                proxy,
                Self {
                    key,
                    ctx,
                    fence,
                    serial: 0,
                    pending: VecDeque::new(),
                    enabled: false,
                    count,
                    last: None,
                },
            ))
        }
    }

    fn set_enabled(&mut self, enabled: bool) -> Result<(), String> {
        if self.enabled != enabled {
            // Explicitly toggle only on a change. Disabling invalidates history.
            // SAFETY: serialized against presenter recreation, XeLL is enabled.
            check("XeSS-FG enable", unsafe {
                (self.ctx.ll.api.enable)(self.ctx.fg, u32::from(enabled))
            })?;
            self.enabled = enabled;
            self.last = None;
        }
        Ok(())
    }

    /// Unpublish the latency owner before releasing its proxy. A callback
    /// in progress keeps the entire Presenter intact until a later retry.
    pub fn ready_to_retire(&mut self) -> bool {
        if self.ctx.installed {
            self.ctx.ll.detach();
            self.ctx.installed = false;
        }
        let deadline = Instant::now() + Duration::from_millis(100);
        while Arc::strong_count(&self.ctx.ll) > 1 {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        true
    }

    pub fn reset(&mut self) -> Result<(), String> {
        publish(0);
        self.last = None;
        self.pending.clear(); // caller has waited for all queues
        self.set_enabled(false)
    }

    fn tag(
        &mut self,
        id: u32,
        count: u32,
        input: &FrameInputs,
        camera: &CameraTransform,
    ) -> Result<(), String> {
        if count == 0 || count > self.ctx.cap {
            return Err("XeSS-FG interpolation count outside device limit".into());
        }
        self.set_enabled(true)?;
        let fg = self.ctx.fg;
        let api = &self.ctx.ll.api;
        if count != self.count {
            // SAFETY: bounded by the initialized maximum, serialized by presenter.
            check("XeSS-FG count", unsafe { (api.count)(fg, count) })?;
            self.count = count;
            self.last = None;
        }
        let now = Instant::now();
        let reset = self.last.is_none() || input.reset_hist;
        let data = abi::Constants {
            view: mat4_to_f32(&camera.world_to_cam),
            projection: mat4_to_f32(&camera.cam_to_clip),
            jitter: input.jitter_px,
            scale: input.mv_scale,
            reset: u32::from(reset),
            frame_ms: self.last.map_or(0.0, |t| {
                clamp_xess_frame_ms(now.duration_since(t).as_secs_f32() * 1000.0)
            }),
        };
        for (kind, texture) in [(1, &input.surfaces.depth), (2, &input.surfaces.vectors)] {
            let resource = abi::Resource {
                kind,
                validity: 0,
                base: [0; 2],
                size: input.mv_dims,
                texture: texture.as_raw(),
                state: STATE_INPUT_IDLE.0,
            };
            // SAFETY: UNTIL_NEXT_PRESENT permits a null command list. Immutable
            // snapshots are in NON_PIXEL_SHADER_RESOURCE, pinned through the
            // queue signal following the matching Present, including on errors.
            check("XeSS-FG tag", unsafe {
                (api.tag)(fg, null_mut(), id, &resource)
            })?;
        }
        // SAFETY: by-value data, same ID as resources and XeLL.
        check("XeSS-FG constants", unsafe {
            (api.constants)(fg, id, &data)
        })?;
        self.last = Some(now);
        STAT_RESETS.fetch_add(u64::from(reset), Ordering::Relaxed);
        Ok(())
    }

    // Called once, immediately after the composed back buffer has been submitted.
    pub fn present(
        &mut self,
        queue: &d3d12::ID3D12CommandQueue,
        frame: Frame,
        bypass: Option<Bypass>,
        present: impl FnOnce() -> HRESULT,
    ) -> Option<HRESULT> {
        publish(0);
        STAT_NATIVE_FRAMES.fetch_add(1, Ordering::Relaxed);
        // SAFETY: fence owned by this proxy session, never reused for another queue.
        let completed = unsafe { self.fence.GetCompletedValue() };
        while self
            .pending
            .front()
            .is_some_and(|(value, _)| *value <= completed)
        {
            self.pending.pop_front();
        }
        let ll = self.ctx.ll.clone();
        // The frame accepted for proxy ownership must still be the current
        // origin submission. Never send an unnumbered or rejected Present.
        let Some(id) = ll
            .take_render()
            .filter(|id| frame.id == Some(*id) && ll.marker_mask(*id) == 7)
        else {
            fail("XeLL frame changed before Present".into());
            return None;
        };
        let packet = frame
            .input
            .as_ref()
            .map_err(|&reason| reason)
            .and_then(|pair| match pair.0.submit_id {
                None => Err(Bypass::NoId),
                Some(value) if value != id => Err(Bypass::WrongId),
                Some(_) => Ok(pair),
            });
        let bypass = bypass
            .or_else(|| movie_gate_active_for_frame(packet.is_ok()).then_some(Bypass::Movie))
            .or_else(|| (!provider_usable(FgProvider::Xess)).then_some(Bypass::Disabled));
        let mut sample = summary::Call::new(packet.err(), bypass);
        if let (None, Ok((input, cam))) = (bypass, packet) {
            sample.restart = !self.enabled || self.last.is_none() || self.count != frame.target.1;
            sample.reset = input.reset_hist;
            // Pin before any SDK call. A failed tag or setter can leave
            // unconsumed references until the owner has been retired.
            self.pending
                .push_back((self.serial + 1, input.surfaces.clone()));
            if let Err(reason) = self.tag(id, frame.target.1, input, cam) {
                fail(reason);
                return None;
            }
        } else {
            STAT_BYPASSED.fetch_add(1, Ordering::Relaxed);
            if let Err(reason) = self.set_enabled(false) {
                fail(reason);
                return None;
            }
        }
        let attempted = bypass.is_none() && packet.is_ok();
        let fg = self.ctx.fg;
        // SAFETY: live proxy, same ID used for all resources. Only a successful
        // setter can cross the Present boundary. No synthetic end on rejection.
        let set_rc = unsafe { (ll.api.present_id)(fg, id) };
        if !accepted_id(set_rc) {
            if set_rc > 0 {
                warning("SetPresentId", set_rc);
            }
            fail(format!("XeSS-FG rejected present ID ({set_rc})"));
            return None;
        }
        if let Err(reason) = ll.before_present(id) {
            fail(reason);
            return None;
        }
        let hr = present();
        let markers_ok = match ll.after_present(id) {
            Ok(()) => true,
            Err(reason) => {
                fail(reason);
                false
            }
        };
        if attempted {
            self.serial += 1;
            // SAFETY: same queue supplied at proxy initialization. This fence
            // follows even the proxy's internal GPU work, unlike the host copy fence.
            if let Err(e) = unsafe { queue.Signal(&self.fence, self.serial) } {
                sample.finish(None, 0);
                fail(format!("XeSS-FG completion signal: {e}"));
                return Some(hr);
            }
        }
        if hr.0 != 0 {
            sample.finish(None, 0);
            if hr.is_err() {
                fail(format!("XeSS-FG Present failed ({hr:?})"));
            }
            self.last = None;
            return Some(hr);
        }
        let mut status = abi::Status::default();
        // SAFETY: one query for the immediately preceding call, under the same lock.
        let rc = unsafe { (ll.api.status)(fg, &mut status) };
        if rc > 0 {
            warning("GetLastPresentStatus", rc);
        }
        if rc == 0 && status.result > 0 {
            warning("frameGenResult", status.result);
        }
        let confirmed = (markers_ok && ll.marker_mask(id) == 63).then_some(id);
        let result = measured(rc, &status, self.count, attempted && confirmed.is_some());
        sample.finish(Some((rc, &status)), result.as_ref().copied().unwrap_or(0));
        match result {
            Ok(n) => {
                STAT_PRESENTS.fetch_add(u64::from(n) + 1, Ordering::Relaxed);
                GENERATED.fetch_add(u64::from(n), Ordering::Relaxed);
                // host::note_present_result counts the single application Present.
                // Add only extra frames actually queued by the proxy.
                for _ in 0..n {
                    crate::overlay::perf::count_present();
                }
                if n != 0
                    && let Some(id) = confirmed
                    && provider_usable(FgProvider::Xess)
                {
                    publish(n);
                    static FIRST: Once = Once::new();
                    FIRST.call_once(|| {
                        tracing::info!(
                            provider = "XeSS",
                            XeLL = true,
                            markerId = id,
                            markerMask = ll.marker_mask(id),
                            presentId = id,
                            presentResult = hr.0,
                            statusResult = rc,
                            isFrameGenEnabled = status.enabled,
                            frameGenResult = status.result,
                            framesPresented = status.frames,
                            "XeSS-FG first confirmed interpolation"
                        )
                    });
                }
                if rc == 0 && status.enabled == 0 {
                    self.enabled = false;
                    self.last = None;
                }
            }
            Err(reason) => fail(reason),
        }
        Some(hr)
    }
}

/// Clamps inter-frame delta milliseconds passed to `xefgSwapChainTagFrameConstants`
/// so debugger breaks or alt-tab pauses cannot feed multi-second spikes into XeSS-FG.
#[inline]
fn clamp_xess_frame_ms(raw_ms: f32) -> f32 {
    if raw_ms.is_finite() && raw_ms > 0.0 {
        raw_ms.clamp(0.1, 1000.0)
    } else {
        16.666_666
    }
}

// Positive codes include expected history warm-up. Never infer a multiplier
// from configuration, or a successful display from a warning.
fn measured(rc: i32, status: &abi::Status, cap: u32, attempted: bool) -> Result<u32, String> {
    if rc < 0 || (rc == 0 && attempted && status.result < 0) {
        return Err(format!(
            "XeSS-FG presentation status ({rc}, {})",
            status.result
        ));
    }
    if !attempted || rc != 0 || status.result != 0 || status.enabled != 1 {
        return Ok(0);
    }
    let n = status.frames.saturating_sub(1);
    if n > cap {
        return Err(format!("XeSS-FG invalid frame count {}", status.frames));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_native_gaps_keep_only_the_compatible_latency_owner() {
        let mut gaps = 0;
        assert!(!bridge_gap(&mut gaps, false));
        for _ in 0..8 {
            assert!(bridge_gap(&mut gaps, true));
        }
        assert!(!bridge_gap(&mut gaps, true));
        assert!(!matched_id(Some(7), None));
    }

    #[test]
    fn existing_proxy_needs_a_real_id_and_matching_configuration() {
        let key = Key {
            flags: 1,
            interval_us: 0,
        };
        let mut frame = Frame {
            key: Some(key),
            target: (FgProvider::Xess, 1),
            input: Err(Bypass::Missing),
            id: None,
        };
        frame.choose_chain(Some(key), false);
        assert_eq!(frame.key, None);
        frame.key = Some(key);
        frame.id = Some(42);
        frame.choose_chain(Some(key), false);
        assert_eq!(frame.key, Some(key));
        frame.choose_chain(Some(key), true);
        assert_eq!(frame.key, None);
        frame.key = Some(key);
        frame.id = Some(43);
        frame.choose_chain(Some(Key { flags: 0, ..key }), false);
        assert_eq!(frame.key, None);
    }

    #[test]
    fn handoff_requires_an_exact_real_id_and_accepted_setter() {
        assert!(!matched_id(None, None));
        assert!(!matched_id(Some(17), None));
        assert!(!matched_id(None, Some(42)));
        assert!(!matched_id(Some(17), Some(42)));
        assert!(matched_id(Some(0), Some(0)));
        assert!(accepted_id(0));
        assert!(!accepted_id(4));
        assert!(!accepted_id(-3));
    }

    #[test]
    fn only_confirmed_interpolations_count() {
        let mut s = abi::Status {
            frames: 2,
            result: 0,
            enabled: 1,
        };
        assert_eq!(measured(0, &s, 1, true), Ok(1));
        assert_eq!(measured(5, &s, 1, true), Ok(0));
        assert_eq!(measured(0, &s, 1, false), Ok(0));
        assert!(measured(-3, &s, 1, true).is_err());
        s.result = 3;
        assert_eq!(measured(0, &s, 1, true), Ok(0));
        s.result = -12;
        assert!(measured(0, &s, 1, true).is_err());
        s.result = 0;
        s.enabled = 0;
        assert_eq!(measured(0, &s, 1, true), Ok(0));
        s.enabled = 1;
        s.frames = 1;
        assert_eq!(measured(0, &s, 1, true), Ok(0));
        s.frames = 4;
        assert!(measured(0, &s, 1, true).is_err());
        assert_eq!(measured(0, &s, 3, true), Ok(3));
    }
    #[test]
    fn native_cap_is_converted_to_an_output_interval() {
        assert_eq!(interval_us(0, 1), 0);
        assert_eq!(interval_us(60, 1), 8333);
        assert_eq!(interval_us(60, 3), 4167);
    }
    #[test]
    fn hdr10_allowed_scrgb_rejected() {
        assert!(supported(dxgi::DXGI_FORMAT_R10G10B10A2_UNORM));
        assert!(!supported(dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT));
    }

    #[test]
    fn xess_frame_ms_clamps_pauses_and_invalid_values() {
        assert!((clamp_xess_frame_ms(16.666) - 16.666).abs() < 1e-4);
        assert_eq!(clamp_xess_frame_ms(0.01), 0.1);
        assert_eq!(clamp_xess_frame_ms(120_000.0), 1000.0);
        assert!((clamp_xess_frame_ms(0.0) - 16.666_666).abs() < 1e-4);
        assert!((clamp_xess_frame_ms(f32::NAN) - 16.666_666).abs() < 1e-4);
    }
}
