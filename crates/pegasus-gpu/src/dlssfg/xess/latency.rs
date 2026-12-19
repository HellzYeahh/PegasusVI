//! Track real frames through tick → heap flip → posted token → submit → DXGI.
//! Never synthesize a frame ID on a missing hook. The first few presents can
//! belong to work that was already in flight when the proxy was created.

use super::super::{Arc, Mutex, Ordering, VecDeque, atomic, lock_unpoison};
use super::{abi, check, fail};

static ACTIVE: Mutex<Option<Arc<Latency>>> = Mutex::new(None);
static INSTALLED: atomic::AtomicBool = atomic::AtomicBool::new(false);

#[derive(Default)]
struct Pipeline {
    next: u32,
    tick: Option<u32>,
    flipped: Option<u32>,
    staged: Option<u32>,
    posted: VecDeque<Option<u32>>,
    rendering: Option<u32>,
}

impl Pipeline {
    fn begin(&mut self) -> u32 {
        self.next = self.next.wrapping_add(1);
        self.tick = Some(self.next);
        self.flipped = None;
        self.next
    }
    fn flip(&mut self) {
        if let Some(id) = self.tick
            && self.flipped != Some(id)
        {
            self.flipped = Some(id);
            self.staged = Some(id);
        }
    }
    fn post(&mut self, token: u64) {
        let staged = self.staged.take();
        if token != 0 {
            return;
        }
        // Preserve holes in the FIFO. A missing simulation must never borrow
        // the ID of the next frame. Bound stale work on suspension.
        if self.posted.len() >= 8 {
            self.posted.clear();
        }
        self.posted.push_back(staged);
    }
    fn submit(&mut self) -> Option<u32> {
        self.rendering = self.posted.pop_front().flatten();
        self.rendering
    }
}

pub(super) struct Latency {
    pub api: abi::Api,
    pub handle: abi::Ptr,
    pipeline: Mutex<Pipeline>,
    evidence: Mutex<[Option<(u32, u8)>; 16]>,
    reserved: bool,
}

// SAFETY: immutable handles pinned by Arc. XeLL sleep and markers run on the
// respective simulation/render threads. All ID transfers are serialized.
unsafe impl Send for Latency {}
unsafe impl Sync for Latency {}

impl Latency {
    pub fn create(api: abi::Api, device: abi::Ptr) -> Result<Self, String> {
        let mut ll = Self {
            api,
            handle: std::ptr::null_mut(),
            pipeline: Mutex::default(),
            evidence: Mutex::default(),
            reserved: false,
        };
        // SAFETY: live device and owned out pointer, Drop covers partial creation.
        check("XeLL create", unsafe {
            (ll.api.ll_create)(device, &mut ll.handle)
        })?;
        if ll.handle.is_null() {
            return Err("XeLL returned no context".into());
        }
        Ok(ll)
    }
    pub fn configure(&mut self, interval_us: u32) -> Result<(), String> {
        // The caller has drained GPU activity and holds the presenter lock.
        crate::reflex::reserve_xell()?;
        self.reserved = true;
        let mode = abi::SleepMode {
            interval_us,
            flags: 1,
        };
        let mut actual = abi::SleepMode::default();
        // SAFETY: live context and pack-checked parameters, before publication.
        unsafe {
            check("XeLL set mode", (self.api.ll_set)(self.handle, &mode))?;
            check("XeLL get mode", (self.api.ll_get)(self.handle, &mut actual))?;
        }
        if actual != mode {
            return Err("XeLL low latency unavailable".into());
        }
        Ok(())
    }
    pub fn install(self: &Arc<Self>) {
        *lock_unpoison(&ACTIVE) = Some(self.clone());
        INSTALLED.store(true, Ordering::Release);
    }
    pub fn detach(&self) {
        INSTALLED.store(false, Ordering::Release);
        lock_unpoison(&ACTIVE).take();
    }
    fn marker(&self, id: u32, phase: i32) -> Result<(), String> {
        // SAFETY: live context and a marker from xell_latency_marker_type_t.
        let rc = unsafe { (self.api.marker)(self.handle, id, phase) };
        if rc != 0 {
            return Err(format!("XeLL marker {phase} failed ({rc})"));
        }
        let mut evidence = lock_unpoison(&self.evidence);
        let slot = &mut evidence[id as usize % 16];
        if phase == 0 {
            *slot = Some((id, 0));
        }
        if let Some((seen, mask)) = slot
            && *seen == id
        {
            *mask |= 1 << phase;
        }
        Ok(())
    }
    pub fn marker_mask(&self, id: u32) -> u8 {
        lock_unpoison(&self.evidence)[id as usize % 16]
            .filter(|(seen, _)| *seen == id)
            .map_or(0, |(_, mask)| mask)
    }
    pub fn take_render(&self) -> Option<u32> {
        lock_unpoison(&self.pipeline).rendering.take()
    }
    pub fn before_present(&self, id: u32) -> Result<(), String> {
        self.marker(id, 3)?;
        self.marker(id, 4)
    }
    pub fn after_present(&self, id: u32) -> Result<(), String> {
        self.marker(id, 5)
    }
}

impl Drop for Latency {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: all callback references and the FG context are gone.
            let rc = unsafe { (self.api.ll_destroy)(self.handle) };
            if rc < 0 {
                fail(format!("XeLL destroy ({rc})"));
                self.api.pin_modules();
                return;
            }
        }
        if self.reserved {
            crate::reflex::release_xell();
        }
    }
}

pub(crate) fn active() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

fn with_latency(action: impl FnOnce(&Latency) -> Result<(), String>) {
    if !active() {
        return;
    }
    let owner = lock_unpoison(&ACTIVE).clone();
    if let Some(ll) = owner
        && let Err(reason) = action(&ll)
    {
        fail(reason);
    }
}

pub(crate) fn sim_begin() {
    with_latency(|ll| {
        let id = lock_unpoison(&ll.pipeline).begin();
        // SAFETY: sleep once before sampling input. Do not hold the pipeline
        // or publication lock across this wait, the submit thread needs both.
        check("XeLL sleep", unsafe { (ll.api.sleep)(ll.handle, id) })?;
        ll.marker(id, 0)
    });
}
pub(crate) fn sim_end() {
    with_latency(|ll| {
        if let Some(id) = lock_unpoison(&ll.pipeline).tick.take() {
            ll.marker(id, 1)?;
        }
        Ok(())
    });
}
pub(crate) fn flip() {
    with_latency(|ll| {
        lock_unpoison(&ll.pipeline).flip();
        Ok(())
    });
}
pub(crate) fn post(token: u64) {
    with_latency(|ll| {
        lock_unpoison(&ll.pipeline).post(token);
        Ok(())
    });
}
pub(crate) fn submit() {
    with_latency(|ll| {
        if let Some(id) = lock_unpoison(&ll.pipeline).submit() {
            ll.marker(id, 2)?;
        }
        Ok(())
    });
}
pub(in crate::dlssfg) fn rendering() -> Option<u32> {
    let owner = lock_unpoison(&ACTIVE).clone()?;
    lock_unpoison(&owner.pipeline).rendering
}

/// A submit ID is usable only after its own simulation and render start.
pub(super) fn eligible_id() -> Option<u32> {
    let ll = lock_unpoison(&ACTIVE).clone()?;
    let id = lock_unpoison(&ll.pipeline).rendering?;
    (ll.marker_mask(id) == 7).then_some(id)
}

/// XeLL starts on the native chain. Complete genuine warm-up frames there
/// until a matching submitted 3D input is ready for proxy creation.
pub(crate) fn native_present(
    expected: Option<u32>,
    present: impl FnOnce() -> windows::core::HRESULT,
) -> windows::core::HRESULT {
    let ll = lock_unpoison(&ACTIVE).clone();
    let Some(ll) = ll else { return present() };
    let Some(id) = expected else { return present() };
    {
        let mut pipeline = lock_unpoison(&ll.pipeline);
        if pipeline.rendering != Some(id) || ll.marker_mask(id) != 7 {
            drop(pipeline);
            return present();
        }
        pipeline.rendering = None;
    }
    if let Err(reason) = ll.before_present(id) {
        fail(reason);
        return present();
    }
    let hr = present();
    if let Err(reason) = ll.after_present(id) {
        fail(reason);
    }
    hr
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlapping_frames_keep_their_own_ids() {
        let mut p = Pipeline::default();
        let a = p.begin();
        p.flip();
        p.post(0);
        p.flip();
        let b = p.begin();
        p.flip();
        p.post(0);
        assert_eq!(p.submit(), Some(a));
        assert_eq!(p.submit(), Some(b));
        assert_eq!(p.submit(), None);
    }
    #[test]
    fn missing_flip_or_reused_token_cannot_shift_ids() {
        let mut p = Pipeline::default();
        p.begin();
        p.flip();
        p.post(1);
        p.post(0);
        let b = p.begin();
        p.flip();
        p.post(0);
        assert_eq!(p.submit(), None);
        assert_eq!(p.submit(), Some(b));
    }
}
