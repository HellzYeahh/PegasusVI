//! Intel's SR guide requires calls from the initializing thread. A title
//! command list can be recorded by different workers over its lifetime.
//! Record synchronously on one SDK thread, with a distinct handle per
//! configuration. A context can outlive its guest handle and queued lists.
use super::{Frame, Key, abi};
use crate::host;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12GraphicsCommandList};
use windows::core::Interface;

#[derive(Clone, Copy, Debug, Default)]
struct InputRange {
    min: [u32; 2],
    max: [u32; 2],
}

impl InputRange {
    fn contains(self, size: [u32; 2]) -> bool {
        (0..2).all(|axis| (self.min[axis]..=self.max[axis]).contains(&size[axis]))
    }

    fn reusable(self, previous: Key, next: Key) -> bool {
        // Execute supplies the actual render rectangle. A history reset
        // also belongs to Execute, not to initialization.
        previous.output == next.output
            && previous.flags == next.flags
            && previous.format == next.format
            && self.contains(next.render)
    }
}

struct Session<'a> {
    api: &'a abi::Api,
    handle: *mut c_void,
    quality: i32,
    range: InputRange,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: a never-used context, or the last list retired. API outlives us.
        let rc = unsafe { (self.api.destroy)(self.handle) };
        if let Err(reason) = abi::result("destroy", rc) {
            tracing::warn!(%reason, "XeSS SR cleanup failed");
        }
    }
}

impl<'a> Session<'a> {
    fn create(api: &'a abi::Api, device: &ID3D12Device) -> Result<Self, String> {
        let mut handle = std::ptr::null_mut();
        // SAFETY: live host device, writable out handle.
        let rc = unsafe { (api.create)(device.as_raw(), &mut handle) };
        let session = (!handle.is_null()).then(|| Self {
            api,
            handle,
            quality: 0,
            range: InputRange::default(),
        });
        abi::result("device probe", rc)?;
        session.ok_or_else(|| "XeSS SR returned a null context".into())
    }

    fn initialize(&mut self, key: Key) -> Result<(), String> {
        // The title provides the actual rectangle, including any 16px rounding.
        // Pick the nearest SDK quality that admits both axes. Never invent an
        // input size or reinitialize an in-flight context.
        let mut best = None;
        for quality in [106, 105, 104, 103, 102, 101, 100] {
            if quality == 106 && key.render != key.output {
                continue;
            }
            let (mut opt, mut min, mut max) = ([0; 2], [0; 2], [0; 2]);
            // SAFETY: writable non-overlapping pairs on the initializing thread.
            let rc = unsafe {
                (self.api.bounds)(
                    self.handle,
                    &key.output,
                    quality,
                    &mut opt,
                    &mut min,
                    &mut max,
                )
            };
            if rc == -10 {
                continue;
            } // unsupported preset
            abi::result("resolution query", rc)?;
            if let Some(score) = range_score(key.render, opt, min, max)
                && best.is_none_or(|(old, _, _)| score < old)
            {
                best = Some((score, quality, InputRange { min, max }));
                if score == 0 {
                    break;
                }
            }
        }
        let (_, quality, range) = best.ok_or_else(|| {
            format!(
                "XeSS SR unsupported size {:?} -> {:?}",
                key.render, key.output
            )
        })?;
        let init = abi::Init {
            output: key.output,
            quality,
            flags: key.flags,
            ..Default::default()
        };
        // SAFETY: new context only. Use internally owned heaps and pipelines.
        abi::result("initialize", unsafe { (self.api.init)(self.handle, &init) })?;
        self.quality = quality;
        self.range = range;
        Ok(())
    }

    fn record(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame: &Frame,
        permit: &ExecutePermit,
    ) -> Result<(), String> {
        if !self.range.contains(frame.key.render) {
            return Err("XeSS SR input outside the initialized range".into());
        }
        let [x, y] = frame.velocity;
        let exec = abi::Execute {
            color: frame.color.as_raw(),
            velocity: frame.motion.as_raw(),
            depth: frame.depth.as_raw(),
            exposure: frame
                .exposure
                .as_ref()
                .map_or(std::ptr::null_mut(), Interface::as_raw),
            output: frame.out.as_raw(),
            jitter: frame.jitter,
            exposure_scale: 1.0,
            reset: u32::from(frame.reset),
            input: frame.key.render,
            ..Default::default()
        };
        // SAFETY: same thread as init. The recording caller blocks until
        // return and keeps the resources and context on this list.
        unsafe {
            abi::result("velocity scale", (self.api.velocity)(self.handle, x, y))?;
            abi::result(
                "exposure multiplier",
                (self.api.exposure)(self.handle, frame.multiplier),
            )?;
            // Nothing above this point may use the command list.
            if !permit.claim() {
                return Err("XeSS SR cancelled before execution".into());
            }
            abi::result(
                "execute",
                (self.api.execute)(self.handle, cmd.as_raw(), &exec),
            )?;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            let [w, h] = frame.key.render;
            let [ow, oh] = frame.key.output;
            tracing::info!(
                render = %format_args!("{w}x{h}"),
                output = %format_args!("{ow}x{oh}"),
                quality = self.quality,
                flags = frame.key.flags,
                "XeSS SR first successful dispatch"
            );
        });
        Ok(())
    }
}

fn range_score(render: [u32; 2], optimal: [u32; 2], min: [u32; 2], max: [u32; 2]) -> Option<u64> {
    if optimal.contains(&0) || !(InputRange { min, max }).contains(render) {
        return None;
    }
    Some(u64::from(render[0].abs_diff(optimal[0])) + u64::from(render[1].abs_diff(optimal[1])))
}

const PROBE_WAIT: Duration = Duration::from_secs(10);
const RECORD_WAIT: Duration = Duration::from_secs(30);
const SHUTDOWN_WAIT: Duration = Duration::from_secs(2);

// Exactly one side gets the right to use the list: the SDK at Execute
// entry, or the recording caller when cancelling queued or initializing work.
#[derive(Default)]
struct ExecutePermit(AtomicBool);

impl ExecutePermit {
    fn claim(&self) -> bool {
        !self.0.swap(true, Ordering::AcqRel)
    }
}

type Reply = Result<InputRange, String>;

fn wait_for_record(rx: mpsc::Receiver<Reply>, permit: &ExecutePermit, timeout: Duration) -> Reply {
    use mpsc::RecvTimeoutError::*;
    match rx.recv_timeout(timeout) {
        Ok(result) => result,
        Err(Disconnected) => Err("XeSS SR execution interrupted".into()),
        Err(Timeout) if permit.claim() => Err("XeSS SR timed out before execution".into()),
        Err(Timeout) => {
            // Execute may be writing this very command list. It cannot be
            // reset, submitted or given to another renderer until it returns.
            tracing::warn!("XeSS SR Execute still owns the command list; waiting for its return");
            rx.recv().map_err(|_| "XeSS SR execution interrupted")?
        }
    }
}

enum Job {
    Record(
        u64,
        ID3D12GraphicsCommandList,
        Frame,
        Arc<ExecutePermit>,
        mpsc::SyncSender<Reply>,
    ),
    Release(u64),
}

struct Worker {
    tx: mpsc::Sender<Job>,
    done: mpsc::Receiver<()>,
}
static WORKER: Mutex<Option<Worker>> = Mutex::new(None);

fn serve(
    path: PathBuf,
    device: ID3D12Device,
    rx: mpsc::Receiver<Job>,
    ready: mpsc::SyncSender<Result<(), String>>,
) {
    let init = || -> Result<abi::Api, String> {
        let api = abi::Api::load(&path)?;
        drop(Session::create(&api, &device)?);
        Ok(api)
    };
    let api = match init() {
        Ok(api) => api,
        Err(why) => {
            let _ = ready.send(Err(why));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    let mut sessions = HashMap::new();
    while let Ok(job) = rx.recv() {
        match job {
            Job::Record(id, cmd, frame, permit, reply) => {
                let rc = (|| {
                    use std::collections::hash_map::Entry;
                    let session = match sessions.entry(id) {
                        Entry::Vacant(slot) => {
                            let mut ctx = Session::create(&api, &device)?;
                            ctx.initialize(frame.key)?;
                            slot.insert(ctx)
                        }
                        Entry::Occupied(slot) => slot.into_mut(),
                    };
                    session.record(&cmd, &frame, &permit)?;
                    Ok(session.range)
                })();
                let _ = reply.send(rc);
            }
            Job::Release(id) => {
                drop(sessions.remove(&id));
            }
        }
    }
    // The last retirement token has sent Release and disconnected. All
    // SDK calls, including destruction, finish before module unload.
    debug_assert!(sessions.is_empty());
}

pub(super) fn start(path: PathBuf) -> Result<(), String> {
    let device = host::host().ok_or("no D3D12 device")?.device.clone();
    let (tx, rx) = mpsc::channel();
    let (ready, probe) = mpsc::sync_channel(1);
    let (finished, done) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("pegasus-xess-sr".into())
        .spawn(move || {
            serve(path, device, rx, ready);
            let _ = finished.send(());
        })
        .map_err(|e| e.to_string())?;
    // On timeout the channel closes. A late probe can only clean up.
    probe
        .recv_timeout(PROBE_WAIT)
        .map_err(|why| format!("XeSS SR probe: {why}"))??;
    *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(Worker { tx, done });
    Ok(())
}

pub(super) fn shutdown() {
    // Close admission under the same lock as every record enqueue. Keep
    // servicing releases, including those for lists not yet submitted.
    let Some(Worker { tx, done }) = WORKER.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    drop(tx);
    if let Err(why) = done.recv_timeout(SHUTDOWN_WAIT) {
        tracing::warn!(%why, "XeSS SR worker shutdown unconfirmed; outstanding leases retain the SDK");
    }
}

struct Release(mpsc::Sender<Job>, u64);
impl Drop for Release {
    fn drop(&mut self) {
        let _ = self.0.send(Job::Release(self.1));
    }
}

struct Lease {
    id: u64,
    tx: mpsc::Sender<Job>,
}
impl Drop for Lease {
    fn drop(&mut self) {
        // HostList::hold covers recording through reset. Also wait for
        // any submission still in flight when the last reference goes.
        host::retire(Release(self.tx.clone(), self.id));
    }
}

pub(super) struct Current {
    lease: Arc<Lease>,
    key: Key,
    range: InputRange,
}

pub(super) fn record(
    current: &Mutex<Option<Current>>,
    list: &host::HostList,
    mut frame: Frame,
) -> Result<bool, String> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut slot = current.lock().unwrap_or_else(|e| e.into_inner());
    let key = frame.key;
    let lease = match slot.as_ref().filter(|v| v.range.reusable(v.key, key)) {
        Some(previous) => {
            frame.reset |= previous.key.epoch != key.epoch;
            Arc::clone(&previous.lease)
        }
        None => {
            frame.reset = true;
            let tx = WORKER
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .ok_or("XeSS SR offline")?
                .tx
                .clone();
            Arc::new(Lease {
                id: NEXT.fetch_add(1, Ordering::Relaxed),
                tx,
            })
        }
    };
    let reset = frame.reset;
    let (reply, rx) = mpsc::sync_channel(1);
    let permit = Arc::new(ExecutePermit::default());
    list.hold(Box::new(Arc::clone(&lease)));
    let job = Job::Record(
        lease.id,
        list.d3d_list().clone(),
        frame,
        Arc::clone(&permit),
        reply,
    );
    // Never enqueue via the lease sender. Shutdown takes WORKER away
    // even when the caller is reusing a previously initialized session.
    WORKER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .ok_or("XeSS SR offline")?
        .tx
        .send(job)
        .map_err(|_| "XeSS SR worker unavailable")?;
    let range = wait_for_record(rx, &permit, RECORD_WAIT)?;
    *slot = Some(Current { lease, key, range });
    Ok(reset)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dynamic_resolution_preserves_an_accepted_session() {
        let range = InputRange {
            min: [960, 540],
            max: [1920, 1080],
        };
        let key = Key {
            render: [1280, 720],
            output: [2560, 1440],
            flags: 2,
            format: 10,
            epoch: 1,
        };
        for render in [range.min, [1712, 960], range.max] {
            assert!(range.reusable(key, Key { render, ..key }));
        }
        // History reset is an Execute flag. It need not replace the handle.
        assert!(range.reusable(key, Key { epoch: 2, ..key }));
        for next in [
            Key {
                render: [959, 720],
                ..key
            },
            Key {
                render: [1280, 1081],
                ..key
            },
            Key {
                output: [1920, 1080],
                ..key
            },
            Key { flags: 6, ..key },
            Key { format: 26, ..key },
        ] {
            assert!(!range.reusable(key, next));
        }
    }

    #[test]
    fn timeout_revokes_only_unstarted_execution() {
        let (pending, rx) = mpsc::sync_channel(1);
        let permit = ExecutePermit::default();
        assert!(wait_for_record(rx, &permit, Duration::ZERO).is_err());
        assert!(!permit.claim());
        assert!(pending.send(Ok(InputRange::default())).is_err());

        let permit = ExecutePermit::default();
        assert!(permit.claim());
        assert!(!permit.claim());
        let (finished, rx) = mpsc::sync_channel(1);
        finished.send(Ok(InputRange::default())).unwrap();
        assert!(wait_for_record(rx, &permit, Duration::ZERO).is_ok());
    }

    #[test]
    fn shutdown_cannot_disconnect_a_pending_release() {
        let (admission, rx) = mpsc::channel();
        let retired = Release(admission.clone(), 42);
        drop(admission);
        assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        drop(retired);
        assert!(matches!(rx.try_recv(), Ok(Job::Release(42))));
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn quality_uses_actual_input_on_both_axes() {
        let score = |r| range_score(r, [1280, 720], [960, 540], [1920, 1080]);
        assert_eq!(score([1280, 720]), Some(0));
        assert_eq!(score([1280, 736]), Some(16));
        assert_eq!(score([1280, 528]), None);
        assert_eq!(score([1936, 720]), None);
    }
}
