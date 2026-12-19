//! Private named debug lane. Recording and submission totals can straddle a
//! window. Packet, bypass and result totals refer only to actual proxy calls.

use super::{Bypass, Mutex, OnceLock, Ordering, abi, atomic, d3d12, lock_unpoison};

const CALLS: u32 = 180;
const LIMIT: u32 = 6;

#[derive(Default)]
struct Window {
    calls: u32,
    // Each source: DSV write local/submitted, other local/submitted,
    // unknown layout, invalid shape or owned state.
    declined: [[u32; 6]; 2],
    other_layout: [Option<u32>; 2],
    copied: u32,
    submitted: u32,
    replaced: u32,
    discarded: u32,
    retired: [u32; 2],
    ready: u32,
    matched: u32,
    bypass: [u32; 10],
    attempts: u32,
    restart: u32,
    reset: u32,
    // Positive SDK results 2..6, then other warnings.
    warnings: [u32; 6],
    warn3_restart: u32,
    sdk_off: u32,
    no_extra: u32,
    confirmed: u32,
    extras: u32,
    run: u32,
    best: u32,
}

#[derive(Default)]
struct Report {
    window: Window,
    emitted: u32,
}

impl Report {
    fn record(&mut self, f: impl FnOnce(&mut Window)) -> Option<(u32, Window)> {
        if self.emitted == LIMIT {
            return None;
        }
        f(&mut self.window);
        if self.window.calls != CALLS {
            return None;
        }
        self.emitted += 1;
        Some((self.emitted, std::mem::take(&mut self.window)))
    }
}

fn update(f: impl FnOnce(&mut Window)) {
    static REPORT: OnceLock<Option<Mutex<Report>>> = OnceLock::new();
    static DONE: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if DONE.load(Ordering::Relaxed) {
        return;
    }
    let Some(report) = REPORT.get_or_init(|| {
        [
            "PEGASUS_D3D12_DEBUG",
            "PEGASUS_HIDDEN_WINDOW",
            "PEGASUS_NAME_OBJECTS",
        ]
        .into_iter()
        .all(pegasus_core::switch::on)
        .then(|| Mutex::new(Report::default()))
    }) else {
        return;
    };
    let Some((index, w)) = lock_unpoison(report).record(f) else {
        return;
    };
    if index == LIMIT {
        DONE.store(true, Ordering::Relaxed);
    }
    tracing::info!(
        "XeSS-FG window={} calls={} ready={} missing={} matched={} copied={} submitted={} replaced={} discarded={} \
         declines[dsvL,dsvS,otherL,otherS,unknown,shape] depth={:?} mv={:?} otherLayout={:?} retireIdKey={:?} \
         orderedDepth[recorded,checked,replay,discard,bad]={:?} \
         bypass[read,menu,geometry,movie,off,missing,invalid,cam,noId,wrongId]={:?} \
         attempts={} restart={} reset={} warn[2,3,4,5,6,other]={:?} warn3Restart={} sdkOff={} noExtra={} confirmed={} extras={} best={}",
        index,
        w.calls,
        w.ready,
        w.calls - w.ready,
        w.matched,
        w.copied,
        w.submitted,
        w.replaced,
        w.discarded,
        w.declined[0],
        w.declined[1],
        w.other_layout,
        w.retired,
        super::HostList::fg_depth_totals(super::FgProvider::Xess),
        w.bypass,
        w.attempts,
        w.restart,
        w.reset,
        w.warnings,
        w.warn3_restart,
        w.sdk_off,
        w.no_extra,
        w.confirmed,
        w.extras,
        w.best
    );
}

pub fn declined(depth: bool, observed: Option<(Option<u32>, bool)>) {
    update(|w| w.decline(depth, observed));
}

impl Window {
    fn decline(&mut self, depth: bool, observed: Option<(Option<u32>, bool)>) {
        let source = usize::from(!depth);
        let slot = match observed {
            Some((Some(layout), local)) => {
                let write = d3d12::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
                if layout == write {
                    usize::from(!local)
                } else {
                    self.other_layout[source] = Some(layout);
                    2 + usize::from(!local)
                }
            }
            Some((None, _)) => 4,
            None => 5,
        };
        self.declined[source][slot] += 1;
    }
}

pub fn copied() {
    update(|w| w.copied += 1);
}
pub fn discarded() {
    update(|w| w.discarded += 1);
}
pub fn submitted(replaced: bool) {
    update(|w| {
        w.submitted += 1;
        w.replaced += u32::from(replaced);
    });
}
pub(super) fn retired(missing_id: bool) {
    update(|w| {
        w.retired[usize::from(!missing_id)] += 1;
        w.run = 0;
    });
}

pub(super) struct Call {
    packet: Option<Bypass>,
    bypass: Option<Bypass>,
    pub restart: bool,
    pub reset: bool,
}

impl Call {
    pub fn new(packet: Option<Bypass>, host: Option<Bypass>) -> Self {
        Self {
            packet,
            bypass: host.or(packet),
            restart: false,
            reset: false,
        }
    }

    pub fn finish(self, status: Option<(i32, &abi::Status)>, extras: u32) {
        update(|w| w.present(self, status, extras));
    }
}

impl Window {
    fn present(&mut self, call: Call, status: Option<(i32, &abi::Status)>, extras: u32) {
        self.calls += 1;
        self.ready += u32::from(call.packet != Some(Bypass::Missing));
        self.matched += u32::from(call.packet.is_none());
        if let Some(reason) = call.bypass {
            self.bypass[reason as usize] += 1;
        } else {
            self.attempts += 1;
            self.restart += u32::from(call.restart);
            self.reset += u32::from(call.reset);
            self.no_extra += u32::from(extras == 0);
        }
        if let Some((rc, status)) = status {
            self.sdk_off += u32::from(call.bypass.is_none() && rc == 0 && status.enabled == 0);
            let warning = if rc == 0 { status.result } else { rc };
            if warning > 0 {
                let slot = if (2..=6).contains(&warning) {
                    (warning - 2) as usize
                } else {
                    5
                };
                self.warnings[slot] += 1;
                self.warn3_restart += u32::from(warning == 3 && call.restart);
            }
        }
        if extras == 0 {
            self.run = 0;
        } else {
            self.extras += extras;
            self.confirmed += 1;
            self.run += 1;
            self.best = self.best.max(self.run);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recording_events_never_advance_the_proxy_window() {
        let mut report = Report::default();
        let mut records = 0;
        for _ in 0..(LIMIT + 1) * CALLS {
            assert!(report.record(|w| w.copied += 1).is_none());
            if let Some((index, w)) = report.record(|w| w.present(Call::new(None, None), None, 1)) {
                records += 1;
                assert_eq!(index, records);
                assert_eq!((w.calls, w.copied, w.best), (CALLS, CALLS, CALLS));
            }
        }
        assert_eq!(records, LIMIT);
    }

    #[test]
    fn local_and_submitted_writes_are_separate_from_packet_misses() {
        let mut w = Window::default();
        let write = d3d12::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        w.decline(true, Some((Some(write), true)));
        w.decline(true, Some((Some(write), false)));
        w.decline(false, Some((None, false)));
        assert_eq!(w.declined, [[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]]);
        let status = abi::Status {
            result: 3,
            ..Default::default()
        };
        let mut first = Call::new(None, None);
        first.restart = true;
        w.present(first, Some((0, &status)), 0);
        w.present(Call::new(None, None), None, 1);
        w.present(Call::new(None, None), None, 1);
        w.present(
            Call::new(Some(Bypass::Missing), Some(Bypass::Readback)),
            None,
            0,
        );
        w.present(Call::new(Some(Bypass::WrongId), None), None, 0);
        w.present(Call::new(None, None), None, 1);
        assert_eq!((w.calls, w.ready, w.matched, w.attempts), (6, 5, 4, 4));
        assert_eq!((w.warnings[1], w.warn3_restart, w.no_extra), (1, 1, 1));
        assert_eq!((w.extras, w.confirmed, w.best, w.run), (3, 3, 2, 1));
        assert_eq!(w.bypass, [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    }
}
