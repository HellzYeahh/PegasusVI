//! PegasusVI Tracy profiler zones for the host submission pipeline.
//!
//! Maintains a balanced stack of outer scope zones and sequential submission
//! stage zones per thread so Tracy receives strictly nested enter/exit events.

use std::cell::RefCell;

/// Named submission pipeline scopes and stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubmitScope {
    Lock = 0,
    Plan = 1,
    Blocked = 2,
    Sweep = 3,
    Begin = 4,
    AskOnce = 5,
    Steps = 6,
    Preludes = 7,
    Flush = 8,
    Snapshots = 9,
    PiecesSend = 10,
    TextureSend = 11,
    SmallSend = 12,
    CardBefore = 13,
    Execute = 14,
    After = 15,
    Sync = 16,
    Queue = 17,
    Join = 18,
    Most = 19,
    Land = 20,
    Release = 21,
    Present = 22,
    Signal = 23,
    Wait = 24,
    FrameWait = 25,
}
pub(crate) use SubmitScope as Place;

/// Nested wait or D3D12 runtime call markers within a submission stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostOpKind {
    Landings = 0,
    Lock = 1,
    Host = 2,
}
pub(crate) use HostOpKind as Kind;

thread_local! {
    static ACTIVE_STAGE: RefCell<Option<pegasus_tracy::Zone>> = const { RefCell::new(None) };
}

fn open_scope_zone(scope: SubmitScope) -> pegasus_tracy::Zone {
    let is_live = pegasus_tracy::connected();
    if !is_live {
        return pegasus_tracy::Zone::off(); // profiler detached
    }
    let loc = match scope {
        SubmitScope::Lock => pegasus_tracy::location!("pegasus submit: lock"),
        SubmitScope::Plan => pegasus_tracy::location!("pegasus submit: plan card order"),
        SubmitScope::Blocked => pegasus_tracy::location!("pegasus submit: late blocked"),
        SubmitScope::Sweep => pegasus_tracy::location!("pegasus submit: sweep"),
        SubmitScope::Begin => pegasus_tracy::location!("pegasus submit: begin"),
        SubmitScope::AskOnce => pegasus_tracy::location!("pegasus submit: write-watch query"),
        SubmitScope::Steps => pegasus_tracy::location!("pegasus submit: deferred steps"),
        SubmitScope::Preludes => pegasus_tracy::location!("pegasus submit: preludes"),
        SubmitScope::Flush => pegasus_tracy::location!("pegasus submit: batch flush"),
        SubmitScope::Snapshots => pegasus_tracy::location!("pegasus submit: snapshots"),
        SubmitScope::PiecesSend => pegasus_tracy::location!("pegasus submit: pieces upload"),
        SubmitScope::TextureSend => pegasus_tracy::location!("pegasus submit: texture upload"),
        SubmitScope::SmallSend => pegasus_tracy::location!("pegasus submit: small upload"),
        SubmitScope::CardBefore => pegasus_tracy::location!("pegasus submit: card prelude"),
        SubmitScope::Execute => pegasus_tracy::location!("pegasus submit: execute and signal"),
        SubmitScope::After => pegasus_tracy::location!("pegasus submit: post-execute"),
        SubmitScope::Sync => pegasus_tracy::location!("pegasus submit: sync wait"),
        SubmitScope::Queue => pegasus_tracy::location!("pegasus queue: ExecuteCommandLists"),
        SubmitScope::Join => pegasus_tracy::location!("pegasus queue: join flight"),
        SubmitScope::Most => pegasus_tracy::location!("pegasus queue: in-flight cap wait"),
        SubmitScope::Land => pegasus_tracy::location!("pegasus queue: land reset"),
        SubmitScope::Release => pegasus_tracy::location!("pegasus queue: release held"),
        SubmitScope::Present => pegasus_tracy::location!("pegasus queue: present"),
        SubmitScope::Signal => pegasus_tracy::location!("pegasus queue: signal"),
        SubmitScope::Wait => pegasus_tracy::location!("pegasus queue: wait"),
        SubmitScope::FrameWait => pegasus_tracy::location!("pegasus frame: event wait"),
    };
    pegasus_tracy::Zone::at(loc)
}

/// RAII guard for an active outer scope that suspends and restores any outer stage zone.
#[must_use = "keep guard alive for the duration of the submission zone"]
pub(crate) struct ScopeGuard {
    scope_zone: Option<pegasus_tracy::Zone>,
    suspended_stage: Option<pegasus_tracy::Zone>,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        if !tracy_compiled() {
            return;
        }
        let inner_stage = ACTIVE_STAGE.with(|cell| cell.borrow_mut().take());
        #[allow(clippy::drop_non_drop)]
        drop(inner_stage);
        #[allow(clippy::drop_non_drop)]
        drop(self.scope_zone.take());
        let restore = self.suspended_stage.take();
        ACTIVE_STAGE.with(|cell| *cell.borrow_mut() = restore);
    }
}

#[inline]
const fn tracy_compiled() -> bool {
    pegasus_tracy::ON
}

/// Enters a named submission or queue scope until the returned guard drops.
pub(crate) fn enter(scope: SubmitScope) -> ScopeGuard {
    if !tracy_compiled() {
        return ScopeGuard {
            scope_zone: None,
            suspended_stage: None,
        };
    }
    let scope_zone = Some(open_scope_zone(scope));
    let suspended_stage = ACTIVE_STAGE.with(|cell| cell.borrow_mut().take());
    ScopeGuard {
        scope_zone,
        suspended_stage,
    }
}

/// Enters a full submission span starting at the `SubmitScope::Lock` stage.
pub(crate) use open_submission as submission;

pub(crate) fn open_submission() -> ScopeGuard {
    if !tracy_compiled() {
        return ScopeGuard {
            scope_zone: None,
            suspended_stage: None,
        };
    }
    let scope_zone = Some(pegasus_tracy::zone!("pegasus submission"));
    let first_stage = open_scope_zone(SubmitScope::Lock);
    let suspended_stage = ACTIVE_STAGE.with(|cell| cell.borrow_mut().replace(first_stage));
    ScopeGuard {
        scope_zone,
        suspended_stage,
    }
}

/// Transitions the current thread's active submission stage to `scope`.
pub(crate) fn to(scope: SubmitScope) {
    if !tracy_compiled() {
        return;
    }
    let prev = ACTIVE_STAGE.with(|cell| cell.borrow_mut().take());
    #[allow(clippy::drop_non_drop)]
    drop(prev);
    let next = open_scope_zone(scope);
    ACTIVE_STAGE.with(|cell| *cell.borrow_mut() = Some(next));
}

/// Opens a short inner zone for a host call or synchronization wait.
pub(crate) fn within(op: HostOpKind) -> pegasus_tracy::Zone {
    let is_live = pegasus_tracy::connected();
    if !is_live {
        return pegasus_tracy::Zone::off(); // profiler detached
    }
    let loc = match op {
        HostOpKind::Landings => pegasus_tracy::location!("pegasus wait: GPU flight"),
        HostOpKind::Lock => pegasus_tracy::location!("pegasus wait: submit mutex"),
        HostOpKind::Host => pegasus_tracy::location!("pegasus host D3D12 call"),
    };
    pegasus_tracy::Zone::at(loc)
}

/// Executes `call` inside a `HostOpKind::Host` Tracy zone.
pub(crate) fn host<R>(call: impl FnOnce() -> R) -> R {
    let _guard = within(HostOpKind::Host);
    call()
}
