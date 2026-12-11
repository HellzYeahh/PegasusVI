//! Waiting on an event the card sets at a fence value, and describing the
//! flights in the line when such a wait runs long or the device is lost.

use windows::Win32::Foundation::HANDLE;
#[cfg(not(feature = "diagnostics"))]
use windows::Win32::System::Threading::INFINITE;
use windows::Win32::System::Threading::WaitForSingleObject;

use super::{Late, Line, SentAhead};
#[cfg(feature = "diagnostics")]
use super::{end_on_gpu_failure, host, line};

/// The flights `line` holds, oldest first (fence signals left out).
pub(super) fn flights_of(line: &Line) -> Vec<&SentAhead> {
    let mut flights = Vec::new();
    for entry in line.line.iter() {
        if let Late::Run(flight) = entry {
            flights.push(flight);
        }
    }
    flights
}

/// Reports `flights` (oldest first, which is the order they land in; each
/// host queue runs its own in that order), every line headed by `what`:
/// first their submission numbers, then every list of each in run order
/// with the pipelines it binds (the title's programs, and of the layer's
/// own passes the ray-tracing builds and position copies). In diagnostics
/// builds the first `noted` flights also list the commands they noted
/// (`PEGASUS_D3D12_DRED`). Errors when `error`, else warnings.
pub(super) fn say_flights(flights: &[&SentAhead], what: &str, noted: usize, error: bool) {
    let say = |text: std::fmt::Arguments| {
        if error {
            tracing::error!("{text}");
        } else {
            tracing::warn!("{text}");
        }
    };
    let numbers: Vec<u64> = flights.iter().map(|flight| flight.number).collect();
    say(format_args!(
        "{what}: {} flights in landing order (oldest first), submissions {numbers:?}",
        flights.len()
    ));
    for (nth, flight) in flights.iter().enumerate() {
        #[cfg(not(feature = "diagnostics"))]
        let _ = (nth, noted);
        let runs = flight.order.len();
        for (place, &at) in flight.order.iter().enumerate() {
            let Some(list) = flight.lists.get(at).map(crate::list::Detached::host) else {
                continue;
            };
            // Copied out so the lock is let go before anything is said.
            let pipelines = list
                .pipelines
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            #[cfg(feature = "diagnostics")]
            let notes = list.notes.lock().unwrap_or_else(|p| p.into_inner());
            #[cfg(feature = "diagnostics")]
            let tally = format!("{} noted commands, ", notes.len());
            #[cfg(not(feature = "diagnostics"))]
            let tally = "";
            say(format_args!(
                "{what}: submission {} on the {} queue at fence {}, list {at} (runs {} of \
                 {runs}): {tally}pipelines {pipelines:?}",
                flight.number,
                crate::queues::name(flight.queue),
                flight.fence,
                place + 1,
            ));
            #[cfg(feature = "diagnostics")]
            if nth < noted {
                for (text, _) in notes.iter().take(400) {
                    let shown = leading_chars(text, 6000);
                    say(format_args!(
                        "{what}: submission {}, list {at}, command {shown}",
                        flight.number,
                    ));
                }
            }
        }
    }
}

/// At most the first `most` characters of `text`.
#[cfg(feature = "diagnostics")]
fn leading_chars(text: &str, most: usize) -> &str {
    match text.char_indices().nth(most) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

/// Diagnostics: says what the line still holds when a card wait runs long
/// ([`wait_card`]): the flights the card has not finished, with their
/// lists' pipelines and queues, and the commands the oldest one noted
/// (each host queue runs its flights in order, so the card is busy in that
/// one or in the other queue's oldest).
#[cfg(feature = "diagnostics")]
fn say_unfinished() {
    let held = line();
    let pending = flights_of(&held);
    match pending.as_slice() {
        [] => tracing::warn!("not finished: the line holds no flight"),
        all => say_flights(all, "not finished", 1, false),
    }
}

/// Diagnostics: the rest of a card wait that already ran long, in slices
/// of a second, ending the run if the host device was removed meanwhile.
/// With vkd3d-proton's fault report or breadcrumbs on (`VKD3D_CONFIG=fault`
/// or `breadcrumbs`) a removed device leaves its fences where they were
/// (`d3d12_device_removed_unblocks_fences` in its `command.c`), so the wait
/// would never end otherwise.
#[cfg(feature = "diagnostics")]
pub(super) fn wait_long(card_event: HANDLE, waiter: &str) {
    use windows::Win32::Foundation::WAIT_TIMEOUT;
    // SAFETY: `card_event` is a live event handle the host made.
    while unsafe { WaitForSingleObject(card_event, 1000) } == WAIT_TIMEOUT {
        let Some(host) = host() else { continue };
        // SAFETY: a query with no arguments.
        if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
            end_on_gpu_failure(format_args!(
                "host GPU device removed during a card wait by {waiter}"
            ));
        }
    }
}

/// Waits until the card sets `event` (at a fence value). The wait is noted
/// for the stall diagnostic. In diagnostics builds a wait past 10 s is
/// reported once, with the unfinished flights, and again when it ends, so
/// a title that stops presenting shows whether the card is what it waits
/// on (a shader that never ends, a fence nobody signals); a removed device
/// found after that ends the run ([`wait_long`]).
pub(super) fn wait_card(card_event: HANDLE, waiter: &'static str) {
    let _waiting = crate::stall::doing(crate::stall::Doing::CardWait, 0);
    #[cfg(feature = "diagnostics")]
    {
        use windows::Win32::Foundation::WAIT_TIMEOUT;
        let began = std::time::Instant::now();
        // SAFETY: `card_event` is a live event handle the host made.
        let first = unsafe { WaitForSingleObject(card_event, 10_000) };
        if first != WAIT_TIMEOUT {
            return;
        }
        tracing::warn!(waiter, "card wait still going after 10 s");
        say_unfinished();
        wait_long(card_event, waiter);
        tracing::warn!(
            waiter,
            waited_ms = began.elapsed().as_millis() as u64,
            "card wait finished in the end"
        );
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = waiter;
        // SAFETY: `card_event` is a live event handle the host made.
        unsafe { WaitForSingleObject(card_event, INFINITE) };
    }
}
