//! The host's objects for copies kept in the card's memory: the compare
//! pass with its lists and result area ([`CardWork`]), the optional fetch
//! of flagged pieces inside a flight ([`CardInflight`]), and the relay's own
//! fetch list ([`RelayFetch`]). Also the bookkeeping of the result area
//! between plans: how full it is, and a plan's lists given back.

use std::sync::{OnceLock, PoisonError};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_FENCE_FLAG_NONE, D3D12_SHADER_BYTECODE, ID3D12Fence,
    ID3D12PipelineState, ID3D12RootSignature,
};
use windows::Win32::System::Threading::CreateEventW;
use windows::core::{Error, PCSTR, Result, s};

// Through `host`'s own imports, which these items are named by.
use super::card_plan::{CARD_WORK, CardPlan, inflight_fetch};
use super::relay::RelayFetch;
use super::{
    CARD_COMPARE_WIDE, CARD_FETCH, CardInflight, CardWork, Host, INFLIGHT_FETCH_BYTES,
    INFLIGHT_SLOT, compare_pass_layout, fetch_pass_layout, inflight_slots, name, sending_ahead,
};
use crate::hostmem::HostPool;
use crate::queues;

/// Bytes of the compare's result area: one bit per 32-byte piece, so a
/// megabyte covers 16 GB of declared ranges in one submission.
const RESULT_BYTES: u64 = 1 << 20;

/// The bytes a blob holds.
///
/// # Safety
/// The blob must be alive for the slice's use.
unsafe fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob owns that many bytes at that address.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

/// Compiles one of the layer's compute shaders (entry `main`, shader model
/// 5.1). With `report`, the compiler's messages are asked for and logged if
/// it fails.
fn compile(source: &str, label: PCSTR, report: bool) -> Result<ID3DBlob> {
    let mut blob: Option<ID3DBlob> = None;
    let mut said: Option<ID3DBlob> = None;
    // SAFETY: the source and the names outlive the call; the out pointers
    // are ours.
    let outcome = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            label,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut blob,
            if report { Some(&mut said) } else { None },
        )
    };
    if let Err(failure) = outcome {
        if let Some(said) = said {
            // SAFETY: `said` lives through the use.
            let text = unsafe { blob_bytes(&said) };
            tracing::warn!(
                "card compare: its shader did not compile: {}",
                String::from_utf8_lossy(text)
            );
        }
        return Err(failure);
    }
    blob.ok_or_else(Error::empty)
}

/// A value the host could not make, as an error with no code.
fn made<T>(value: Option<T>) -> Result<T> {
    value.ok_or_else(Error::empty)
}

impl Host {
    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare), made the first time this is asked. A copy is
    /// kept in the card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static MADE: OnceLock<bool> = OnceLock::new();
        *MADE.get_or_init(|| {
            let work = self.make_card_work();
            let ok = work.is_ok();
            match work {
                Ok(work) => *CARD_WORK.lock().unwrap_or_else(PoisonError::into_inner) = Some(work),
                Err(why) => tracing::warn!(
                    error = %why,
                    "copies in the card's memory: off; the compare pass could not be made"
                ),
            }
            ok
        })
    }

    /// A compute pipeline of `shader` under `root`.
    fn compute_pipeline(
        &self,
        shader: &ID3DBlob,
        root: &ID3D12RootSignature,
    ) -> Result<ID3D12PipelineState> {
        // SAFETY: the blob is alive through the call; the description
        // borrows the root signature without taking a reference to it.
        unsafe {
            let bytecode = blob_bytes(shader);
            let description = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                CS: D3D12_SHADER_BYTECODE {
                    BytecodeLength: bytecode.len(),
                    pShaderBytecode: bytecode.as_ptr().cast(),
                },
                pRootSignature: std::mem::transmute_copy(root),
                ..Default::default()
            };
            self.device.CreateComputePipelineState(&description)
        }
    }

    /// The compare pass: its shader, its result area (read back by the
    /// CPU), its root signature and pipeline, then its lists (one to bring
    /// card copies up to date, one compare list per host queue, one fetch),
    /// and last the fetch inside flights if that is switched on.
    fn make_card_work(&self) -> Result<CardWork> {
        let shader = compile(CARD_COMPARE_WIDE, s!("card compare"), true)?;
        let (results, mapped) = made(self.shared_buffer(HostPool::ReadBack, RESULT_BYTES))?;
        name(&results, || "card compare results".into());
        let layout = compare_pass_layout(&self.device)?;
        let pso = self.compute_pipeline(&shader, &layout)?;
        let ours = || made(self.own_pair());
        let sync = vec![ours()?];
        let graphics_check = vec![ours()?];
        let compute_check = vec![made(self.own_pair_for(queues::compute_type()))?];
        let fetch = ours()?;
        let inflight = if inflight_fetch() {
            self.make_card_inflight(RESULT_BYTES)
        } else {
            None
        };
        Ok(CardWork {
            sync,
            check: [graphics_check, compute_check],
            fetch,
            root: layout,
            pso,
            differs: (results, mapped as usize, RESULT_BYTES),
            fetched: None,
            taken: 0,
            out: 0,
            inflight,
        })
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (the pieces are then fetched after their flight lands) if its shader
    /// or its memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        let attempt = || -> Result<CardInflight> {
            let shader = compile(CARD_FETCH, s!("card fetch in flight"), false)?;
            let slot_count = inflight_slots(INFLIGHT_FETCH_BYTES);
            // The tickets: a counter, then one per result dword.
            let ticket_bytes = 4 + results;
            let (tickets, tickets_mapped) =
                made(self.shared_buffer(HostPool::ReadBack, ticket_bytes))?;
            name(&tickets, || "card fetch in flight: tickets".into());
            let (pieces, pieces_mapped) = made(
                self.shared_buffer(HostPool::ReadBack, u64::from(slot_count) * INFLIGHT_SLOT),
            )?;
            name(&pieces, || "card fetch in flight: pieces".into());
            // SAFETY: the mapping starts with the counter, and nothing of
            // ours has used it on the card yet.
            unsafe { tickets_mapped.cast::<u32>().write_volatile(0) };
            let layout = fetch_pass_layout(&self.device)?;
            let pso = self.compute_pipeline(&shader, &layout)?;
            Ok(CardInflight {
                root: layout,
                pso,
                table: (tickets, tickets_mapped as usize, ticket_bytes),
                fetched: (pieces, pieces_mapped as usize, slot_count),
                landed: 0,
                brought: Vec::new(),
            })
        };
        let outcome = attempt();
        if let Err(why) = &outcome {
            tracing::warn!(
                error = %why,
                "card copies' pieces: no fetch inside flights; they are fetched after their flight lands"
            );
        }
        let inflight = outcome.ok()?;
        tracing::debug!(
            slots = inflight.fetched.2,
            "card copy pieces: the flagged ones are read back within their own flights"
        );
        Some(inflight)
    }

    /// With [`sending_ahead`]: whether plans in the air hold over an eighth of the
    /// compare's result area (counted in dwords against its bytes). The
    /// area starts again from its beginning only when no plan is out, so
    /// the caller lets the flights land first.
    pub(super) fn card_results_low(&self) -> bool {
        let work = CARD_WORK.lock().unwrap_or_else(PoisonError::into_inner);
        match work.as_ref() {
            Some(work) => work.differs.2 < u64::from(work.taken) * 8,
            None => false,
        }
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists go back for the next plan. Without
    /// the relay nothing of ours is then on the card, so the result area
    /// starts from its beginning again; with it, only once no plan is out.
    pub(super) fn card_done(&self, plan: CardPlan) {
        let mut guard = CARD_WORK.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(area) = guard.as_mut() else {
            return;
        };
        let on = plan.queue;
        for (compare, list) in plan.lists {
            let pool = if compare {
                &mut area.check[on]
            } else {
                &mut area.sync
            };
            pool.push(list);
        }
        area.out = area.out.saturating_sub(1);
        if !sending_ahead() || area.out == 0 {
            area.taken = 0;
        }
    }

    /// The relay's own list, fence and event for [`Host::relay_card_back`].
    pub(super) fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let pair = self.own_pair()?;
        // SAFETY: plain objects of our own.
        let signal: ID3D12Fence =
            unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        // SAFETY: an unnamed auto-reset event, not signalled.
        let event = unsafe { CreateEventW(None, false, false, None) }.ok()?;
        Some(RelayFetch {
            list: pair,
            fence: signal,
            event,
            sent: 0,
            buffer: None,
        })
    }
}
