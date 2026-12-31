//! Making the host device: the one D3D12 device, its queues and fences, and
//! the switches that must be thrown before it exists (the debug layer,
//! device-removed data, the capture tools) or right after (sampler priming,
//! shader-model facts, the driver's background shader work).
//!
//! The adapter is the first high-performance hardware adapter whose device
//! has what the layer's barriers need ([`enhanced_barriers`]). Hybrid laptops
//! list the integrated GPU too, and some of those lack enhanced barriers; the
//! system's default adapter is the last resort.

use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::CreateEventW;
use windows::core::{Error, Interface, w};

use super::{Host, dred_on, on_wine};

/// PCI vendor id of NVIDIA.
const NVIDIA: u32 = 0x10de;

/// The host GPU, made by the first [`host`] call. It holds `None` when no
/// device could be made, and the run goes on without one: no list executes.
static CELL: OnceLock<Option<Host>> = OnceLock::new();

/// What a cell of this shape holds, without filling it.
pub(crate) fn initialized<T>(slot: &OnceLock<Option<T>>) -> Option<&T> {
    slot.get()?.as_ref()
}

/// The host if some earlier caller made it. For readers of optional
/// counters (telemetry), which must not make a D3D12 device to read them.
#[allow(dead_code)]
pub(crate) fn host_if_made() -> Option<&'static Host> {
    initialized(host_slot())
}

/// The cell itself, for code that waits on it or checks it in place.
pub(crate) fn host_slot() -> &'static OnceLock<Option<Host>> {
    &CELL
}

/// The host GPU, made on the first call.
pub(crate) fn host() -> Option<&'static Host> {
    let made = CELL.get_or_init(|| {
        create()
            .inspect_err(|error| {
                tracing::error!(%error, "host device: none could be made, so no command list will run");
            })
            .ok()
    });
    made.as_ref()
}

/// Makes the device and everything [`Host`] holds from the start.
pub(super) fn create() -> windows::core::Result<Host> {
    pegasus_core::sim::log_if_active_once();

    // These three must come before the device: vkd3d-proton reads its
    // options when the device is made, PIX hooks that making, and Aftermath
    // ignores devices that were made before it was switched on.
    crate::pipeline::set_up_cache_env();
    crate::pix::load();
    #[cfg(feature = "aftermath")]
    crate::aftermath::enable();

    let debug = switch_debug_layer();
    if dred_on() {
        force_removed_data();
    }
    note_capture_tools();

    let device: ID3D12Device = create_host_device()?;
    crate::pipeline::samplers::prime(&device);
    #[cfg(feature = "aftermath")]
    crate::aftermath::initialize(&device);
    // The driver's background recompiles ("D3D Background Thread"s) were
    // measured once: frames of 1,000-1,200 ms while they ran, 830-950 ms
    // after. Whether the card then runs slower code is unknown, so they are
    // only switched off by [`quiet_background_work`] below.
    tell_shader_model(&device);

    // The debug layer's message queue, read when a submission fails.
    let messages = if debug {
        device.cast::<ID3D12InfoQueue>().ok()
    } else {
        None
    };
    crate::agility12::init(&device);
    crate::hyperion_dstorage::init_global(&device);
    crate::hyperion_pieces::init_global(&device);

    let graphics_queue = make_queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT)?;
    let (present_queue, present_prio) = make_present_queue(&device)?;
    let compute_queue = make_queue(&device, crate::queues::compute_type())?;
    let compute_kind = match crate::queues::compute_is_true_compute() {
        true => "D3D12_COMMAND_LIST_TYPE_COMPUTE",
        false => "D3D12_COMMAND_LIST_TYPE_DIRECT",
    };
    tracing::info!(
        compute_queue = compute_kind,
        present_priority = present_prio,
        "host queues: graphics, dedicated present, and compute queues are made"
    );
    let graphics_fence = make_fence(&device)?;
    let present_sync_fence = make_fence(&device)?;
    let compute_fence = make_fence(&device)?;
    let copy_line = make_queue(&device, D3D12_COMMAND_LIST_TYPE_COPY)?;
    super::name(&graphics_queue, || "Pegasus MAIN".into());
    super::name(&present_queue, || "Pegasus PRESENT".into());
    super::name(&compute_queue, || "Pegasus COMPUTE".into());
    super::name(&copy_line, || "Pegasus COPY".into());
    let copy_signal = make_fence(&device)?;
    let tiles_signal = make_fence(&device)?;
    // SAFETY: an unnamed auto-reset event, not yet signalled.
    let event = unsafe { CreateEventW(None, false, false, None) }?;
    // SAFETY: a plain query of the device.
    let rtv_size =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) };

    let adapter = adapter_of(&device);
    // SAFETY: a plain query of a live adapter.
    let adapter_desc = adapter
        .as_ref()
        .and_then(|found| unsafe { found.GetDesc1() }.ok());
    let nvidia = adapter_desc
        .as_ref()
        .is_some_and(|said| said.VendorId == NVIDIA);
    super::adapter::init_gpu_family(adapter_desc.as_ref());
    pegasus_shader::emit::set_host_nvidia(nvidia);
    pegasus_framegraph::set_host_nvidia(nvidia);
    crate::omnissiah_rt_plugins::init_from_env();
    if nvidia {
        let float_bits = pegasus_shader::emit::host_float_bits();
        if float_bits != 0 {
            tracing::info!(
                bits = format_args!("{float_bits:#x}"),
                "host device: Blackwell float forms are on (PEGASUS_HOST_FLOAT)"
            );
        }
    }
    quiet_background_work(&device, nvidia);

    tracing::info!("host device: made");
    Ok(Host {
        device,
        queues: [graphics_queue, compute_queue],
        present_queue,
        present_sync_fence,
        present_sync_seq: AtomicU64::new(0),
        fences: [graphics_fence, compute_fence],
        submitted: Mutex::new([0, 0]),
        signalled: [const { AtomicU64::new(0) }; 2],
        waited: Mutex::new([0, 0]),
        waited_mirror: [const { AtomicU64::new(0) }; 2],
        ordered: [const { AtomicU64::new(0) }; 2],
        sends_made: AtomicBool::new(false),
        sends_at: AtomicU64::new(0),
        copy_queue: copy_line,
        copy_fence: copy_signal,
        copy_sent: AtomicU64::new(0),
        copy_waited: [const { AtomicU64::new(0) }; 2],
        tiles_fence: tiles_signal,
        tiles_sent: AtomicU64::new(0),
        tiles_waited: AtomicU64::new(0),
        event,
        rtv_size,
        messages,
        presenter: Mutex::new(None),
        pix_queue_events: std::array::from_fn(|_| Mutex::default()),
        adapter,
    })
}

/// Turns the D3D12 debug layer on under `PEGASUS_D3D12_DEBUG`, in release
/// builds too: some faults only show at a release build's frame times.
/// With `PEGASUS_D3D12_GBV` as well, GPU-based validation names the command
/// behind an out-of-range heap index instead of a page fault; its state
/// tracking stays off, since directly indexed textures are never
/// transitioned. Says whether the layer was asked for.
fn switch_debug_layer() -> bool {
    if pegasus_core::env::var_os("PEGASUS_D3D12_DEBUG").is_none() {
        return false;
    }
    let mut layer: Option<ID3D12Debug> = None;
    // SAFETY: fills `layer` with the runtime's debug interface.
    match unsafe { D3D12GetDebugInterface(&mut layer) } {
        // SAFETY: a live debug interface, before any device exists.
        Ok(()) => layer.iter().for_each(|l| unsafe { l.EnableDebugLayer() }),
        Err(error) => {
            tracing::warn!(%error, "D3D12 debug layer: the runtime has none (PEGASUS_D3D12_DEBUG)")
        }
    }
    if pegasus_core::env::var_os("PEGASUS_D3D12_GBV").is_none() {
        return true;
    }
    let Some(layer) = &layer else {
        return true;
    };
    // SAFETY: both are plain switches on the live debug interface.
    unsafe {
        if let Ok(gbv) = layer.cast::<ID3D12Debug1>() {
            gbv.SetEnableGPUBasedValidation(true);
        }
        if let Ok(flags) = layer.cast::<ID3D12Debug2>() {
            flags.SetGPUBasedValidationFlags(
                D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
            );
        }
    }
    tracing::debug!("D3D12 debug layer: GPU-based validation is on (PEGASUS_D3D12_GBV)");
    true
}

/// Device-removed data, forced on before the device is made: the runtime
/// then keeps each list's commands and the faulting address, which
/// `removal` reads once the device is lost.
fn force_removed_data() {
    let mut settings: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
    // SAFETY: fills `settings` with the runtime's interface, if it has one.
    if unsafe { D3D12GetDebugInterface(&mut settings) }.is_err() {
        return;
    }
    if let Some(settings) = settings {
        // SAFETY: plain switches on a live interface.
        unsafe {
            settings.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            settings.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        }
    }
}

/// Tells `crate::pix` that a capture tool is in the process: PIX may have
/// launched it with its GPU capturer loaded, or with the timing capturer.
/// Neither exists under Wine, where the modules are not looked for.
fn note_capture_tools() {
    if on_wine() {
        return;
    }
    // SAFETY: looks up modules already loaded, by name; loads nothing.
    let loaded = |module| unsafe { GetModuleHandleW(module) }.is_ok();
    let gpu_capture = crate::pix::capturing() || loaded(w!("WinPixGpuCapturer.dll"));
    if gpu_capture || loaded(w!("WinPixTimingCapturer.dll")) {
        crate::pix::mark_attached();
    }
}

/// Hands the shader emitter the device's wave width range (NVIDIA runs 32
/// lanes, so the console's 64-lane compute programs keep their cross-lane
/// work within 32-lane halves) and whether SM 6.2 16-bit operations are
/// native.
fn tell_shader_model(device: &ID3D12Device) {
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    if ask_feature(device, D3D12_FEATURE_D3D12_OPTIONS1, &mut waves) {
        tracing::info!(
            min = waves.WaveLaneCountMin,
            max = waves.WaveLaneCountMax,
            "host device: lanes per wave"
        );
        if waves.WaveLaneCountMin != 0 {
            pegasus_shader::emit::set_host_min_wave(waves.WaveLaneCountMin);
        }
        pegasus_shader::emit::set_host_max_wave(waves.WaveLaneCountMax);
    }
    let mut halves = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    let native_16bit = ask_feature(device, D3D12_FEATURE_D3D12_OPTIONS4, &mut halves)
        && halves.Native16BitShaderOpsSupported.as_bool();
    tracing::info!(
        native_16bit,
        "host device: native 16-bit shader operations (SM 6.2)"
    );
    pegasus_shader::emit::set_host_native_16bit(native_16bit);
}

/// Asks the device about `feature` into `answer`; whether it answered.
pub(super) fn ask_feature<T>(
    device: &ID3D12Device,
    feature: D3D12_FEATURE,
    answer: &mut T,
) -> bool {
    let bytes = size_of::<T>() as u32;
    // SAFETY: `answer` is the structure `feature` fills, `bytes` long.
    unsafe { device.CheckFeatureSupport(feature, std::ptr::from_mut(answer).cast(), bytes) }.is_ok()
}

fn make_queue(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
) -> windows::core::Result<ID3D12CommandQueue> {
    let wanted = D3D12_COMMAND_QUEUE_DESC {
        Type: kind,
        ..Default::default()
    };
    // SAFETY: a plain creation from a filled description.
    unsafe { device.CreateCommandQueue(&wanted) }
}

fn make_present_queue(
    device: &ID3D12Device,
) -> windows::core::Result<(ID3D12CommandQueue, &'static str)> {
    let high_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
        ..Default::default()
    };
    // SAFETY: plain queue creation; gracefully falls back to NORMAL if a driver rejects HIGH.
    match unsafe { device.CreateCommandQueue(&high_desc) } {
        Ok(q) => Ok((q, "high")),
        Err(_) => Ok((
            make_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT)?,
            "normal",
        )),
    }
}

fn make_fence(device: &ID3D12Device) -> windows::core::Result<ID3D12Fence> {
    // SAFETY: a plain creation, starting at 0.
    unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
}

/// The DXGI adapter the device was made on, found by its LUID, for the
/// memory and vendor queries (`super::adapter`).
fn adapter_of(device: &ID3D12Device) -> Option<IDXGIAdapter3> {
    // SAFETY: a plain factory, and a lookup of a live device's own LUID.
    unsafe {
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        factory
            .EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid())
            .ok()
    }
}

/// Stops the driver recompiling shaders on the runtime's background threads
/// (3-5 cores busy in `nvgpucomp64.dll` during play), while its implicit
/// shader cache stays on so pipelines it has seen still load quickly. On
/// by default on NVIDIA, off elsewhere; see [`resolve_d3d_bg_opt`] for
/// `PEGASUS_D3D_BG_OPT`.
fn quiet_background_work(device: &ID3D12Device, nvidia: bool) {
    let asked = pegasus_core::env::var("PEGASUS_D3D_BG_OPT").ok();
    let (no_background, no_cache) = resolve_d3d_bg_opt(asked.as_deref(), nvidia);
    if !no_background {
        return;
    }
    // SAFETY: plain switches on interfaces of the live device.
    let background = device.cast::<ID3D12Device6>().and_then(|device| unsafe {
        device.SetBackgroundProcessingMode(
            D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            D3D12_MEASUREMENTS_ACTION_DISCARD_PREVIOUS,
            None,
            None,
        )
    });
    let implicit_caches = D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER
        | D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CONVERSIONS;
    // SAFETY: as above.
    let cache = no_cache.then(|| {
        device.cast::<ID3D12Device9>().and_then(|device| unsafe {
            device.ShaderCacheControl(implicit_caches, D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE)
        })
    });
    tracing::info!(
        bg_processing = ?background,
        shader_cache_control = ?cache,
        "host device: the driver's background shader work is switched off (PEGASUS_D3D_BG_OPT)"
    );
}

/// `PEGASUS_D3D_BG_OPT` read as (stop background work, stop the implicit
/// cache too). `0`, `off` and `false` leave it on everywhere; `1`, `on` and
/// `true` stop it everywhere; `2` and `nocache` also stop the cache (for
/// diagnosing only). Case and surrounding blanks do not matter. Anything
/// else, or nothing, stops background work on NVIDIA alone.
pub(super) fn resolve_d3d_bg_opt(raw: Option<&str>, nvidia: bool) -> (bool, bool) {
    let word = raw
        .map(|text| text.trim().to_ascii_lowercase())
        .unwrap_or_default();
    match word.as_str() {
        "2" | "nocache" => (true, true),
        "1" | "on" | "true" => (true, false),
        "0" | "off" | "false" => (false, false),
        _ => (nvidia, false),
    }
}

/// The first high-performance hardware adapter whose device passes
/// [`enhanced_barriers`], else the system's default adapter if its device
/// does. Each adapter's outcome is logged.
fn create_host_device() -> windows::core::Result<ID3D12Device> {
    // SAFETY: a plain factory; the adapters it lists are live.
    let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok();
    let by_preference = factory.iter().flat_map(|factory| {
        (0u32..).map_while(move |index| {
            // SAFETY: as above.
            let adapter = unsafe {
                factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    index,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            };
            adapter
                .ok()
                .map(|adapter| Candidate::of(adapter, index + 1))
        })
    });
    first_capable(
        by_preference,
        Candidate::is_software,
        Candidate::try_device,
        default_device,
    )
}

/// Picks the first of `adapters`, skipping those `skip` names, for which
/// `try_one` gives a device; else `fallback`'s. Adapters are tried one at a
/// time and none after the first that passes. When the fallback fails too,
/// the last adapter's refusal is the error, being the more telling one.
fn first_capable<A, D, E>(
    adapters: impl Iterator<Item = A>,
    skip: impl Fn(&A) -> bool,
    mut try_one: impl FnMut(A) -> Result<D, E>,
    fallback: impl FnOnce() -> Result<D, E>,
) -> Result<D, E> {
    let mut refusal = None;
    for adapter in adapters.filter(|adapter| !skip(adapter)) {
        match try_one(adapter) {
            Ok(device) => return Ok(device),
            Err(why) => refusal = Some(why),
        }
    }
    fallback().map_err(|why| refusal.unwrap_or(why))
}

/// An adapter offered by the factory, with what its description says.
struct Candidate {
    adapter: IDXGIAdapter1,
    desc: Option<DXGI_ADAPTER_DESC1>,
    /// The description's name, or the adapter's place counted from 1.
    shown_as: String,
}

impl Candidate {
    fn of(adapter: IDXGIAdapter1, place: u32) -> Candidate {
        // SAFETY: a plain query of a live adapter.
        let described = unsafe { adapter.GetDesc1() }.ok();
        let shown_as = match &described {
            Some(said) => super::adapter::description_text(&said.Description),
            None => format!("adapter #{place}"),
        };
        Candidate {
            adapter,
            desc: described,
            shown_as,
        }
    }

    /// Microsoft's software rasterizer and the like. An adapter without a
    /// description is tried.
    fn is_software(&self) -> bool {
        self.desc
            .is_some_and(|desc| desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0)
    }

    /// The adapter's device, if it has what the layer needs; says which.
    fn try_device(self) -> windows::core::Result<ID3D12Device> {
        let mut made: Option<ID3D12Device> = None;
        // SAFETY: a live hardware adapter, at the layer's feature level.
        let created =
            unsafe { D3D12CreateDevice(&self.adapter, D3D_FEATURE_LEVEL_12_0, &mut made) }
                .and_then(|()| made.ok_or_else(Error::empty))
                .map_err(|error| (error, "no D3D12 device"));
        let checked = created.and_then(|device| match enhanced_barriers(&device) {
            Ok(()) => Ok(device),
            Err(error) => Err((error, "no enhanced barriers")),
        });
        let vendor = format!("{:#06x}", self.desc.map_or(0, |d| d.VendorId));
        let vram_mb = self.desc.map_or(0, |d| {
            pegasus_core::sim::clamp_vram_dedicated(d.DedicatedVideoMemory as u64) >> 20
        });
        let adapter = &self.shown_as;
        match checked {
            Ok(chosen) => {
                tracing::info!(%adapter, %vendor, vram_mb, "host device: high-performance adapter chosen");
                Ok(chosen)
            }
            Err((error, why)) => {
                tracing::info!(%adapter, %vendor, vram_mb, %error, "host device: adapter passed over, {why}");
                Err(error)
            }
        }
    }
}

/// The device on the system's default adapter, held to the same test.
fn default_device() -> windows::core::Result<ID3D12Device> {
    let mut made: Option<ID3D12Device> = None;
    // SAFETY: the default adapter, at the layer's feature level.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut made) }?;
    let device = made.ok_or_else(Error::empty)?;
    enhanced_barriers(&device).map(|()| device)
}

/// Checks what the layer's barriers need of a device, in this order:
/// enhanced barriers (`D3D12_OPTIONS12`); `ID3D12Device10`, which makes a
/// title texture in the layout the title names; and command lists that can
/// be cast to `ID3D12GraphicsCommandList7`, the interface with `Barrier`.
/// Every barrier group of the title and every wait of the layer is recorded
/// as an enhanced barrier (`crate::barriers`). The error says what is missing.
fn enhanced_barriers(candidate: &ID3D12Device) -> windows::core::Result<()> {
    let mut twelve = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    if !(ask_feature(candidate, D3D12_FEATURE_D3D12_OPTIONS12, &mut twelve)
        && twelve.EnhancedBarriersSupported.as_bool())
    {
        let refusal = lacks("D3D12 enhanced barriers (D3D12_OPTIONS12)");
        return Err(Error::new(DXGI_ERROR_UNSUPPORTED, refusal));
    }
    let layouts = candidate.cast::<ID3D12Device10>();
    layouts.map_err(missing(
        "ID3D12Device10 (textures made in a barrier layout)",
    ))?;
    let probe = crate::allocators::closed_list(crate::allocators::DIRECT, candidate)?;
    let recorder = probe.cast::<ID3D12GraphicsCommandList7>();
    recorder.map_err(missing(
        "ID3D12GraphicsCommandList7 lists (they record enhanced barriers)",
    ))?;
    Ok(())
}

/// The refusal text for a device without `what`.
fn lacks(what: &str) -> String {
    format!("the layer needs {what} and the host device does not have it")
}

/// Turns a failed cast into a refusal naming `what`, with the cast's code.
fn missing(what: &'static str) -> impl Fn(Error) -> Error {
    move |error| Error::new(error.code(), lacks(what))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::{first_capable, resolve_d3d_bg_opt};

    #[test]
    fn takes_the_first_adapter_that_passes_and_tries_no_more() {
        let tried = Cell::new(Vec::new());
        let note = |n: u32| {
            let mut t = tried.take();
            t.push(n);
            tried.set(t);
        };
        let picked = first_capable(
            [1u32, 2, 3, 4].into_iter(),
            |&n| n == 1,
            |n| {
                note(n);
                if n >= 3 { Ok(n * 10) } else { Err(n) }
            },
            || Ok::<u32, u32>(99),
        );
        assert_eq!(picked, Ok(30));
        assert_eq!(tried.take(), [2, 3]);
    }

    #[test]
    fn falls_back_to_the_default_and_keeps_the_last_refusal() {
        let all_fail = |n: u32| Err::<u32, u32>(n);
        assert_eq!(
            first_capable([5u32, 6].into_iter(), |_| false, all_fail, || Ok(7)),
            Ok(7)
        );
        assert_eq!(
            first_capable([5u32, 6].into_iter(), |_| false, all_fail, || Err(8)),
            Err(6)
        );
        // Skipped adapters leave no refusal behind.
        assert_eq!(
            first_capable([5u32, 6].into_iter(), |_| true, all_fail, || Err(8)),
            Err(8)
        );
        assert_eq!(
            first_capable(std::iter::empty::<u32>(), |_| false, all_fail, || Err(8)),
            Err(8)
        );
    }

    #[test]
    fn the_fallback_runs_only_when_no_adapter_passes() {
        let called = Cell::new(false);
        let fallback = || {
            called.set(true);
            Ok::<u32, u32>(0)
        };
        assert_eq!(
            first_capable([1u32].into_iter(), |_| false, Ok, fallback),
            Ok(1)
        );
        assert!(!called.get());
    }

    #[test]
    fn d3d_bg_opt_defaults_to_nvidia_only_and_respects_overrides() {
        assert_eq!(resolve_d3d_bg_opt(None, true), (true, false));
        assert_eq!(resolve_d3d_bg_opt(None, false), (false, false));
        assert_eq!(resolve_d3d_bg_opt(Some(""), false), (false, false));
        for off in ["0", "off", "OFF", "false", " False "] {
            assert_eq!(resolve_d3d_bg_opt(Some(off), true), (false, false), "{off}");
            assert_eq!(
                resolve_d3d_bg_opt(Some(off), false),
                (false, false),
                "{off}"
            );
        }
        for on in ["1", "on", "ON", "true", " True "] {
            assert_eq!(resolve_d3d_bg_opt(Some(on), true), (true, false), "{on}");
            assert_eq!(resolve_d3d_bg_opt(Some(on), false), (true, false), "{on}");
        }
        for nocache in ["2", "nocache", "NOCACHE", " 2 "] {
            assert_eq!(
                resolve_d3d_bg_opt(Some(nocache), true),
                (true, true),
                "{nocache}"
            );
            assert_eq!(
                resolve_d3d_bg_opt(Some(nocache), false),
                (true, true),
                "{nocache}"
            );
        }
    }

    #[test]
    fn looking_at_the_cell_leaves_it_empty() {
        let slot = std::sync::OnceLock::<Option<u8>>::new();
        assert_eq!(super::initialized(&slot), None);
        assert_eq!(slot.get(), None);
        assert!(slot.set(Some(7)).is_ok());
        assert_eq!(super::initialized(&slot), Some(&7));
    }
}
