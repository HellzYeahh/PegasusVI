//! Optional abilities of the host device that callers ask about after it
//! exists: mesh shaders, relaxed format casting, the depth bounds test, and
//! the newer device interface that makes a resource with its first layout.
//! Each is asked of the driver once, on first use, and the answer kept for
//! the run (the host device is made once and never replaced).

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Host;
use super::device::ask_feature;

/// The device interface whose creation calls take a first layout.
type Newer = ID3D12Device10;

/// What [`Host::format_casting`] keeps from its one probe.
struct Casting {
    /// The newer interface, kept only when relaxed casting is there.
    usable: Option<Newer>,
    /// Whether the driver allows relaxed casting.
    relaxed: bool,
    /// Whether the device has the newer interface at all.
    has_interface: bool,
}

impl Host {
    /// Whether translated mesh shaders can run here: they need a mesh
    /// shader tier and shader model 6.6 together. Logged the first time.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static ANSWER: OnceLock<bool> = OnceLock::new();
        *ANSWER.get_or_init(|| {
            let mut seven = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // The model query is given the highest model we know of and
            // lowers it to the highest the driver has.
            let mut highest = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // The model is asked only once the options have answered.
            let answered = ask_feature(&self.device, D3D12_FEATURE_D3D12_OPTIONS7, &mut seven)
                && ask_feature(&self.device, D3D12_FEATURE_SHADER_MODEL, &mut highest);
            let tier = seven.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
            let model = highest.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            let runs = answered && tier && model;
            tracing::info!(supported = runs, "host device: mesh shaders");
            runs
        })
    }

    /// Relaxed format casting (`RelaxedFormatCastingSupported` in the
    /// twelfth options), which lets a texture be viewed in formats outside
    /// its family (`crate::formatviews`). Gives the device as
    /// `ID3D12Device10` only where the casting is there, then whether it is,
    /// then whether the device has that interface at all. The driver is
    /// asked before the interface is looked for, both on the first call.
    pub(crate) fn format_casting(&self) -> (Option<&'static Newer>, bool, bool) {
        static CASTING: OnceLock<Casting> = OnceLock::new();
        let kept = CASTING.get_or_init(|| {
            let mut twelve = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let relaxed = ask_feature(&self.device, D3D12_FEATURE_D3D12_OPTIONS12, &mut twelve)
                && twelve.RelaxedFormatCastingSupported.as_bool();
            let newer = self.device.cast::<Newer>().ok();
            Casting {
                has_interface: newer.is_some(),
                usable: if relaxed { newer } else { None },
                relaxed,
            }
        });
        (kept.usable.as_ref(), kept.relaxed, kept.has_interface)
    }

    /// The device as `ID3D12Device10`, whose calls make a texture with its
    /// first layout (`crate::resource`, `host_texture`). Looked up once.
    pub(crate) fn device10(&self) -> Option<&'static Newer> {
        static NEWER: OnceLock<Option<Newer>> = OnceLock::new();
        NEWER
            .get_or_init(|| self.device.cast::<Newer>().ok())
            .as_ref()
    }

    /// Whether the card has the depth bounds test (second options). Logged
    /// the first time.
    pub(crate) fn depth_bounds(&self) -> bool {
        static ANSWER: OnceLock<bool> = OnceLock::new();
        *ANSWER.get_or_init(|| {
            let mut two = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            let bounds = ask_feature(&self.device, D3D12_FEATURE_D3D12_OPTIONS2, &mut two)
                && two.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported = bounds, "host device: depth bounds test");
            bounds
        })
    }
}
