//! Main gameplay director, retail 1.0.2.1. The title already projects with
//! output aspect (+875AA0 -> +87531B -> +51D15D0 -> +4FA242D). Only its
//! separate gameplay frustum still asks the shared 4:3 / 16:9 selector.

use std::sync::OnceLock;

use anyhow::{Result, ensure};
use pegasus_game::hooks::CallSite;

use crate::title_mem::{TitleImage, verify_call_site};

const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const COMPOSE: CallSite = CallSite {
    rva: 0x0073_7BA6,
    bytes: [0xE8, 0x45, 0x7C, 0xC7, 0x04],
};
const ASPECT: CallSite = CallSite {
    rva: 0x0073_7D0D,
    bytes: [0xE8, 0xBE, 0x43, 0x00, 0x00],
};
const ORIGINAL_COMPOSE: usize = 0x053A_F7F0;
const ORIGINAL_ASPECT: usize = 0x0073_C0D0;
const OUTPUT_ASPECT: usize = 0x0A94_3960;
const GAMEPLAY_DIRECTOR: usize = 0x099F_ECE8;
const DIRECTOR_VTABLE: usize = 0x065B_6020;
const CAMERA_VTABLES: [usize; 2] = [0x065B_60B0, 0x065B_5F10];
const STOCK_ASPECT: f32 = 16.0 / 9.0;
const SIGNATURES: &[(usize, &[u8])] = &[
    (0x0073_7B90, b"\x56\x57\x53\x48\x81\xec\x70\x01\0\0"),
    (
        ORIGINAL_COMPOSE,
        b"\x41\x57\x41\x56\x56\x57\x53\x48\x83\xec\x30",
    ),
    (0x053A_F80B, b"\x48\x8d\x51\x20\x48\x89\xd9\xe8\x99\0\0\0"),
    (ORIGINAL_ASPECT, b"\xc5\xfa\x10\x05\x98\x61\x4f\x06\xc3"),
    (0x0073_7D16, b"\xc5\xfa\x10\x86\xd0\x01\0\0"),
    (0x0087_5AA0, b"\xc5\xfa\x10\x05\xb8\xde\x0c\x0a"),
];

#[derive(Clone, Copy)]
struct Plan {
    aspect: f32,
    width_percent: u32,
    scale: f32,
}

impl Plan {
    fn new(output: Option<(u32, u32)>, percent: u32) -> Option<Self> {
        let (w, h) = output.unwrap_or((16, 9));
        let extended = pegasus_game::settings::is_extended_output_size(w, h);
        if !extended && (h == 0 || u64::from(w) * 9 != u64::from(h) * 16) {
            return None;
        }
        let width_percent = match percent {
            105 | 110 | 115 | 120 => percent,
            _ => 100,
        };
        if !extended && width_percent == 100 {
            return None;
        }
        let aspect = w as f32 / h as f32;
        // Horizontal span = aspect * tan(vertical FOV / 2). Only taller
        // displays need a larger vertical span to keep the original width.
        let scale = (STOCK_ASPECT / aspect).max(1.0) * (width_percent as f32 / 100.0);
        Some(Self {
            aspect,
            width_percent,
            scale,
        })
    }

    fn agrees_with(self, native: f32) -> bool {
        (self.aspect - native).abs() <= 0.00001
    }

    fn adjusted(self, degrees: f32) -> Option<f32> {
        if self.scale == 1.0 || !(1.0..=130.0).contains(&degrees) {
            return None;
        }
        // Preserve the title's optical zoom ratio up to its own +53AFAA0
        // pose limits. No absolute FOV override or fixed angle increment.
        let tangent = (degrees.to_radians() * 0.5).tan() * self.scale;
        Some((2.0 * tangent.atan()).to_degrees().min(130.0))
    }
}

static VIEW: OnceLock<(TitleImage, Plan)> = OnceLock::new();
static FIRST_FRUSTUM: OnceLock<()> = OnceLock::new();

extern "system" fn frustum_aspect() -> f32 {
    let &(img, plan) = VIEW.get().expect("view initialized before patching");
    // SAFETY: The same mapped float used by +875AA0. The original leaf
    // takes no arguments and returns the legacy aspect in xmm0.
    let native = unsafe { img.global_volatile::<f32>(OUTPUT_ASPECT) };
    if !plan.agrees_with(native) {
        let original: extern "system" fn() -> f32 = unsafe { img.fn_at(ORIGINAL_ASPECT) };
        return original();
    }
    if plan.scale == 1.0 {
        FIRST_FRUSTUM.get_or_init(|| {
            tracing::info!(
                aspect = native,
                width_percent = 100,
                "view: gameplay frustum"
            );
        });
    }
    native
}

/// # Safety
/// The title supplies the live director to its +68 virtual method.
unsafe fn gameplay_pose(img: TitleImage, director: usize) -> Option<usize> {
    // +420D4BA updates the current camera into director+20, then +420D513
    // publishes that camera at +230. Restrict changes to the two concrete
    // gameplay lens producers (+FBCEB5 and +420C5A1), excluding subclasses.
    unsafe {
        if director == 0
            || img.global_volatile::<usize>(GAMEPLAY_DIRECTOR) != director
            || TitleImage::read::<usize>(director) != img.rva(DIRECTOR_VTABLE)
        {
            return None;
        }
        let camera = TitleImage::read::<usize>(director + 0x910);
        if camera == 0 || camera != TitleImage::read::<usize>(director + 0x230) {
            return None;
        }
        let vtable = TitleImage::read::<usize>(camera);
        if !CAMERA_VTABLES.iter().any(|&vt| img.rva(vt) == vtable) {
            return None;
        }
        // +5406D30: state 1 is full contribution. Leave director fades,
        // suppressed poses and camera-to-camera blends (+187E12A) authored.
        if TitleImage::read::<u32>(director + 0x258) != 1
            || TitleImage::read::<u8>(director + 0x25D) != 0
            || TitleImage::read::<usize>(camera + 0x190) != 0
        {
            return None;
        }
        // Mirror +737BAB..+737BD1. An alternate pose replaces +180 at
        // +737C2C in this branch, so don't adjust or report a discarded pose.
        let [a, b, c, enabled] = TitleImage::read::<[u8; 4]>(director + 0xB88);
        if enabled == 1 && (a | b | c) != 0 {
            return None;
        }
        Some(director + 0x180 + 0x50)
    }
}

extern "system" fn compose_gameplay(director: usize) {
    let &(img, plan) = VIEW.get().expect("view initialized before patching");
    // SAFETY: The verified call passes the gameplay director in rcx.
    // +53AF812 refreshes +180 from +20 before running the pose modifiers.
    // Only change that fresh output. Never write the camera or input pose.
    unsafe {
        let original: extern "system" fn(usize) = img.fn_at(ORIGINAL_COMPOSE);
        original(director);
        let Some(field) = gameplay_pose(img, director) else {
            return;
        };
        let aspect = img.global_volatile::<f32>(OUTPUT_ASPECT);
        if !plan.agrees_with(aspect) {
            return;
        }
        let input_fov = TitleImage::read::<f32>(field);
        let Some(output_fov) = plan.adjusted(input_fov) else {
            return;
        };
        // Both +737D16 (frustum) and +53AF717 (director output) read this pose.
        TitleImage::write(field, output_fov);
        FIRST_FRUSTUM.get_or_init(|| {
            tracing::info!(
                input_fov,
                output_fov,
                aspect,
                width_percent = plan.width_percent,
                "view: gameplay frustum"
            );
        });
    }
}

pub(crate) fn gameplay_view(
    build_hash: &str,
    img: TitleImage,
    output: Option<(u32, u32)>,
    percent: u32,
) -> Result<()> {
    let Some(plan) = Plan::new(output, percent) else {
        return Ok(());
    };
    ensure!(build_hash == RETAIL, "unsupported gameplay view build");
    let compose = plan.scale != 1.0;
    let aspect = plan.aspect != STOCK_ASPECT;
    // SAFETY: Exact retail image, mapped and idle. Check both calls,
    // their callees and the FOV consumer before making either change.
    unsafe {
        ensure!(
            verify_call_site(img, &COMPOSE) && verify_call_site(img, &ASPECT),
            "gameplay projection call mismatch"
        );
        for &(rva, bytes) in SIGNATURES {
            ensure!(
                img.code_slice(rva, bytes.len()) == bytes,
                "gameplay projection mismatch at title+{rva:#x}"
            );
        }
        ensure!(VIEW.set((img, plan)).is_ok(), "view already installed");
        if aspect {
            img.install_call_site(&ASPECT, frustum_aspect as *const () as usize)?;
        }
        if compose {
            img.install_call_site(&COMPOSE, compose_gameplay as *const () as usize)?;
        }
    }
    tracing::info!(
        width_percent = plan.width_percent,
        aspect = plan.aspect,
        scale = plan.scale,
        "view: gameplay projection"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::title_mem::rel32_call_target;

    #[test]
    fn only_explicit_supported_modes_need_hooks() {
        let unmapped = TitleImage::new(0);
        for output in [None, Some((2560, 1440)), Some((3840, 2160))] {
            for percent in [0, 99, 100, 101, 125, u32::MAX] {
                assert!(gameplay_view("", unmapped, output, percent).is_ok());
            }
        }
        assert!(Plan::new(Some((3200, 2000)), 110).is_none());
        assert!(Plan::new(Some((0, 0)), 120).is_none());
        assert!(gameplay_view("", unmapped, None, 110).is_err());
        assert!(gameplay_view("", unmapped, Some((3440, 1440)), 100).is_err());
        assert_eq!(
            rel32_call_target(COMPOSE.rva, &COMPOSE.bytes),
            ORIGINAL_COMPOSE
        );
        assert_eq!(
            rel32_call_target(ASPECT.rva, &ASPECT.bytes),
            ORIGINAL_ASPECT
        );
    }

    #[test]
    fn native_span_is_preserved_on_both_axes() {
        for output in [
            (1920, 1200),
            (2560, 1600),
            (3840, 2400),
            (2560, 1080),
            (3440, 1440),
            (3840, 1600),
            (5120, 1440),
        ] {
            let plan = Plan::new(Some(output), 100).unwrap();
            assert!(!plan.agrees_with(STOCK_ASPECT));
            assert!(!plan.agrees_with(f32::NAN));
            let x = plan.aspect * plan.scale;
            assert!((x - plan.aspect.max(STOCK_ASPECT)).abs() < 1e-6);
            if plan.aspect > STOCK_ASPECT {
                assert_eq!(plan.adjusted(52.5), None);
            } else {
                assert!((plan.scale - 10.0 / 9.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn scales_optical_width_and_keeps_live_zoom() {
        for percent in [105, 110, 115, 120] {
            let plan = Plan::new(None, percent).unwrap();
            for angle in [1.0, 12.5, 52.5, 85.0] {
                let result = plan.adjusted(angle).unwrap();
                let ratio = (result.to_radians() / 2.0).tan() / (angle.to_radians() / 2.0).tan();
                assert!((ratio - percent as f32 / 100.0).abs() < 1e-6);
            }
            assert_eq!(plan.adjusted(130.0), Some(130.0));
            for invalid in [f32::NAN, f32::INFINITY, 0.0, 131.0] {
                assert_eq!(plan.adjusted(invalid), None);
            }
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn only_the_composed_gameplay_pose_is_eligible() {
        let mut director = [0usize; 396];
        let mut camera = [0usize; 52];
        let d = director.as_mut_ptr() as usize;
        let c = camera.as_mut_ptr() as usize;
        // Model the single pointer slot read from the title. All other
        // image-relative addresses here are compared only, never dereferenced.
        let slot = [d];
        let img = TitleImage::new(slot.as_ptr() as usize - GAMEPLAY_DIRECTOR);
        // SAFETY: Both synthetic objects cover the retail fields above.
        unsafe {
            TitleImage::write(d, img.rva(DIRECTOR_VTABLE));
            TitleImage::write(d + 0x230, c);
            TitleImage::write(d + 0x910, c);
            TitleImage::write(d + 0x258, 1u32);
            for vt in CAMERA_VTABLES {
                TitleImage::write(c, img.rva(vt));
                assert_eq!(gameplay_pose(img, d), Some(d + 0x1D0));
            }
            let plan = Plan::new(Some((2560, 1600)), 120).unwrap();
            TitleImage::write(d + 0x70, 52.5f32);
            for _ in 0..3 {
                // Model +53AF812 copying the input pose before each update.
                let source = TitleImage::read::<f32>(d + 0x70);
                TitleImage::write(d + 0x1D0, source);
                let field = gameplay_pose(img, d).unwrap();
                let angle = plan.adjusted(TitleImage::read(field)).unwrap();
                TitleImage::write(field, angle);
                assert_eq!(source, 52.5);
                assert_eq!(Some(angle), plan.adjusted(52.5));
            }
            for (addr, value) in [
                (d, 0usize),
                (c, 0),
                (d + 0x230, 0),
                (d + 0x910, 0),
                (d + 0x258, 2),
                (d + 0x258, 0),
                (d + 0x25D, 1),
                (c + 0x190, 1),
                (d + 0xB88, 0x0100_0100),
            ] {
                let old = TitleImage::read::<usize>(addr);
                TitleImage::write(addr, value);
                assert_eq!(gameplay_pose(img, d), None);
                TitleImage::write(addr, old);
            }
        }
    }
}
