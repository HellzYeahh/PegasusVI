//! Exact 3D spherical rotation reprojection math and GPU constant-buffer ABI
//! for PegasusVI WarpForge (Reflex 2 Frame Warp).

/// Default vertical field of view in radians (`55°`) used before the title
/// camera hook publishes live FOV values.
pub const DEFAULT_FOV_Y_RAD: f32 = 55.0 * std::f32::consts::PI / 180.0;

/// Minimum angular sum (`|yaw| + |pitch|` in radians) below which Frame Warp
/// takes the zero-GPU-cost fast skip path (`~0.00057°`).
pub const MOTION_EPSILON_RAD: f32 = 1e-5;

/// Default disoccluded-border feather width in normalized UV space.
pub const DEFAULT_EDGE_FEATHER: f32 = 0.008;

/// Default base directional border-extension sample spread in texels.
pub const DEFAULT_INFILL_RADIUS: f32 = 2.5;

/// `WarpCB::flags` bit 0: exact pass-through copy without rotation.
pub const FLAG_PASS_THROUGH: u32 = 1 << 0;
/// `WarpCB::flags` bit 1: source/destination holds BT.2020 ST.2084 PQ code values.
pub const FLAG_HDR10_PQ: u32 = 1 << 1;
/// `WarpCB::flags` bit 2: source/destination holds linear FP16 scRGB values.
pub const FLAG_LINEAR_FP16: u32 = 1 << 2;
/// `WarpCB::flags` bit 3: one-plane HUD preservation (`t0 = hudless`, `t1 = composited`).
pub const FLAG_PRESERVE_HUD: u32 = 1 << 3;
/// `WarpCB::flags` bit 4: SRV was concrete `*_SRGB`, re-encode linear -> sRGB on UAV store.
pub const FLAG_ENCODE_SRGB: u32 = 1 << 4;

/// Root constant payload matching `cbuffer WarpCB : register(b0)` in `shaders/frame_warp.hlsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarpConstants {
    pub width: u32,
    pub height: u32,
    pub tan_half_fov_x: f32,
    pub tan_half_fov_y: f32,

    pub m00: f32,
    pub m01: f32,
    pub m02: f32,
    pub edge_feather: f32,

    pub m10: f32,
    pub m11: f32,
    pub m12: f32,
    pub flags: u32,

    pub m20: f32,
    pub m21: f32,
    pub m22: f32,
    pub infill_radius: f32,
}

/// Exact number of 32-bit root constants uploaded to `register(b0)`.
pub const WARP_CONST_DWORDS: u32 = (std::mem::size_of::<WarpConstants>() / 4) as u32;
const _: () = assert!(WARP_CONST_DWORDS == 16);

impl WarpConstants {
    /// Builds the 16-dword GPU root constant payload for one warp dispatch.
    pub fn from_angles(
        dims: [u32; 2],
        tan_half_fov: [f32; 2],
        inv_rot: &[[f32; 3]; 3],
        flags: u32,
    ) -> Self {
        Self {
            width: dims[0],
            height: dims[1],
            tan_half_fov_x: tan_half_fov[0],
            tan_half_fov_y: tan_half_fov[1],
            m00: inv_rot[0][0],
            m01: inv_rot[0][1],
            m02: inv_rot[0][2],
            edge_feather: DEFAULT_EDGE_FEATHER,
            m10: inv_rot[1][0],
            m11: inv_rot[1][1],
            m12: inv_rot[1][2],
            flags,
            m20: inv_rot[2][0],
            m21: inv_rot[2][1],
            m22: inv_rot[2][2],
            infill_radius: DEFAULT_INFILL_RADIUS,
        }
    }

    /// Reinterprets the 64-byte constant struct as 16 `u32` words for `SetComputeRoot32BitConstants`.
    pub fn as_dwords(&self) -> [u32; 16] {
        [
            self.width,
            self.height,
            self.tan_half_fov_x.to_bits(),
            self.tan_half_fov_y.to_bits(),
            self.m00.to_bits(),
            self.m01.to_bits(),
            self.m02.to_bits(),
            self.edge_feather.to_bits(),
            self.m10.to_bits(),
            self.m11.to_bits(),
            self.m12.to_bits(),
            self.flags,
            self.m20.to_bits(),
            self.m21.to_bits(),
            self.m22.to_bits(),
            self.infill_radius.to_bits(),
        ]
    }
}

/// Computes sanitized `[tan(fov_x / 2), tan(fov_y / 2)]` for any aspect ratio
/// (`16:9`, `16:10`, `21:9`, `32:9` ultrawide).
pub fn compute_tan_half_fov(fov_y_rad: f32, aspect: f32) -> [f32; 2] {
    let min_fov = 20.0_f32.to_radians();
    let max_fov = 135.0_f32.to_radians();
    let fov_y = if fov_y_rad.is_finite() {
        fov_y_rad.clamp(min_fov, max_fov)
    } else {
        DEFAULT_FOV_Y_RAD
    };
    let clean_aspect = if aspect.is_finite() {
        aspect.clamp(0.5, 4.5)
    } else {
        16.0 / 9.0
    };
    let tan_y = (fov_y * 0.5).tan().max(1e-4);
    let tan_x = (tan_y * clean_aspect).max(1e-4);
    [tan_x, tan_y]
}

/// Builds the exact orthogonal 3x3 rotation matrix `M = R_yaw(yaw) * R_pitch(pitch)`
/// mapping an output-camera ray `r_out` back into the rendered source camera's space:
/// `r_src = M * r_out`.
///
/// Coordinate convention (`+X` right, `+Y` up, `+Z` forward):
/// - `yaw_rad > 0` (camera turned right) maps center ray `(0, 0, 1)` to `(+sin(yaw), 0, cos(yaw))`
///   so the output center samples to the right of the source image (world shifts left).
/// - `pitch_rad > 0` (camera pitched up) maps center ray `(0, 0, 1)` to `(0, +sin(pitch), cos(pitch))`
///   so the output center samples above the center of the source image (world shifts down).
pub fn build_inv_rotation_matrix(yaw_rad: f32, pitch_rad: f32) -> [[f32; 3]; 3] {
    if !yaw_rad.is_finite() || !pitch_rad.is_finite() {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (sy, cy) = yaw_rad.sin_cos();
    let (sp, cp) = pitch_rad.sin_cos();
    [
        [cy, -sy * sp, sy * cp],
        [0.0, cp, sp],
        [-sy, -cy * sp, cy * cp],
    ]
}

/// Exact inverse of an orthogonal rotation matrix (`M^-1 = M^T`).
pub fn transpose_3x3(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// CPU mirror of `shaders/frame_warp.hlsl`'s 3D view-ray reconstruction, rotation,
/// and perspective projection (`uv_out -> uv_src`).
pub fn project_uv(uv_out: [f32; 2], tan_half_fov: [f32; 2], rot: &[[f32; 3]; 3]) -> [f32; 2] {
    let tx = tan_half_fov[0].max(1e-4);
    let ty = tan_half_fov[1].max(1e-4);
    let rx = (2.0 * uv_out[0] - 1.0) * tx;
    let ry = (1.0 - 2.0 * uv_out[1]) * ty;
    let rz = 1.0_f32;

    let sx = rot[0][0] * rx + rot[0][1] * ry + rot[0][2] * rz;
    let sy = rot[1][0] * rx + rot[1][1] * ry + rot[1][2] * rz;
    let sz = rot[2][0] * rx + rot[2][1] * ry + rot[2][2] * rz;

    let inv_z = 1.0 / sz.max(1e-4);
    [0.5 + 0.5 * (sx * inv_z) / tx, 0.5 - 0.5 * (sy * inv_z) / ty]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_mul_3x3(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let mut out = [[0.0f32; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            }
        }
        out
    }

    #[test]
    fn identity_rotation_maps_every_uv_to_itself() {
        let m = build_inv_rotation_matrix(0.0, 0.0);
        assert_eq!(m, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        for aspect in [16.0 / 9.0, 21.0 / 9.0, 32.0 / 9.0] {
            let tan_fov = compute_tan_half_fov(DEFAULT_FOV_Y_RAD, aspect);
            for uv in [
                [0.0, 0.0],
                [0.5, 0.5],
                [1.0, 1.0],
                [0.23, 0.77],
                [0.85, 0.12],
            ] {
                let mapped = project_uv(uv, tan_fov, &m);
                assert!(
                    (mapped[0] - uv[0]).abs() < 1e-6 && (mapped[1] - uv[1]).abs() < 1e-6,
                    "identity mismatch at aspect={aspect} uv={uv:?} -> {mapped:?}"
                );
            }
        }
    }

    #[test]
    fn inverse_rotation_round_trip_is_exact_across_16_9_21_9_and_32_9() {
        let aspects = [16.0_f32 / 9.0, 21.0_f32 / 9.0, 32.0_f32 / 9.0];
        let angles_deg: [(f32, f32); 6] = [
            (15.0, 0.0),
            (-15.0, 0.0),
            (0.0, 10.0),
            (0.0, -10.0),
            (15.0, 10.0),
            (-15.0, -10.0),
        ];
        for aspect in aspects {
            let tan_fov = compute_tan_half_fov(60.0_f32.to_radians(), aspect);
            for (yaw_d, pitch_d) in angles_deg {
                let m = build_inv_rotation_matrix(yaw_d.to_radians(), pitch_d.to_radians());
                let mt = transpose_3x3(&m);
                let prod = mat_mul_3x3(&mt, &m);
                for r in 0..3 {
                    for c in 0..3 {
                        let expected = if r == c { 1.0 } else { 0.0 };
                        assert!(
                            (prod[r][c] - expected).abs() < 1e-5,
                            "non-orthogonal M^T*M[{r}][{c}] = {}",
                            prod[r][c]
                        );
                    }
                }
                for uv in [[0.5, 0.5], [0.25, 0.3], [0.75, 0.7], [0.1, 0.9]] {
                    let src = project_uv(uv, tan_fov, &m);
                    let back = project_uv(src, tan_fov, &mt);
                    assert!(
                        (back[0] - uv[0]).abs() < 1e-4 && (back[1] - uv[1]).abs() < 1e-4,
                        "round-trip failed aspect={aspect:.2} yaw={yaw_d} pitch={pitch_d} uv={uv:?} -> {src:?} -> {back:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn camera_turn_directions_match_screen_projection_conventions() {
        let tan_fov = compute_tan_half_fov(DEFAULT_FOV_Y_RAD, 16.0 / 9.0);
        // Turn right (+10° yaw): center output samples right side of source (uv.x > 0.5).
        let m_right = build_inv_rotation_matrix(10.0_f32.to_radians(), 0.0);
        let right_uv = project_uv([0.5, 0.5], tan_fov, &m_right);
        assert!(right_uv[0] > 0.5 && (right_uv[1] - 0.5).abs() < 1e-6);

        // Pitch up (+10° pitch): center output samples top half of source (uv.y < 0.5).
        let m_up = build_inv_rotation_matrix(0.0, 10.0_f32.to_radians());
        let up_uv = project_uv([0.5, 0.5], tan_fov, &m_up);
        assert!((up_uv[0] - 0.5).abs() < 1e-6 && up_uv[1] < 0.5);
    }

    #[test]
    fn non_finite_inputs_produce_finite_identity_without_nans() {
        let m = build_inv_rotation_matrix(f32::NAN, f32::INFINITY);
        let tan_fov = compute_tan_half_fov(f32::NAN, f32::NEG_INFINITY);
        let mapped = project_uv([0.5, 0.5], tan_fov, &m);
        assert!(mapped[0].is_finite() && mapped[1].is_finite());
        assert!((mapped[0] - 0.5).abs() < 1e-6 && (mapped[1] - 0.5).abs() < 1e-6);
    }
}
