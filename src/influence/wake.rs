//! Trailing-wake vortex filament Biot-Savart influence kernels.
//!
//! Reconstructs:
//! - `line_influence_core` (native `FUN_0040ecb9`, `0x40ecb9..0x40f36c`) — finite or
//!   semi-infinite vortex filament Biot-Savart velocity with Rankine vortex-core
//!   regularization and 4-quadrant symmetry/ground mirroring;
//! - `wake_network_influence` (native `FUN_00419564`, `0x419564..0x419a04`) —
//!   evaluates a multi-segment discretized wake filament ending in a semi-infinite
//!   trailing vortex ray.

use crate::influence::kernels::{MirrorConfig, INV_8PI_NATIVE};
use crate::model::{Vec3, WakeFilament};

/// Distance cutoff stored in `Pansym98.exe` `.rdata` at `0x0047a778` (`1e-6`).
const EPS_LINE: f64 = 1.0e-6;

/// Vortex-core scaling factor stored at `0x0047a7b8` (`f32(0.01)` widened to `f64`).
const CORE_SCALE_NATIVE: f64 = 0.009_999_999_776_482_582;

/// Evaluate the incompressible Biot-Savart velocity induced by a single straight
/// vortex filament from `a` to `b` (already X-stretched by `1 / beta`) at stretched
/// collocation point `xp_stretched`, summed over all active symmetry/ground mirror
/// passes (`line_influence_core`, native `FUN_0040ecb9`, `0x40ecb9..0x40f36c`).
///
/// - When `semi_infinite` is `true` (native `param_15 == 1`), the far endpoint is
///   treated as extending to infinity along `b - a`, setting `cos(theta_2) = 1.0`.
/// - The returned vector is scaled by `INV_8PI_NATIVE = 0.0397887 ≈ 1 / (8 * pi)`
///   matching the native half-circulation weight convention.
/// - As with the panel kernels, the caller multiplies `.x` by `inv_beta` when
///   assembling into physical velocity space.
pub fn line_influence_core(
    a: Vec3,
    b: Vec3,
    xp_stretched: Vec3,
    rvr: f64,
    semi_infinite: bool,
    mirror: &MirrorConfig,
) -> Vec3 {
    let mut out = Vec3::default();
    let core_radius = rvr * CORE_SCALE_NATIVE;

    let seg = b.sub(a);
    let seg_len = seg.norm();
    if seg_len < EPS_LINE {
        return out;
    }

    let (passes, n_passes) = mirror.passes(xp_stretched);

    for pass in passes.iter().take(n_passes).flatten() {
        let (_is_primary, xp, sgn) = *pass;

        // Vector from segment start A to mirrored evaluation point Xp
        let r1 = xp.sub(a);
        let r1_len = r1.norm();
        if r1_len < EPS_LINE {
            continue;
        }

        // Cross product L x r1 (note sign: for L = +X and z > z_fil, L x r1 = (0, -dz, +dy) = downwash)
        let cross = seg.cross(r1);
        let cross_len = cross.norm();
        let h_perp = cross_len / seg_len;
        if h_perp <= EPS_LINE {
            continue;
        }

        let cos1 = seg.dot(r1) / (seg_len * r1_len);
        let sin1 = (1.0 - cos1 * cos1).abs().sqrt();
        if sin1 < EPS_LINE {
            continue;
        }

        let cos2 = if semi_infinite {
            1.0
        } else {
            let r2 = b.sub(xp); // B - Xp = seg - r1
            let r2_len = r2.norm();
            if r2_len < EPS_LINE {
                continue;
            }
            seg.dot(r2) / (seg_len * r2_len)
        };

        let cos_sum = cos1 + cos2;
        let h = r1_len * sin1;
        let scale = if h >= core_radius || core_radius <= 0.0 {
            cos_sum / h
        } else {
            // Rankine solid-body core regularization inside r < core_radius (0x40efee)
            (cos_sum / core_radius) * (h / core_radius)
        };

        let unit = cross.scale(scale / cross_len);
        out.x += unit.x * sgn.x;
        out.y += unit.y * sgn.y;
        out.z += unit.z * sgn.z;
    }

    out.scale(INV_8PI_NATIVE)
}

/// Evaluate the incompressible velocity induced by an entire trailing-wake vortex
/// filament at unstretched collocation point `xp_phys` (`wake_network_influence`,
/// native `FUN_00419564`, `0x419564..0x419a04`).
///
/// Stretches all filament vertices and `xp_phys` along `X` by `inv_beta`, sums
/// finite near-wake segments (if `points.len() > 2`), and terminates with a
/// semi-infinite trailing segment on the final pair `points[n-2] -> points[n-1]`.
pub fn wake_network_influence(
    filament: &WakeFilament,
    xp_phys: Vec3,
    inv_beta: f64,
    rvr: f64,
    mirror: &MirrorConfig,
) -> Vec3 {
    let pts = &filament.points;
    if pts.len() < 2 {
        return Vec3::default();
    }

    let xp_s = Vec3::new(xp_phys.x * inv_beta, xp_phys.y, xp_phys.z);
    let mut acc = Vec3::default();

    // Finite discretized near-wake segments (nonlinear wake mode)
    let n_segs = pts.len() - 1;
    for s in 0..(n_segs - 1) {
        let a = Vec3::new(pts[s].x * inv_beta, pts[s].y, pts[s].z);
        let b = Vec3::new(pts[s + 1].x * inv_beta, pts[s + 1].y, pts[s + 1].z);
        acc = acc.add(line_influence_core(a, b, xp_s, rvr, false, mirror));
    }

    // Final semi-infinite trailing vortex segment (0x419832..0x41998e)
    let a = Vec3::new(
        pts[n_segs - 1].x * inv_beta,
        pts[n_segs - 1].y,
        pts[n_segs - 1].z,
    );
    let b = Vec3::new(pts[n_segs].x * inv_beta, pts[n_segs].y, pts[n_segs].z);
    acc = acc.add(line_influence_core(a, b, xp_s, rvr, true, mirror));

    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semi_infinite_trailing_vortex_downwash_matches_biot_savart() {
        // Semi-infinite filament starting at origin along +X; evaluate at (0, 0, 1).
        // Theoretical Biot-Savart for semi-infinite ray at theta1 = 90 deg, theta2 = 0 deg:
        //   V_y = -Gamma / (4*pi*z) * (0 + 1)
        // With native half-circulation factor 1/(8*pi), we expect V_y = -1/(8*pi) = -INV_8PI_NATIVE.
        let mirror = MirrorConfig::new(0, 0, 0.0);
        let v = line_influence_core(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            0.0,
            true,
            &mirror,
        );
        assert!(v.x.abs() < 1e-12);
        assert!((v.y + INV_8PI_NATIVE).abs() < 1e-12, "got Vy = {}", v.y);
        assert!(v.z.abs() < 1e-12);
    }
}
