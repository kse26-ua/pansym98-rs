//! 3-axis rigid-body rotation and coordinate transformations.
//!
//! Reconstructs `three_axis_point_rotation` (native `0x42aa02`),
//! `rotate_assembled_records` (`0x433e96`), and `scale_assembled_records`
//! (`0x433c84`) from `Pansym98.exe`.

use crate::constants::{DEG_PER_RAD_NATIVE, EPS_GEOM};
use crate::model::{RigidTransform, Vec3};

/// Rotate a single point `(p)` using `Pansym98`'s exact 3-stage convention
/// (`three_axis_point_rotation`, native `0x42aa02`).
///
/// Order of operations:
/// 1. Translate by `offset` (`p <- p + offset`),
/// 2. Rotate about the `X`-axis through `pivot` by `ax` radians,
/// 3. Rotate about the `Y`-axis through `pivot` by `ay` radians,
/// 4. Rotate about the `Z`-axis through `pivot` by `az` radians.
///
/// Values with `|v| < 1e-5` (`EPS_GEOM`) are treated as zero to match native
/// Fortran guards.
pub fn rotate_point_rad(p: Vec3, offset: Vec3, pivot: Vec3, ax: f64, ay: f64, az: f64) -> Vec3 {
    let mut x = p.x + if offset.x.abs() >= EPS_GEOM { offset.x } else { 0.0 };
    let mut y = p.y + if offset.y.abs() >= EPS_GEOM { offset.y } else { 0.0 };
    let mut z = p.z + if offset.z.abs() >= EPS_GEOM { offset.z } else { 0.0 };

    // Stage 1: rotation about X-axis through (pivot.y, pivot.z)
    if ax.abs() >= EPS_GEOM {
        let (sa, ca) = ax.sin_cos();
        let dy = y - pivot.y;
        let dz = z - pivot.z;
        y = pivot.y + dy * ca + dz * sa;
        z = pivot.z - dy * sa + dz * ca;
    }

    // Stage 2: rotation about Y-axis through (pivot.x, pivot.z)
    if ay.abs() >= EPS_GEOM {
        let (sa, ca) = ay.sin_cos();
        let dx = x - pivot.x;
        let dz = z - pivot.z;
        z = pivot.z + dz * ca - dx * sa;
        x = pivot.x + dx * ca + dz * sa;
    }

    // Stage 3: rotation about Z-axis through (pivot.x, pivot.y)
    if az.abs() >= EPS_GEOM {
        let (sa, ca) = az.sin_cos();
        let dx = x - pivot.x;
        let dy = y - pivot.y;
        x = pivot.x + dx * ca - dy * sa;
        y = pivot.y + dx * sa + dy * ca;
    }

    Vec3::new(x, y, z)
}

/// Apply a `RigidTransform` (angles in degrees, converted via `DEG_PER_RAD_NATIVE`)
/// to a single 3D point.
pub fn apply_rigid_transform(p: Vec3, tf: &RigidTransform) -> Vec3 {
    let ax = tf.angles_deg.x / DEG_PER_RAD_NATIVE;
    let ay = tf.angles_deg.y / DEG_PER_RAD_NATIVE;
    let az = tf.angles_deg.z / DEG_PER_RAD_NATIVE;
    rotate_point_rad(p, tf.offset, tf.pivot, ax, ay, az)
}

/// Apply component-wise scaling `(XM, YM, ZM)` with native `< 1e-5 -> 1.0` guard
/// (`scale_assembled_records`, native `0x433c84`).
pub fn scale_point(p: Vec3, scale: Vec3) -> Vec3 {
    let sx = if scale.x.abs() < EPS_GEOM { 1.0 } else { scale.x };
    let sy = if scale.y.abs() < EPS_GEOM { 1.0 } else { scale.y };
    let sz = if scale.z.abs() < EPS_GEOM { 1.0 } else { scale.z };
    Vec3::new(p.x * sx, p.y * sy, p.z * sz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_and_inverse_about_x_roundtrip() {
        let p = Vec3::new(1.2, 0.5, 2.3);
        let piv = Vec3::new(0.0, 0.1, 0.2);
        let ang = 0.35;
        let q = rotate_point_rad(p, Vec3::default(), piv, ang, 0.0, 0.0);
        let back = rotate_point_rad(q, Vec3::default(), piv, -ang, 0.0, 0.0);
        assert!((back.x - p.x).abs() < 1e-12);
        assert!((back.y - p.y).abs() < 1e-12);
        assert!((back.z - p.z).abs() < 1e-12);
    }
}
