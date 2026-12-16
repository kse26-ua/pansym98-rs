//! Off-body velocity-field probe evaluation and `.ou` reporting (`plV != 0`).
//!
//! Reconstructs `point_plane_report` (native `FUN_004267a4`, `0x4267a4..0x426c35`).

use std::fmt::Write as _;

use crate::constants::DEG_PER_RAD_NATIVE;
use crate::influence::offbody::OffBodyEvaluator;
use crate::model::{PanelFlow, ProbeResult, Vec3};

/// Evaluate total velocity, compressible/incompressible `Cp`, shifted velocity
/// `(vx + cos(alpha), vy + sin(alpha), vz)`, and direction-cosine angles in
/// degrees at each off-body probe coordinate (`0x4267a4`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_probe_points<F>(
    evaluator: &OffBodyEvaluator<'_>,
    probes: &[Vec3],
    v_inf: Vec3,
    alpha_rad: f64,
    mach: f64,
    strengths: &[f64],
    panel_flows: &[PanelFlow],
    jet_vel_fn: F,
) -> Vec<ProbeResult>
where
    F: Fn(Vec3) -> Vec3,
{
    let ca = alpha_rad.cos();
    let sa = alpha_rad.sin();
    let m2 = mach * mach;
    let compressible = m2 > 1.0e-4;

    let mut out = Vec::with_capacity(probes.len());
    for &pt in probes {
        let v_jet = jet_vel_fn(pt);
        let vel = evaluator.total_velocity(pt, v_inf, strengths, Some(panel_flows), v_jet);
        let v_sq = vel.norm_sq();
        let v_mag = v_sq.sqrt().max(1.0e-12);

        let cp = if compressible {
            let t = 1.0 + 0.2 * m2 * (1.0 - v_sq);
            if t > 0.0 {
                (t.powf(3.5) - 1.0) / (0.7 * m2)
            } else {
                -(1.0 / 0.7) / m2
            }
        } else {
            1.0 - v_sq
        };

        let shifted_vel = Vec3::new(vel.x + ca, vel.y + sa, vel.z);
        let angles_deg = Vec3::new(
            (vel.x / v_mag).clamp(-1.0, 1.0).acos() * DEG_PER_RAD_NATIVE,
            (vel.y / v_mag).clamp(-1.0, 1.0).acos() * DEG_PER_RAD_NATIVE,
            (vel.z / v_mag).clamp(-1.0, 1.0).acos() * DEG_PER_RAD_NATIVE,
        );

        out.push(ProbeResult {
            point: pt,
            velocity: vel,
            cp,
            shifted_vel,
            angles_deg,
        });
    }
    out
}

/// Format off-body probe results into the native 13-column `.ou` table (`0x4267a4`).
pub fn append_probe_report(out: &mut String, probes: &[ProbeResult]) {
    if probes.is_empty() {
        return;
    }
    let _ = writeln!(out, " POLE SKOROSTEJ (PLV ={:4})", probes.len());
    let _ = writeln!(
        out,
        "       X          Y          Z         VX         VY         VZ         CP       VX+CA      VY+SA         VZ       ANGX       ANGY       ANGZ"
    );
    for p in probes {
        let _ = writeln!(
            out,
            " {:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.4} {:10.4} {:10.4}",
            p.point.x,
            p.point.y,
            p.point.z,
            p.velocity.x,
            p.velocity.y,
            p.velocity.z,
            p.cp,
            p.shifted_vel.x,
            p.shifted_vel.y,
            p.shifted_vel.z,
            p.angles_deg.x,
            p.angles_deg.y,
            p.angles_deg.z,
        );
    }
}
