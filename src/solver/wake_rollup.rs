//! Nonlinear free-wake vortex filament relaxation (`neL != 0`) and `.pel` wake
//! geometry exporter.
//!
//! Reconstructs:
//! - `surface_geometry_relaxation` (native `FUN_00404db8`, `0x404db8..0x40598f`):
//!   20 fixed relaxation sweeps marching every free wake filament downstream using
//!   Simpson's rule velocity integration (`influence_column_average`, `0x40598f`),
//!   under-relaxation ramp `omega = min(iter / 6, 1)`, rigid downstream tail
//!   translation, and `100 * Bk` semi-infinite far-ray alignment;
//! - `column_block_pack_dedup` (native `0x444ae2`): syncs type-3 merged filaments;
//! - `record_descent_link_report` (native `FUN_00426c35`, `0x426c35..0x427070`):
//!   writes the relaxed wake ribbon topology to `<stem>.pel`.

use std::fmt::Write as _;

use crate::constants::{DEG_PER_RAD_NATIVE, EPS_GEOM};
use crate::influence::offbody::OffBodyEvaluator;
use crate::model::{AircraftMesh, Vec3, WakeFilamentKind};
use crate::solver::Freestream;

/// Convergence diagnostics from `surface_geometry_relaxation` (`0x404db8`).
#[derive(Debug, Clone)]
pub struct WakeRollupStats {
    pub sweeps: usize,
    pub sweep_max_disps: Vec<f64>,
}

/// Relax all free trailing vortex filaments in `mesh` over 20 fixed sweeps at
/// fixed panel strengths `strengths` (`surface_geometry_relaxation`, `0x404db8`).
#[allow(clippy::too_many_arguments)]
pub fn relax_wake_filaments<F>(
    mesh: &mut AircraftMesh,
    fs: &Freestream,
    strengths: &[f64],
    mach: f64,
    ground_effect: i32,
    ground_y: f64,
    wake_angle_deg: f64,
    jet_vel_fn: &F,
) -> WakeRollupStats
where
    F: Fn(Vec3) -> Vec3,
{
    let n_sweeps = 20usize;
    let mut sweep_max_disps = Vec::with_capacity(n_sweeps);
    if mesh.wake_filaments.is_empty() {
        return WakeRollupStats {
            sweeps: 0,
            sweep_max_disps,
        };
    }

    let dp = if mesh.ref_dims.wake_step > EPS_GEOM {
        mesh.ref_dims.wake_step
    } else {
        1.0
    };
    let far_len = 100.0 * mesh.ref_dims.ref_chord.max(1.0);

    // Far-ray unit direction (`0x404e20`): (cos(b)*cos(a), sin(a), -cos(a)*sin(b))
    let a = wake_angle_deg / DEG_PER_RAD_NATIVE + fs.alpha_rad;
    let b = fs.beta_neg_rad;
    let d_far = Vec3::new(b.cos() * a.cos(), a.sin(), -a.cos() * b.sin());

    let n_fils = mesh.wake_filaments.len();

    for iter in 1..=n_sweeps {
        let omega = ((iter as f64) / 6.0).min(1.0);
        let mut max_disp = 0.0_f64;

        // Snapshot evaluator over current wake geometry for this sweep
        let mesh_snap = mesh.clone();
        let evaluator = OffBodyEvaluator::new(&mesh_snap, mach, ground_effect, ground_y);

        for f_idx in 0..n_fils {
            let kind = mesh.wake_filaments[f_idx].kind;
            match kind {
                WakeFilamentKind::Rigid | WakeFilamentKind::CarryOutboard => continue,
                WakeFilamentKind::MergedSync => {
                    // Sync merged filament from its matched source (`0x444ae2`)
                    if let Some(src_idx) = mesh.wake_filaments[f_idx].sync_source_idx {
                        if src_idx < n_fils {
                            let src_pts = mesh.wake_filaments[src_idx].points.clone();
                            mesh.wake_filaments[f_idx].points = src_pts;
                        }
                    }
                    continue;
                }
                _ => {}
            }

            let n_pts = mesh.wake_filaments[f_idx].points.len();
            // Need at least 2 finite nodes + 1 far-ray endpoint (`n_pts >= 3`)
            if n_pts < 3 {
                continue;
            }
            let c0 = if kind == WakeFilamentKind::FirstSegLocked {
                1usize
            } else {
                0usize
            };
            let last_finite_seg = n_pts - 2; // segment `cur -> cur + 1`, with `n_pts - 1` = far ray

            let mut pts = mesh.wake_filaments[f_idx].points.clone();
            for cur in c0..last_finite_seg {
                let p0 = pts[cur];
                let p1 = pts[cur + 1];
                let pm = p0.add(p1).scale(0.5);
                let ds = if cur <= c0 + 3 { 0.25 * dp } else { dp };

                let dp_target = if cur == c0 {
                    // First free segment: midpoint direction (`0x4051a0`)
                    let vm = evaluator.total_velocity(pm, fs.velocity, strengths, None, jet_vel_fn(pm));
                    let vmag = vm.norm();
                    if vmag > 1.0e-8 {
                        vm.scale(ds / vmag)
                    } else {
                        d_far.scale(ds)
                    }
                } else {
                    // Subsequent segments: native Simpson rule (`0x4052c0`):
                    //   v_simp = (v_s + 4*v_m + v_e)/6, denominator = |0.5*(v_s + v_e)|
                    let vs =
                        evaluator.total_velocity(p0, fs.velocity, strengths, None, jet_vel_fn(p0));
                    let vm =
                        evaluator.total_velocity(pm, fs.velocity, strengths, None, jet_vel_fn(pm));
                    let ve =
                        evaluator.total_velocity(p1, fs.velocity, strengths, None, jet_vel_fn(p1));
                    let v_simp = vs.add(vm.scale(4.0)).add(ve).scale(1.0 / 6.0);
                    let v_end_mag = vs.add(ve).scale(0.5).norm();
                    if v_end_mag > 1.0e-8 {
                        v_simp.scale(ds / v_end_mag)
                    } else {
                        d_far.scale(ds)
                    }
                };

                let target_p1 = p0.add(dp_target);
                let delta = target_p1.sub(p1).scale(omega);
                let disp = delta.norm();
                if kind == WakeFilamentKind::Free
                    || kind == WakeFilamentKind::SideEdgeLeft
                    || kind == WakeFilamentKind::SideEdgeRight
                {
                    max_disp = max_disp.max(disp);
                }

                // Update `p1` and rigidly translate all downstream nodes (`0x405510`)
                for pt in pts.iter_mut().skip(cur + 1) {
                    *pt = pt.add(delta);
                }
            }

            // Re-align far semi-infinite ray segment (`0x405620`)
            let tail_start = pts[n_pts - 2];
            pts[n_pts - 1] = tail_start.add(d_far.scale(far_len));
            mesh.wake_filaments[f_idx].points = pts;
        }

        sweep_max_disps.push(max_disp);
    }

    WakeRollupStats {
        sweeps: n_sweeps,
        sweep_max_disps,
    }
}

/// Format relaxed wake filament geometry in native `<stem>.pel` extruded `+0.01`
/// `z`-ribbon quad topology (`record_descent_link_report`, native `FUN_00426c35`).
pub fn format_pel_wake_report(mesh: &AircraftMesh, alpha_rad: f64) -> String {
    let mut nodes: Vec<Vec3> = Vec::new();
    for fil in &mesh.wake_filaments {
        // Export finite wake nodes (excluding the far 100*Bk infinity endpoint)
        let take = fil.points.len().saturating_sub(1).max(fil.points.len().min(2));
        nodes.extend_from_slice(&fil.points[..take]);
    }
    let n = nodes.len();
    let mut non_descent = 0usize;
    for k in 1..n {
        if nodes[k - 1].x <= nodes[k].x {
            non_descent += 1;
        }
    }

    let mut out = String::with_capacity(n * 96 + 256);
    let _ = writeln!(out, " {:12.6}  WAKE_PEL_RIBBON", alpha_rad);
    let _ = writeln!(out, " {:6} {:6} {:6}", 2 * n, non_descent, 1);
    for p in &nodes {
        let _ = writeln!(out, " {:13.6E} {:13.6E} {:13.6E}", p.x, p.y, p.z);
        let _ = writeln!(out, " {:13.6E} {:13.6E} {:13.6E}", p.x, p.y, p.z + 0.01);
    }
    for k in 1..n {
        if nodes[k - 1].x <= nodes[k].x {
            let v1 = 2 * k - 1;
            let v2 = 2 * k;
            let v3 = 2 * k + 2;
            let v4 = 2 * k + 1;
            let _ = writeln!(out, " {:4} {:6} {:6} {:6} {:6}", 4, v1, v2, v3, v4);
        }
    }
    let _ = writeln!(out, " {:6}", n);
    out
}
