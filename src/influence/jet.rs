//! 3D jet / propeller slipstream aerodynamic influence kernels (`IT = 4`, `itR != 0`).
//!
//! Reconstructs:
//! - `influence_farfield_tail` (native `0x41a2c5`) — finite vortex segment & polygonal
//!   actuator-disk ring Biot–Savart induction with 4-quadrant mirroring;
//! - `panel_induction_kernel` (native `0x408b00`) — jet boundary quadrilateral
//!   vortex-sheet (`lambda`) and source (`mu`) influence kernel;
//! - `compute_influence_a` (`0x40d299`) — nozzle / actuator-disk ring induction;
//! - `compute_influence_b` (`0x40d657`) — jet boundary-surface panel induction;
//! - `compute_influence_c` (`0x40e012`) — semi-infinite cylindrical downstream jet tail;
//! - `block_influence_accumulate` (`0x416c05`) — evaluates `V_jet` at all aircraft
//!   panel centroids;
//! - `report_geometry_probe_driver` (`0x405c30`) — ray-casting slipstream containment
//!   test tagging aircraft panels immersed inside a jet/propeller slipstream.

use crate::constants::INV_FOUR_PI;
use crate::influence::kernels::{panel_influence_source_only, MirrorConfig, StretchedQuad};
use crate::influence::wake::line_influence_core;
use crate::model::{AircraftMesh, JetStreamtubeMesh, Vec3};

/// Evaluate the induced velocity of a finite vortex segment `(a -> b)` of unit
/// circulation across all active symmetry/ground mirror quadrants
/// (`influence_farfield_tail`, native `0x41a2c5`).
pub fn mirrored_segment_vortex(
    a: Vec3,
    b: Vec3,
    point: Vec3,
    inv_beta: f64,
    rvr: f64,
    mirror: &MirrorConfig,
) -> Vec3 {
    let p_s = Vec3::new(point.x * inv_beta, point.y, point.z);
    let a_s = Vec3::new(a.x * inv_beta, a.y, a.z);
    let b_s = Vec3::new(b.x * inv_beta, b.y, b.z);
    // `line_influence_core` already evaluates all symmetry/ground mirror passes with `INV_8PI`;
    // double it to match full unit-circulation Biot-Savart `1 / (4 * pi)`.
    let v = line_influence_core(a_s, b_s, p_s, rvr, false, mirror);
    Vec3::new(2.0 * v.x * inv_beta, 2.0 * v.y, 2.0 * v.z)
}

/// Evaluate nozzle / actuator-disk vortex ring induction at `point`
/// (`compute_influence_a`, native `0x40d299`).
pub fn compute_influence_a(
    jets: &[JetStreamtubeMesh],
    point: Vec3,
    inv_beta: f64,
    core_radius: f64,
    mirror: &MirrorConfig,
) -> Vec3 {
    let mut vel = Vec3::default();
    for jet in jets {
        if jet.nodes.is_empty() {
            continue;
        }
        let ring0 = &jet.nodes[0];
        let n_circ = ring0.len().saturating_sub(1);
        for j in 0..n_circ {
            let g_disk = jet.disk_strengths.get(j).copied().unwrap_or(0.0);
            if g_disk.abs() < 1.0e-12 {
                continue;
            }
            let v = mirrored_segment_vortex(
                ring0[j],
                ring0[j + 1],
                point,
                inv_beta,
                core_radius,
                mirror,
            );
            vel = vel.add(v.scale(g_disk));
        }
    }
    vel
}

/// Evaluate jet boundary-surface panel induction (tangential vortex sheet `lambda`
/// + source sheet `mu`) at `point` (`compute_influence_b` `0x40d657` +
///   `panel_induction_kernel` `0x408b00`).
pub fn compute_influence_b(
    jets: &[JetStreamtubeMesh],
    point: Vec3,
    inv_beta: f64,
    core_radius: f64,
    mirror: &MirrorConfig,
) -> Vec3 {
    let mut vel = Vec3::default();
    let colloc = Vec3::new(point.x * inv_beta, point.y, point.z);

    for jet in jets {
        for jp in &jet.panels {
            if jp.lambda.abs() < 1.0e-12 && jp.mu.abs() < 1.0e-12 {
                continue;
            }
            // 1. Source-sheet contribution `mu` (`0x408b00` source component)
            if jp.mu.abs() >= 1.0e-12 {
                let q = StretchedQuad::from_corners(&jp.corners, inv_beta);
                let is_self = point.sub(jp.centroid).norm_sq() < 1.0e-10;
                let vs = panel_influence_source_only(&q, colloc, is_self, mirror);
                vel.x += jp.mu * vs.x * inv_beta;
                vel.y += jp.mu * vs.y;
                vel.z += jp.mu * vs.z;
            }

            // 2. Circumferential vortex-sheet ring contribution `lambda * ds_ax`
            //    Represented by a lumped circumferential vortex filament across the
            //    panel's axial midpoint (P_mid_lo -> P_mid_hi), plus streamwise carry
            //    closures when `carry != 0` (`panel_induction_kernel`, 0x408b00).
            if jp.lambda.abs() >= 1.0e-12 {
                let [f_hi, f_lo, r_hi, r_lo] = jp.corners;
                let mid_lo = f_lo.add(r_lo).scale(0.5);
                let mid_hi = f_hi.add(r_hi).scale(0.5);
                let ds_ax = 0.5 * (r_lo.sub(f_lo).norm() + r_hi.sub(f_hi).norm());
                let gamma_ring = jp.lambda * ds_ax;
                let vr = mirrored_segment_vortex(
                    mid_lo,
                    mid_hi,
                    point,
                    inv_beta,
                    core_radius.max(0.1 * ds_ax),
                    mirror,
                );
                vel = vel.add(vr.scale(gamma_ring));
            }
        }
    }

    vel
}

/// Evaluate semi-infinite downstream cylindrical jet tail induction from each jet's
/// final cross-section along `jet.axis` to infinity (`compute_influence_c`, `0x40e012`).
pub fn compute_influence_c(
    jets: &[JetStreamtubeMesh],
    point: Vec3,
    inv_beta: f64,
    core_radius: f64,
    mirror: &MirrorConfig,
) -> Vec3 {
    let mut vel = Vec3::default();
    for jet in jets {
        if jet.nodes.len() < 2 || jet.panels.is_empty() {
            continue;
        }
        let last_ring = jet.nodes.last().expect("non-empty");
        let n_circ = last_ring.len().saturating_sub(1);
        let last_row_start = (jet.n_axial.saturating_sub(1)) * jet.n_circ;

        // Average trailing-ring vortex density `lambda_tail`
        let mut lambda_tail = 0.0;
        let mut cnt = 0usize;
        for j in 0..n_circ {
            if let Some(jp) = jet.panels.get(last_row_start + j) {
                lambda_tail += jp.lambda;
                cnt += 1;
            }
        }
        if cnt > 0 {
            lambda_tail /= cnt as f64;
        }
        if lambda_tail.abs() < 1.0e-12 {
            continue;
        }

        // Discretize semi-infinite cylindrical tail into 8 geometrically stretched rings
        // along `jet.axis` out to `50 * radius` (`0x40e012`)
        let axis = jet.axis.normalize();
        let mut x_off = 0.0_f64;
        let mut ds = (jet.radius * 0.5).max(0.05);
        for _ring_k in 0..8 {
            let x_mid = x_off + 0.5 * ds;
            let gamma_ring = lambda_tail * ds;
            for j in 0..n_circ {
                let pa = last_ring[j].add(axis.scale(x_mid));
                let pb = last_ring[j + 1].add(axis.scale(x_mid));
                let vr = mirrored_segment_vortex(
                    pa,
                    pb,
                    point,
                    inv_beta,
                    core_radius.max(0.1 * ds),
                    mirror,
                );
                vel = vel.add(vr.scale(gamma_ring));
            }
            x_off += ds;
            ds *= 1.8;
        }
    }
    let _ = INV_FOUR_PI;
    vel
}

/// Evaluate total jet-induced velocity `V_jet(point) = V_a + V_b + V_c`.
pub fn evaluate_jet_velocity_at_point(
    jets: &[JetStreamtubeMesh],
    point: Vec3,
    inv_beta: f64,
    core_radius: f64,
    mirror: &MirrorConfig,
) -> Vec3 {
    if jets.is_empty() {
        return Vec3::default();
    }
    let va = compute_influence_a(jets, point, inv_beta, core_radius, mirror);
    let vb = compute_influence_b(jets, point, inv_beta, core_radius, mirror);
    let vc = compute_influence_c(jets, point, inv_beta, core_radius, mirror);
    va.add(vb).add(vc)
}

/// Evaluate jet-induced velocity `V_jet` at every aircraft surface panel centroid
/// (`block_influence_accumulate`, native `0x416c05`).
pub fn block_influence_accumulate(
    mesh: &AircraftMesh,
    jets: &[JetStreamtubeMesh],
    inv_beta: f64,
    ground_effect: i32,
    ground_y: f64,
) -> Vec<Vec3> {
    let n = mesh.panels.len();
    if jets.is_empty() {
        return vec![Vec3::default(); n];
    }
    let mirror = MirrorConfig::new(mesh.symmetry, ground_effect, ground_y);
    let rvr = mesh.ref_dims.rvr;
    mesh.panels
        .iter()
        .map(|p| evaluate_jet_velocity_at_point(jets, p.centroid, inv_beta, rvr, &mirror))
        .collect()
}

/// Ray-cast containment probe determining which aircraft panels lie inside an
/// `IT = 4` jet/propeller slipstream volume (`report_geometry_probe_driver`, `0x405c30`).
///
/// Returns per-panel total-head ratio `q_head = (rho_j/rho_inf) * (V_j/V_inf)^2`
/// (or `1.0` outside all slipstreams) used by `evaluate_regime_aerodynamics` (`0x42332b`).
pub fn probe_slipstream_containment(
    mesh: &AircraftMesh,
    jets: &[JetStreamtubeMesh],
    v_inf_speed: f64,
) -> Vec<f64> {
    let n = mesh.panels.len();
    let mut q_head = vec![1.0_f64; n];
    if jets.is_empty() {
        return q_head;
    }
    let v_ref_sq = v_inf_speed.max(1.0e-4).powi(2);

    for (i, panel) in mesh.panels.iter().enumerate() {
        let p = panel.centroid;
        for jet in jets {
            // Check axial span of jet streamtube
            if jet.nodes.len() < 2 {
                continue;
            }
            let x_min = jet.origin.x - 1.0e-3;
            let last_x = jet
                .nodes
                .last()
                .and_then(|r| r.first())
                .map(|v| v.x)
                .unwrap_or(x_min);
            if p.x < x_min || p.x > last_x + 1.0e-3 {
                continue;
            }

            // Shoot +Y and -Y (and +Z / -Z) rays to test enclosure inside the streamtube
            let hit_pos = ray_hits_jet_surface(jet, p, Vec3::new(0.0, 1.0, 0.0));
            let hit_neg = ray_hits_jet_surface(jet, p, Vec3::new(0.0, -1.0, 0.0));
            if hit_pos && hit_neg {
                let q_jet = jet.rho_ratio * (jet.jet_velocity * jet.jet_velocity) / v_ref_sq;
                q_head[i] = q_jet.max(0.01);
            }
        }
    }

    q_head
}

fn ray_hits_jet_surface(jet: &JetStreamtubeMesh, orig: Vec3, dir: Vec3) -> bool {
    for jp in &jet.panels {
        let [v0, v1, v2, v3] = jp.corners;
        for (a, b, c) in [(v0, v1, v3), (v0, v3, v2)] {
            if ray_tri_positive(orig, dir, a, b, c) {
                return true;
            }
        }
    }
    false
}

fn ray_tri_positive(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> bool {
    let e1 = v1.sub(v0);
    let e2 = v2.sub(v0);
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1.0e-12 {
        return false;
    }
    let f = 1.0 / a;
    let s = orig.sub(v0);
    let u = f * s.dot(h);
    if !(-1.0e-6..=1.0 + 1.0e-6).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1.0e-6 || u + v > 1.0 + 1.0e-6 {
        return false;
    }
    let t = f * e2.dot(q);
    t > 1.0e-6
}
