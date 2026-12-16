//! Off-body 3D induced-velocity evaluation at arbitrary points in space.
//!
//! Reconstructs:
//! - `influence_engine` (`assemble_network_influence_columns`, native `FUN_00416e41`) —
//!   evaluates the induced velocity of all aircraft surface panels, wing-body
//!   carry-through strips, and trailing vortex wake filaments weighted by the
//!   solved singularity vector `gamma`;
//! - `influence_column_average` (native `FUN_0040598f`) — evaluates total flow
//!   velocity `V(x) = V_inf + V_panels_wake(x) [+ V_jet(x)]` with near-panel
//!   proximity averaging for off-body probes (`plV`), streamline marching (`lnT`),
//!   and nonlinear free-wake relaxation (`neL`).

use crate::influence::kernels::{
    panel_influence_lifting, panel_influence_source_only, MirrorConfig, StretchedQuad,
};
use crate::influence::wake::wake_network_influence;
use crate::model::{AircraftMesh, PanelFlow, StripKind, Vec3};

/// Precomputed stretched panel geometry for fast repeated off-body velocity
/// evaluations (used by `plV` probes, `lnT` streamlines, `neL` wake rollup,
/// and `itR` jet boundary marching).
#[derive(Debug, Clone)]
pub struct OffBodyEvaluator<'a> {
    pub mesh: &'a AircraftMesh,
    pub inv_beta: f64,
    pub mirror: MirrorConfig,
    stretched_quads: Vec<StretchedQuad>,
    ct_stretched: Vec<Option<Vec<StretchedQuad>>>,
}

impl<'a> OffBodyEvaluator<'a> {
    /// Prepare stretched panel quads for a given `(Mach, Hekr)` state.
    pub fn new(mesh: &'a AircraftMesh, mach: f64, ground_effect: i32, ground_y: f64) -> Self {
        let beta = (1.0 - mach * mach).max(1.0e-6).sqrt();
        let inv_beta = 1.0 / beta;
        let mirror = MirrorConfig::new(mesh.symmetry, ground_effect, ground_y);

        let stretched_quads: Vec<StretchedQuad> = mesh
            .panels
            .iter()
            .map(|p| StretchedQuad::from_corners(&p.corners, inv_beta))
            .collect();

        let ct_stretched: Vec<Option<Vec<StretchedQuad>>> = mesh
            .strips
            .iter()
            .map(|st| {
                st.carry_through_quads.as_ref().map(|qs| {
                    qs.iter()
                        .map(|c| StretchedQuad::from_corners(c, inv_beta))
                        .collect()
                })
            })
            .collect();

        Self {
            mesh,
            inv_beta,
            mirror,
            stretched_quads,
            ct_stretched,
        }
    }

    /// Evaluate the induced velocity `V_ind(point)` due to all aircraft panels,
    /// carry-through strips, and wake filaments weighted by `strengths` (`0x416e41`).
    pub fn induced_velocity(&self, point: Vec3, strengths: &[f64]) -> Vec3 {
        let colloc = Vec3::new(point.x * self.inv_beta, point.y, point.z);
        let inv_beta = self.inv_beta;

        // Precompute filament velocities at this single evaluation point
        let fil_vels: Vec<Vec3> = self
            .mesh
            .wake_filaments
            .iter()
            .map(|fil| {
                wake_network_influence(
                    fil,
                    point,
                    inv_beta,
                    self.mesh.ref_dims.rvr,
                    &self.mirror,
                )
            })
            .collect();

        let mut vx = 0.0_f64;
        let mut vy = 0.0_f64;
        let mut vz = 0.0_f64;

        for (s_idx, strip) in self.mesh.strips.iter().enumerate() {
            let col0 = strip.panel_start;
            let k_cnt = strip.panel_count;
            if k_cnt == 0 {
                continue;
            }

            match strip.kind {
                StripKind::NonLifting => {
                    for j in 0..k_cnt {
                        let g = strengths[col0 + j];
                        if g.abs() < 1.0e-15 {
                            continue;
                        }
                        let v = panel_influence_source_only(
                            &self.stretched_quads[col0 + j],
                            colloc,
                            false,
                            &self.mirror,
                        );
                        vx += g * v.x * inv_beta;
                        vy += g * v.y;
                        vz += g * v.z;
                    }
                }
                StripKind::LiftingClosed => {
                    let m = k_cnt / 2;
                    let mut s_len = vec![0.0_f64; m];
                    let mut s_pair = vec![0.0_f64; m];

                    for pass in 0..2 {
                        let is_lower = pass == 1;
                        let pass_off = pass * m;

                        for j in 0..m {
                            let q = &self.stretched_quads[col0 + pass_off + j];
                            s_len[j] = q.l20;
                            if j >= 1 {
                                s_pair[j - 1] = s_len[j - 1] + s_len[j];
                            }

                            let inf =
                                panel_influence_lifting(q, colloc, false, is_lower, &self.mirror);

                            if j + 1 < m {
                                let g = strengths[col0 + j + 1];
                                vx += g * inf.v_phi1.x * inv_beta;
                                vy += g * inf.v_phi1.y;
                                vz += g * inf.v_phi1.z;
                            }
                            {
                                let g = strengths[col0 + j];
                                vx += g * inf.v_phi2.x * inv_beta;
                                vy += g * inf.v_phi2.y;
                                vz += g * inf.v_phi2.z;
                            }
                            {
                                let q_src = strengths[col0 + m + j];
                                vx += q_src * inf.v_source.x * inv_beta;
                                vy += q_src * inf.v_source.y;
                                vz += q_src * inf.v_source.z;
                            }
                            if j >= 1 {
                                let v_both = inf.v_side_a.add(inf.v_side_b);
                                let mut w_sum = strengths[col0] * s_len[0]
                                    + strengths[col0 + j] * s_len[j - 1];
                                for k in 1..j {
                                    w_sum += strengths[col0 + k] * s_pair[k - 1];
                                }
                                vx += w_sum * v_both.x * inv_beta;
                                vy += w_sum * v_both.y;
                                vz += w_sum * v_both.z;
                            }
                        }

                        if let Some((lf, rf)) = self.mesh.strip_wake_links[s_idx] {
                            let dv = fil_vels[lf].sub(fil_vels[rf]);
                            let mut w_tot = 0.0;
                            for j in 0..m {
                                let w = if j == 0 { s_len[0] } else { s_pair[j - 1] };
                                w_tot += strengths[col0 + j] * w;
                            }
                            vx += w_tot * dv.x * inv_beta;
                            vy += w_tot * dv.y;
                            vz += w_tot * dv.z;
                        }
                    }

                    // Carry-through virtual strip contribution (`0x407ff1`)
                    if let Some(ref ct_quads) = self.ct_stretched[s_idx] {
                        if ct_quads.len() == 2 * m {
                            let mut ct_len = vec![0.0_f64; m];
                            let mut ct_pair = vec![0.0_f64; m];
                            for pass in 0..2 {
                                let is_lower = pass == 1;
                                let pass_off = pass * m;
                                for j in 0..m {
                                    let q = &ct_quads[pass_off + j];
                                    ct_len[j] = q.l20;
                                    if j >= 1 {
                                        ct_pair[j - 1] = ct_len[j - 1] + ct_len[j];
                                    }
                                    let inf = panel_influence_lifting(
                                        q,
                                        colloc,
                                        false,
                                        is_lower,
                                        &self.mirror,
                                    );
                                    if j + 1 < m {
                                        let g = strengths[col0 + j + 1];
                                        vx += g * inf.v_phi1.x * inv_beta;
                                        vy += g * inf.v_phi1.y;
                                        vz += g * inf.v_phi1.z;
                                    }
                                    {
                                        let g = strengths[col0 + j];
                                        vx += g * inf.v_phi2.x * inv_beta;
                                        vy += g * inf.v_phi2.y;
                                        vz += g * inf.v_phi2.z;
                                    }
                                    if j >= 1 {
                                        let v_both = inf.v_side_a.add(inf.v_side_b);
                                        let mut w_sum = strengths[col0] * ct_len[0]
                                            + strengths[col0 + j] * ct_len[j - 1];
                                        for k in 1..j {
                                            w_sum += strengths[col0 + k] * ct_pair[k - 1];
                                        }
                                        vx += w_sum * v_both.x * inv_beta;
                                        vy += w_sum * v_both.y;
                                        vz += w_sum * v_both.z;
                                    }
                                }
                                if let Some((lf, rf)) = self.mesh.carry_through_wake_links[s_idx] {
                                    let dv = fil_vels[lf].sub(fil_vels[rf]);
                                    let mut w_tot = 0.0;
                                    for j in 0..m {
                                        let w = if j == 0 { ct_len[0] } else { ct_pair[j - 1] };
                                        w_tot += strengths[col0 + j] * w;
                                    }
                                    vx += w_tot * dv.x * inv_beta;
                                    vy += w_tot * dv.y;
                                    vz += w_tot * dv.z;
                                }
                            }
                        }
                    }
                }
                StripKind::LiftingThin => {
                    let m = k_cnt;
                    let mut s_len = vec![0.0_f64; m];
                    let mut s_pair = vec![0.0_f64; m];
                    for j in 0..m {
                        let q = &self.stretched_quads[col0 + j];
                        s_len[j] = q.l20;
                        if j >= 1 {
                            s_pair[j - 1] = s_len[j - 1] + s_len[j];
                        }
                        let inf = panel_influence_lifting(q, colloc, false, false, &self.mirror);
                        if j + 1 < m {
                            let g = strengths[col0 + j + 1];
                            vx += g * inf.v_phi1.x * inv_beta;
                            vy += g * inf.v_phi1.y;
                            vz += g * inf.v_phi1.z;
                        }
                        {
                            let g = strengths[col0 + j];
                            vx += g * inf.v_phi2.x * inv_beta;
                            vy += g * inf.v_phi2.y;
                            vz += g * inf.v_phi2.z;
                        }
                        if j >= 1 {
                            let v_both = inf.v_side_a.add(inf.v_side_b);
                            let mut w_sum =
                                strengths[col0] * s_len[0] + strengths[col0 + j] * s_len[j - 1];
                            for k in 1..j {
                                w_sum += strengths[col0 + k] * s_pair[k - 1];
                            }
                            vx += w_sum * v_both.x * inv_beta;
                            vy += w_sum * v_both.y;
                            vz += w_sum * v_both.z;
                        }
                    }
                    if let Some((lf, rf)) = self.mesh.strip_wake_links[s_idx] {
                        let dv = fil_vels[lf].sub(fil_vels[rf]);
                        let mut w_tot = 0.0;
                        for j in 0..m {
                            let w = if j == 0 { s_len[0] } else { s_pair[j - 1] };
                            w_tot += strengths[col0 + j] * w;
                        }
                        vx += w_tot * dv.x * inv_beta;
                        vy += w_tot * dv.y;
                        vz += w_tot * dv.z;
                    }
                }
            }
        }

        Vec3::new(vx, vy, vz)
    }

    /// Evaluate total off-body velocity `V(point) = V_inf + V_ind(point) [+ V_jet(point)]`,
    /// with near-panel proximity velocity averaging (`influence_column_average`, `0x40598f`).
    pub fn total_velocity(
        &self,
        point: Vec3,
        v_inf: Vec3,
        strengths: &[f64],
        panel_flows: Option<&[PanelFlow]>,
        jet_vel: Vec3,
    ) -> Vec3 {
        // Near-panel proximity check: if point lies almost directly on a panel centroid
        // (`dist < 0.05 * sqrt(area)`), average nearby surface velocities to avoid
        // kernel singularity blow-up (`0x40598f`).
        if let Some(flows) = panel_flows {
            let mut sum = Vec3::default();
            let mut count = 0usize;
            for (i, p) in self.mesh.panels.iter().enumerate() {
                let tol_sq = 0.0025 * p.area.max(1.0e-10);
                if point.sub(p.centroid).norm_sq() < tol_sq {
                    sum = sum.add(flows[i].velocity);
                    count += 1;
                }
            }
            if count > 0 {
                return sum.scale(1.0 / (count as f64));
            }
        }

        let v_ind = self.induced_velocity(point, strengths);
        v_inf.add(v_ind).add(jet_vel)
    }
}
