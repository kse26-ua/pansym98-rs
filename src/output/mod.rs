//! Post-processing: surface velocities, pressure coefficients (`Cp`), body and
//! wind force/moment integration, and Trefftz-plane induced drag.
//!
//! Reconstructs:
//! - `pressure_force_moment_integrate` (native `FUN_004223f8`, `0x4223f8..0x42466e`) —
//!   velocity reconstruction `V_i = V_inf + sum_j gamma_j * V_ij`, compressible
//!   isentropic `Cp` (with optional Kármán-Tsien post-correction when `viS != 0`),
//!   strip and total body-axis `(CX, CY, CZ, MX, MY, MZ)` and wind-axis
//!   `(CXV, CYV, CZV, MXV, MYV, MZV)` integration;
//! - `panel_strip_induction_sweep` (native `FUN_00424732`, `0x424732..0x425577`) —
//!   2D Trefftz-plane Biot-Savart induced drag (`CXIND`), lift (`CYIND`),
//!   effective aspect ratio (`LAMBDAEF`), and per-strip circulation (`GVOR`).

pub mod dxf;
pub mod probes;
pub mod report;
pub mod streamlines;

use crate::constants::{INV_FOUR_PI, PANSYM_PI};
use crate::influence::AicSystem;
use crate::model::{
    AircraftMesh, FlightRegime, PanelFlow, PansymInput, RegimeSolution, StripAero, StripKind, Vec3,
};
use crate::solver::Freestream;

/// Reconstruct panel surface velocities, pressure coefficients, body/wind
/// aerodynamic coefficients, and Trefftz-plane induced drag for one flight regime.
///
/// `extra_vel` adds optional external velocity perturbations (`v_tr = -vn * n` on
/// viscous passes so `V_total . n = 0`, and/or `V_jet` on `itR != 0` jet passes,
/// matching `0x4223f8:1372..1391`). `slipstream_q_ratio` optionally overrides
/// freestream `1.0` with jet total-head `(V_jet / V_inf)^2` for panels inside an
/// `IT = 4` slipstream (`report_geometry_probe_driver`, `0x405c30`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_regime_aerodynamics(
    input: &PansymInput,
    mesh: &AircraftMesh,
    aic: &AicSystem,
    regime: &FlightRegime,
    fs: &Freestream,
    strengths: &[f64],
    extra_vel: Option<&[Vec3]>,
    slipstream_q_ratio: Option<&[f64]>,
    solver_iters: usize,
    solver_residual: f64,
) -> RegimeSolution {
    let n = mesh.panels.len();

    // 1. Reconstruct total surface velocity on every panel:
    //    V = V_inf + V_aic * gamma [+ v_tr / V_jet]
    let ind_x = aic.vx.matvec(strengths);
    let ind_y = aic.vy.matvec(strengths);
    let ind_z = aic.vz.matvec(strengths);

    let mach_sq = regime.mach * regime.mach;
    let use_compressible_cp = mach_sq > 1.0e-4;
    let apply_karman_tsien = input.config.viscous_iters != 0;

    let mut panel_flows = Vec::with_capacity(n);
    for i in 0..n {
        let p = &mesh.panels[i];
        let ev = extra_vel.and_then(|s| s.get(i).copied()).unwrap_or_default();
        let vel = Vec3::new(
            fs.velocity.x + ind_x[i] + ev.x,
            fs.velocity.y + ind_y[i] + ev.y,
            fs.velocity.z + ind_z[i] + ev.z,
        );
        let vn = vel.dot(p.normal);
        let v_sq = vel.norm_sq();
        let q_head = slipstream_q_ratio
            .and_then(|s| s.get(i).copied())
            .unwrap_or(1.0);

        // Pressure coefficient Cp (native 0x423220..0x423456)
        let mut cp = if use_compressible_cp {
            // Isentropic compressible relation (gamma = 1.4):
            //   Cp = ((1 + 0.2 * M^2 * (q_head - V^2))^3.5 - 1) / (0.7 * M^2)
            let t = 1.0 + 0.2 * mach_sq * (q_head - v_sq);
            if t > 0.0 {
                (t.powf(3.5) - 1.0) / (0.7 * mach_sq)
            } else {
                -(1.0 / 0.7) / mach_sq
            }
        } else {
            // Incompressible Bernoulli relation: Cp = q_head - V^2
            q_head - v_sq
        };

        // Optional Kármán-Tsien post-correction when viscous coupling is enabled (0x423390)
        if apply_karman_tsien {
            let b = fs.beta_mach;
            cp = (cp * b) / (b + 0.5 * (1.0 - b) * cp * b);
        }

        panel_flows.push(PanelFlow {
            velocity: vel,
            cp,
            vn,
            strength: strengths[i],
        });
    }

    // 2. Integrate panel pressure forces and moments per strip and total (0x423476..0x424246)
    let cg = mesh.ref_dims.cg;
    let s_ref = mesh.ref_dims.ref_area.max(1.0e-12);
    let b_ref = mesh.ref_dims.ref_chord.max(1.0e-12);
    let l_ref = mesh.ref_dims.ref_span.max(1.0e-12);

    let mut tot_fx = 0.0;
    let mut tot_fy = 0.0;
    let mut tot_fz = 0.0;
    let mut tot_mx = 0.0;
    let mut tot_my = 0.0;
    let mut tot_mz = 0.0;

    let mut strip_aero = Vec::with_capacity(mesh.strips.len());

    for st in &mesh.strips {
        let mut s_fx = 0.0;
        let mut s_fy = 0.0;
        let mut s_fz = 0.0;
        let mut s_mx = 0.0;
        let mut s_my = 0.0;
        let mut s_mz = 0.0;
        let mut loc_mx = 0.0;
        let mut loc_my = 0.0;
        let mut loc_mz = 0.0;
        let loc_ref = st.local_moment_origin;

        for (p, pf) in mesh.panels[st.panel_start..st.panel_start + st.panel_count]
            .iter()
            .zip(&panel_flows[st.panel_start..st.panel_start + st.panel_count])
        {
            let cp = pf.cp;
            // Pressure force on panel: f = -Cp * Area * n (native 0x423476)
            let scale = -cp * p.area;
            let fx = scale * p.normal.x;
            let fy = scale * p.normal.y;
            let fz = scale * p.normal.z;

            s_fx += fx;
            s_fy += fy;
            s_fz += fz;

            // Moments about global CG (native 0x423520..0x423614)
            let dx = p.centroid.x - cg.x;
            let dy = p.centroid.y - cg.y;
            let dz = p.centroid.z - cg.z;
            s_mx += dz * fy - dy * fz;
            s_my += dx * fz - dz * fx;
            s_mz += dy * fx - dx * fy;

            // Local moments about strip reference point (native 0x4234ee..0x423598)
            let ldx = p.centroid.x - loc_ref.x;
            let ldy = p.centroid.y - loc_ref.y;
            let ldz = p.centroid.z - loc_ref.z;
            loc_mx += ldz * fy - ldy * fz;
            loc_my += ldx * fz - ldz * fx;
            loc_mz += ldy * fx - ldx * fy;
        }

        tot_fx += s_fx;
        tot_fy += s_fy;
        tot_fz += s_fz;
        tot_mx += s_mx;
        tot_my += s_my;
        tot_mz += s_mz;

        let a_strip = if st.strip_area.abs() > 1.0e-12 {
            st.strip_area
        } else {
            1.0
        };
        let st_cx = s_fx / a_strip;
        let st_cy = s_fy / a_strip;
        let st_cz = s_fz / a_strip;
        let st_cn = (st_cx * st_cx + st_cy * st_cy + st_cz * st_cz).sqrt();
        let force_xyz = Vec3::new(s_fx, s_fy, s_fz);
        let nbl_cn = force_xyz.norm();
        let b_over_l = b_ref / l_ref;
        let moment_cg = Vec3::new(-s_mx * b_over_l, s_my * b_over_l, s_mz);
        let moment_local = Vec3::new(-loc_mx * b_over_l, loc_my * b_over_l, loc_mz);

        strip_aero.push(StripAero {
            strip_id: st.id,
            kgss: st.kgss,
            area: st.strip_area,
            chord: st.chord,
            te_mid: st.te_mid,
            ref_pt: st.nbl_ref_pt,
            force_xyz,
            moment_cg,
            moment_local,
            nbl_cn,
            cx: st_cx,
            cy: st_cy,
            cz: st_cz,
            mx: -s_mx / (a_strip * l_ref),
            my: s_my / (a_strip * l_ref),
            mz: s_mz / (a_strip * b_ref),
            cn: st_cn,
            gvor: 0.0,
            ind_x: 0.0,
            ind_y: 0.0,
        });
    }

    // Total body-axis coefficients (native 0x4240c0..0x424160)
    let cx = tot_fx / s_ref;
    let cy = tot_fy / s_ref;
    let cz = tot_fz / s_ref;
    let mx_t = -(tot_mx / b_ref) / s_ref;
    let my_t = (tot_my / b_ref) / s_ref;
    let mz = (tot_mz / b_ref) / s_ref;
    let mx = mx_t * (b_ref / l_ref);
    let my = my_t * (b_ref / l_ref);

    let body_coeffs = [cx, cy, cz, mx, my, mz];

    // Wind-axis transformation (native 0x424246..0x424323).
    // Note: `0x4227d3/0x4227de` evaluate cos/sin on +Beta (opposite sign of flow_beta_rad).
    let ca = fs.alpha_rad.cos();
    let sa = fs.alpha_rad.sin();
    let cb = (-fs.beta_neg_rad).cos();
    let sb = (-fs.beta_neg_rad).sin();

    let l8c = cb * ca;
    let l94 = -(cb * sa);
    let l9c = -(sb * ca);
    let la4 = sb * sa;

    let cxv = (l8c * cx - l94 * cy) - sb * cz;
    let cyv = -(cx * sa) + cy * ca;
    let czv = cb * cz - l9c * cx + la4 * cy;

    let mxv_t = sb * mz + l8c * mx_t + l94 * my_t;
    let myv_t = sa * mx_t + ca * my_t;
    let mzv = cb * mz + l9c * mx_t + la4 * my_t;

    let mxv = mxv_t * (b_ref / l_ref);
    let myv = myv_t * (b_ref / l_ref);
    let wind_coeffs = [cxv, cyv, czv, mxv, myv, mzv];

    // 3. Trefftz-plane induced drag & effective aspect ratio (`FUN_00424732`)
    let (cx_ind, cy_ind, lambda_eff, cx_total_prof) = compute_trefftz_induced_drag(
        mesh,
        strengths,
        fs.inv_beta,
        input.config.ground_effect,
        regime.ground_height,
        &mut strip_aero,
    );

    RegimeSolution {
        regime: regime.clone(),
        body_coeffs,
        wind_coeffs,
        cx_friction: 0.0,
        cx_sky: 0.0,
        cx_ind,
        cy_ind,
        lambda_eff,
        cx_total_prof,
        panel_flows,
        strip_aero,
        solver_iters,
        solver_residual,
        inviscid_pass: None,
        viscous_history: Vec::new(),
        probe_results: Vec::new(),
        streamline_results: Vec::new(),
        pel_wake_text: None,
    }
}

/// 2D Trefftz-plane Biot-Savart induced drag sweep (`panel_strip_induction_sweep`,
/// native `FUN_00424732`, `0x424732..0x425577`).
///
/// Computes per-strip total bound circulation `Gamma_m` using the stretched
/// chordwise panel lengths, evaluates the 2D trailing-vortex downwash `(wy, wz)`
/// at each strip's trailing-edge midpoint across all active symmetry/ground
/// quadrants, and integrates `CXIND`, `CYIND`, `LAMBDAEF`, and
/// `Cxind + profile_drag = CXIND + (0.04 / pi) * CYIND^2`.
fn compute_trefftz_induced_drag(
    mesh: &AircraftMesh,
    strengths: &[f64],
    inv_beta: f64,
    ground_effect: i32,
    ground_y: f64,
    strip_aero: &mut [StripAero],
) -> (f64, f64, f64, f64) {
    let inv_beta_sq = inv_beta * inv_beta;
    let s_ref = mesh.ref_dims.ref_area.max(1.0e-12);
    let b_ref = mesh.ref_dims.ref_chord.max(1.0e-12);

    struct TrefftzStrip {
        strip_idx: usize,
        y0: f64, // inboard TE Y
        y1: f64, // outboard TE Y
        z0: f64, // inboard TE Z
        z1: f64, // outboard TE Z
        gamma: f64,
    }

    let mut t_strips: Vec<TrefftzStrip> = Vec::new();

    for (s_idx, st) in mesh.strips.iter().enumerate() {
        if st.kind == StripKind::NonLifting || st.panel_count == 0 {
            continue;
        }
        let m = if st.kind == StripKind::LiftingClosed {
            st.panel_count / 2
        } else {
            st.panel_count
        };
        if m == 0 {
            continue;
        }

        // Compute stretched chordwise lengths on upper & lower surfaces and integrate Gamma_m (0x424849..0x424b38)
        let mut ds_up = vec![0.0_f64; m];
        let mut ds_lo = vec![0.0_f64; m];
        for j in 0..m {
            let p_up = &mesh.panels[st.panel_start + j];
            let dx = p_up.corners[0].x - p_up.corners[2].x;
            let dy = p_up.corners[0].y - p_up.corners[2].y;
            let dz = p_up.corners[0].z - p_up.corners[2].z;
            ds_up[j] = (dx * dx * inv_beta_sq + dy * dy + dz * dz).sqrt();

            if st.kind == StripKind::LiftingClosed {
                let p_lo = &mesh.panels[st.panel_start + m + j];
                let dx2 = p_lo.corners[0].x - p_lo.corners[2].x;
                let dy2 = p_lo.corners[0].y - p_lo.corners[2].y;
                let dz2 = p_lo.corners[0].z - p_lo.corners[2].z;
                ds_lo[j] = (dx2 * dx2 * inv_beta_sq + dy2 * dy2 + dz2 * dz2).sqrt();
            }
        }

        let mut gamma = 0.0;
        for j in 0..m {
            let w_half = 0.5 * strengths[st.panel_start + j];
            gamma += (ds_up[j] + ds_lo[j]) * w_half;
            if j >= 1 {
                gamma += (ds_up[j - 1] + ds_lo[j - 1]) * w_half;
            }
        }

        // Trailing-edge inboard (P2) and outboard (P3) coordinates from TE panel
        let te_panel = &mesh.panels[st.panel_start + st.panel_count - 1];
        let p2 = te_panel.corners[2];
        let p3 = te_panel.corners[3];

        strip_aero[s_idx].gvor = gamma / (2.0 * b_ref);
        t_strips.push(TrefftzStrip {
            strip_idx: s_idx,
            y0: p2.y,
            y1: p3.y,
            z0: p2.z,
            z1: p3.z,
            gamma,
        });
    }

    let n_ts = t_strips.len();
    if n_ts == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let mirror_z = mesh.symmetry > 0;
    let mirror_y = ground_effect != 0;

    let mut total_drag_num = 0.0;
    let mut total_lift_num = 0.0;

    for target in &t_strips {
        let cy_mid = 0.5 * (target.y0 + target.y1);
        let cz_mid = 0.5 * (target.z0 + target.z1);

        let mut wy = 0.0; // vertical induced velocity (acc_u in 0x424ff3)
        let mut wz = 0.0; // spanwise induced velocity (acc_v in 0x424ff3)

        for src in &t_strips {
            let mut pair_wy = 0.0;
            let mut pair_wz = 0.0;

            // 4-quadrant 2D Trefftz Biot-Savart pass ladder (0x424deb..0x424fc1):
            //   pass 0: (y, z), sign (+1, +1)
            //   pass 1 (mirror_z): (y, -z), sign (+1, -1)
            //   pass 2 (mirror_y): (2*H - y, z), sign (-1, +1)
            //   pass 3 (both): (2*H - y, -z), sign (-1, -1)
            let mut eval_pass = |py: f64, pz: f64, sy: f64, sz: f64| {
                let dy0 = py - src.y0;
                let dy1 = py - src.y1;
                let dz0 = pz - src.z0;
                let dz1 = pz - src.z1;
                let r0_sq = dy0 * dy0 + dz0 * dz0;
                let r1_sq = dy1 * dy1 + dz1 * dz1;

                let (uy0, uz0) = if r0_sq >= 1.0e-4 {
                    (dy0 / r0_sq, dz0 / r0_sq)
                } else {
                    (0.0, 0.0)
                };
                let (uy1, uz1) = if r1_sq >= 1.0e-4 {
                    (dy1 / r1_sq, dz1 / r1_sq)
                } else {
                    (0.0, 0.0)
                };

                let dwy = (-uz0 + uz1) * INV_FOUR_PI;
                let dwz = (uy0 - uy1) * INV_FOUR_PI;
                pair_wy += sy * dwy;
                pair_wz += sz * dwz;
            };

            eval_pass(cy_mid, cz_mid, 1.0, 1.0);
            if mirror_z {
                eval_pass(cy_mid, -cz_mid, 1.0, -1.0);
            }
            if mirror_y {
                let y_mir = 2.0 * ground_y - cy_mid;
                eval_pass(y_mir, cz_mid, -1.0, 1.0);
                if mirror_z {
                    eval_pass(y_mir, -cz_mid, -1.0, -1.0);
                }
            }

            wy += pair_wy * src.gamma;
            wz += pair_wz * src.gamma;
        }

        let dz_span = target.z1 - target.z0;
        let dy_span = target.y1 - target.y0;
        let drag_i = (wy * dz_span - wz * dy_span) * target.gamma;
        let lift_i = target.gamma * dz_span;

        total_drag_num += drag_i;
        total_lift_num += lift_i;

        strip_aero[target.strip_idx].ind_x = -(drag_i / s_ref) * 2.0;
        strip_aero[target.strip_idx].ind_y = (lift_i / s_ref) * 2.0;
    }

    // Discretization factor K_M (native 0x4250e4..0x425113)
    let m_f = n_ts as f64;
    let k_m = if mirror_z {
        (2.0 * m_f + 1.0) / (2.0 * m_f)
    } else {
        (m_f + 1.0) / m_f
    };

    let cx_ind = -((total_drag_num * k_m * 2.0) / s_ref);
    let cy_ind = (total_lift_num * 2.0) / s_ref;
    let lambda_eff = if cx_ind.abs() > 1.0e-30 {
        (cy_ind * cy_ind) / (cx_ind * PANSYM_PI)
    } else {
        0.0
    };
    let cx_total_prof = if lambda_eff.abs() > 1.0e-30 {
        (1.0 / lambda_eff + 0.04) * (cy_ind * cy_ind / PANSYM_PI)
    } else {
        0.0
    };

    (cx_ind, cy_ind, lambda_eff, cx_total_prof)
}
