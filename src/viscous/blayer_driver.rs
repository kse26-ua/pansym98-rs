//! Top-level native `Pansym98.exe` viscous boundary-layer driver and
//! history under-relaxation (`build_viscous_profile_factors`, `0x41062a`;
//! `float_array_work_transform`, `0x40b8dd`; `smooth_viscous_history`, `0x419d24`).
//!
//! Executes:
//! - **Phase 1**: Every lifting closed wing strip (`StripKind::LiftingClosed`),
//!   rotated into its 2D airfoil plane (`0x40b8dd`), split at stagnation (`0x41a821`),
//!   marched via Cohen–Reshotko + Granville + Nash–Macdonald (`0x419cb9`),
//!   relaxed against per-strip `BlayerHistory` (`0x419d24`), differentiated with
//!   the exact 3-point Lagrange stencil (`0x41142d`), and accumulated into `CX_TREN`
//!   and `CX_SK-Y`;
//! - **Phase 2**: Fuselage longitudinal meridian lines (`0x4117a2..0x4120b6`),
//!   marched from nose to tail (`mode = 1`), contributing skin-friction drag to
//!   `CX_TREN` only (`0x41206d`).

use crate::geometry::transform::rotate_point_rad;
use crate::model::{AircraftMesh, PanelFlow, StripKind, Vec3};
use crate::viscous::blayer_laminar::{build_invar_table, march_cohen_reshotko_laminar};
use crate::viscous::blayer_math::spanwise_mirror_split;
use crate::viscous::blayer_tables::{
    GAMMA_AIR, HISTORY_CL_SCALE, HISTORY_OMEGA_BASE, HISTORY_OMEGA_RATE, MACH_SQ_EPS,
};
use crate::viscous::blayer_turbulent::{
    compute_squire_young_wake_drag, march_nash_macdonald_turbulent,
};
use crate::viscous::ViscousResult;

/// Per-strip relaxation history maintained across viscous iterations (`WQZKIJ ZAHOD`)
/// matching `viscous_row_lo` (`0x67acdc`) and `viscous_row_hi` (`0x682b1c`) in
/// `smooth_viscous_history` (`0x419d24`).
#[derive(Debug, Clone, Default)]
pub struct BlayerHistory {
    /// Saved normalized `delta* / c` per strip (ordered in wrap-around strip order).
    pub strip_dstar: Vec<Vec<f64>>,
    /// Saved `Cp` per strip (ordered in wrap-around strip order).
    pub strip_cp: Vec<Vec<f64>>,
    /// Saved normalized `delta* / L` per fuselage meridian column.
    pub body_dstar: Vec<Vec<f64>>,
    /// Saved `Cp` per fuselage meridian column.
    pub body_cp: Vec<Vec<f64>>,
}

/// Evaluate one pass (`v_iter` = 0-based viscous pass index) of the native
/// `build_viscous_profile_factors` (`0x41062a`) boundary-layer closure.
pub fn evaluate_native_blayer_pass(
    mesh: &AircraftMesh,
    panel_flows: &[PanelFlow],
    strip_cn: &[f64],
    mach: f64,
    reynolds_millions: f64,
    v_iter: usize,
    history: &mut BlayerHistory,
) -> ViscousResult {
    let n_panels = mesh.panels.len();
    let mut transpiration_vn = vec![0.0_f64; n_panels];

    let re_ref = reynolds_millions.abs() * 1.0e6;
    if re_ref < 1.0e3 || n_panels == 0 {
        return ViscousResult {
            cx_friction: 0.0,
            cx_sky: 0.0,
            transpiration_vn,
        };
    }

    let fixed_x_tr = if reynolds_millions < 0.0 {
        Some(0.05)
    } else {
        None
    };

    let s_ref = mesh.ref_dims.ref_area.max(1.0e-12);
    let b_ref = mesh.ref_dims.ref_chord.max(1.0e-12);

    if history.strip_dstar.len() != mesh.strips.len() {
        history.strip_dstar = vec![Vec::new(); mesh.strips.len()];
        history.strip_cp = vec![Vec::new(); mesh.strips.len()];
    }

    let mut total_cx_fric = 0.0;
    let mut total_cx_sky = 0.0;

    // =========================================================================
    // Phase 1: Lifting closed wing strips (`0x4106dc..0x4117a2`)
    // =========================================================================
    for (s_idx, strip) in mesh.strips.iter().enumerate() {
        if strip.kind != StripKind::LiftingClosed || strip.panel_count < 4 {
            continue;
        }
        let m = strip.panel_count / 2;
        let p0 = strip.panel_start;
        let area_weight = strip.strip_area / s_ref;
        let strip_cl = strip_cn.get(s_idx).copied().unwrap_or(0.0);

        // Native wrap-around order (`0x410a39..0x41100e`):
        //   backward half: upper panels reversed `m-1 ..= 0` (upper TE -> LE)
        //   forward half:  lower panels forward  `0 .. m`    (LE -> lower TE)
        let counter = 2 * m;
        let mut pts_3d = Vec::with_capacity(counter);
        let mut raw_cp = Vec::with_capacity(counter);
        for j in (0..m).rev() {
            pts_3d.push(mesh.panels[p0 + j].centroid);
            raw_cp.push(panel_flows[p0 + j].cp);
        }
        for j in 0..m {
            pts_3d.push(mesh.panels[p0 + m + j].centroid);
            raw_cp.push(panel_flows[p0 + m + j].cp);
        }

        // Dihedral roll into 2D airfoil plane (`float_array_work_transform`, 0x40b8dd)
        let te_p = &mesh.panels[p0 + m - 1];
        let te_mid = te_p.corners[2].add(te_p.corners[3]).scale(0.5);
        let span_te = te_p.corners[3].sub(te_p.corners[2]);
        let roll_rad = span_te.y.atan2(span_te.z);

        let mut x2d = Vec::with_capacity(counter);
        let mut y2d = Vec::with_capacity(counter);
        for &pt in &pts_3d {
            let rot = if roll_rad.abs() > 1.0e-7 {
                rotate_point_rad(pt, Vec3::default(), te_mid, -roll_rad, 0.0, 0.0)
            } else {
                pt
            };
            x2d.push(rot.x);
            y2d.push(rot.y);
        }

        // Normalize coordinates by 2D section chord (`0x411019..0x411112`)
        let le_p = &mesh.panels[p0];
        let le_mid_3d = le_p.corners[0].add(le_p.corners[1]).scale(0.5);
        let le_2d = if roll_rad.abs() > 1.0e-7 {
            rotate_point_rad(le_mid_3d, Vec3::default(), te_mid, -roll_rad, 0.0, 0.0)
        } else {
            le_mid_3d
        };
        let chord = (te_mid.x - le_2d.x).hypot(te_mid.y - le_2d.y).max(1.0e-5);
        let x_min = x2d.iter().copied().fold(f64::INFINITY, f64::min);
        let y_te_ref = 0.5 * (y2d[0] + y2d[counter - 1]);

        let x_norm: Vec<f64> = x2d.iter().map(|&x| (x - x_min) / chord).collect();
        let y_norm: Vec<f64> = y2d.iter().map(|&y| (y - y_te_ref) / chord).collect();
        let re_strip = (re_ref * (chord / b_ref)).max(1.0e4);

        // Stagnation split (`spanwise_mirror_split`, 0x41a821)
        let split = spanwise_mirror_split(&x_norm, &y_norm, &raw_cp);

        let Some(tbl1) = build_invar_table(
            &split.side1_x,
            &split.side1_y,
            &split.side1_cp,
            mach,
            re_strip,
        ) else {
            continue;
        };
        let Some(tbl2) = build_invar_table(
            &split.side2_x,
            &split.side2_y,
            &split.side2_cp,
            mach,
            re_strip,
        ) else {
            continue;
        };

        let lam1 = march_cohen_reshotko_laminar(&tbl1, fixed_x_tr, true);
        let res1 = march_nash_macdonald_turbulent(&tbl1, lam1, strip_cl, strip_cl >= 0.0);

        let lam2 = march_cohen_reshotko_laminar(&tbl2, fixed_x_tr, true);
        let res2 = march_nash_macdonald_turbulent(&tbl2, lam2, strip_cl, strip_cl < 0.0);

        if res1.aborted || res2.aborted {
            // Native `0x40d09f`: skip history update & Squire–Young (`CX_SK-Y += 0`)
            continue;
        }

        // Accumulate strip drag (`0x41171b..0x41179d`)
        let cd_f = res1.cd_friction + res2.cd_friction;
        let cd_sy = compute_squire_young_wake_drag(&tbl1, &res1, &tbl2, &res2, mach);
        total_cx_fric += area_weight * cd_f;
        total_cx_sky += area_weight * cd_sy;

        // Reassemble normalized delta* into full wrap-around strip order (`0x419d24`)
        let mut dstar_calc = vec![0.0_f64; counter];
        for (i, &ds_val) in res1.delta_star.iter().enumerate() {
            let orig = split.pivot.saturating_sub(i);
            if orig < counter {
                dstar_calc[orig] = ds_val;
            }
        }
        for (i, &ds_val) in res2.delta_star.iter().enumerate().skip(1) {
            let orig = split.pivot + i;
            if orig < counter {
                dstar_calc[orig] = ds_val;
            }
        }

        // Under-relax delta* and Cp against history (`smooth_viscous_history`, 0x419d24)
        let omega1 = HISTORY_OMEGA_BASE
            + HISTORY_OMEGA_RATE * (strip_cl.abs() * HISTORY_CL_SCALE).min(1.0);
        let omega2 = HISTORY_OMEGA_BASE;
        let (dstar_blend, cp_blend) = if v_iter == 0 || history.strip_dstar[s_idx].len() != counter
        {
            history.strip_dstar[s_idx] = dstar_calc.clone();
            history.strip_cp[s_idx] = raw_cp.clone();
            (dstar_calc, raw_cp)
        } else {
            let mut ds_out = vec![0.0_f64; counter];
            let mut cp_out = vec![0.0_f64; counter];
            for k in 0..counter {
                let w = if k <= split.pivot { omega1 } else { omega2 };
                ds_out[k] =
                    history.strip_dstar[s_idx][k] + w * (dstar_calc[k] - history.strip_dstar[s_idx][k]);
                cp_out[k] =
                    history.strip_cp[s_idx][k] + w * (raw_cp[k] - history.strip_cp[s_idx][k]);
            }
            history.strip_dstar[s_idx] = ds_out.clone();
            history.strip_cp[s_idx] = cp_out.clone();
            (ds_out, cp_out)
        };

        // Compute displacement flux q*(k) = delta*_norm(k) * (Ue/U_inf)(k) * c (`0x4111a9..0x4112c3`)
        let q_flux: Vec<f64> = (0..counter)
            .map(|k| dstar_blend[k] * ue_from_cp(cp_blend[k], mach) * chord)
            .collect();

        // Cumulative arc length along normalized contour * chord (`0x4112c3`)
        let mut s_arc = vec![0.0_f64; counter];
        for k in 1..counter {
            s_arc[k] = s_arc[k - 1]
                + chord * (x_norm[k] - x_norm[k - 1]).hypot(y_norm[k] - y_norm[k - 1]).max(1.0e-5);
        }

        // Exact 3-point Lagrange derivative stencil `dq / ds_table` (`0x41142d..0x41149a`)
        let dq_ds = lagrange_3pt_derivative(&s_arc, &q_flux);

        // Scatter transpiration normal blowing velocity `v_blow = +d(Ue*delta*)/ds_stream`:
        // - Backward half (`0..m`, upper TE -> LE): `ds_table = -ds_stream` -> `v_blow = -dq_ds`
        // - Forward half (`m..2m`, LE -> lower TE): `ds_table = +ds_stream` -> `v_blow = +dq_ds`
        for j in 0..m {
            let panel_up = p0 + (m - 1 - j);
            let panel_lo = p0 + m + j;
            transpiration_vn[panel_up] = (-dq_ds[j]).clamp(-0.15, 0.15);
            transpiration_vn[panel_lo] = (dq_ds[m + j]).clamp(-0.15, 0.15);
        }
    }

    // =========================================================================
    // Phase 2: Fuselage / non-lifting body longitudinal meridians (`0x4117a2..0x4120b6`)
    // =========================================================================
    // Group contiguous NonLifting strips belonging to the same fuselage element with
    // matching circumferential panel count `n_circ`.
    let mut meridian_idx = 0usize;
    let mut s_cursor = 0usize;
    while s_cursor < mesh.strips.len() {
        let st0 = &mesh.strips[s_cursor];
        if st0.kind != StripKind::NonLifting || st0.panel_count == 0 {
            s_cursor += 1;
            continue;
        }
        let elem_id = st0.element_id;
        let is_mir = st0.is_mirrored;
        let n_circ = st0.panel_count;
        let mut s_end = s_cursor + 1;
        while s_end < mesh.strips.len()
            && mesh.strips[s_end].kind == StripKind::NonLifting
            && mesh.strips[s_end].element_id == elem_id
            && mesh.strips[s_end].is_mirrored == is_mir
            && mesh.strips[s_end].panel_count == n_circ
        {
            s_end += 1;
        }

        let n_bays = s_end - s_cursor;
        if n_bays >= 2 {
            for col in 0..n_circ {
                let mut col_panels = Vec::with_capacity(n_bays);
                let mut col_area = 0.0_f64;
                for s_i in s_cursor..s_end {
                    let p_idx = mesh.strips[s_i].panel_start + col;
                    col_panels.push(p_idx);
                    col_area += mesh.panels[p_idx].area;
                }
                let p_nose = mesh.panels[col_panels[0]].centroid;
                let p_tail = mesh.panels[col_panels[n_bays - 1]].centroid;
                let body_len = p_tail.sub(p_nose).norm().max(1.0e-4);
                let axis = p_tail.sub(p_nose).scale(1.0 / body_len);

                let mut x_m = Vec::with_capacity(n_bays);
                let mut y_m = Vec::with_capacity(n_bays);
                let mut cp_m = Vec::with_capacity(n_bays);
                let mut vmag_m = Vec::with_capacity(n_bays);

                for &p_idx in &col_panels {
                    let d = mesh.panels[p_idx].centroid.sub(p_nose);
                    let along = d.dot(axis);
                    let perp = (d.norm_sq() - along * along).max(0.0).sqrt();
                    x_m.push(along / body_len);
                    y_m.push(perp / body_len);
                    cp_m.push(panel_flows[p_idx].cp);
                    vmag_m.push(panel_flows[p_idx].velocity.norm().max(0.05));
                }

                let re_body = (re_ref * (body_len / b_ref)).max(1.0e4);
                if let Some(tbl) = build_invar_table(&x_m, &y_m, &cp_m, mach, re_body) {
                    let lam = march_cohen_reshotko_laminar(&tbl, fixed_x_tr, true);
                    let res = march_nash_macdonald_turbulent(&tbl, lam, 0.0, false);
                    if !res.aborted {
                        // Native `0x41206d`: fuselage contributes ONLY to `CX_TREN`, never `CX_SK-Y`
                        total_cx_fric += res.cd_friction * (col_area / s_ref);

                        while history.body_dstar.len() <= meridian_idx {
                            history.body_dstar.push(Vec::new());
                            history.body_cp.push(Vec::new());
                        }
                        let dstar_blend = if v_iter == 0
                            || history.body_dstar[meridian_idx].len() != n_bays
                        {
                            history.body_dstar[meridian_idx] = res.delta_star.clone();
                            history.body_cp[meridian_idx] = cp_m.clone();
                            res.delta_star
                        } else {
                            let mut out = vec![0.0_f64; n_bays];
                            for (k, slot) in out.iter_mut().enumerate().take(n_bays) {
                                *slot = history.body_dstar[meridian_idx][k]
                                    + HISTORY_OMEGA_BASE
                                        * (res.delta_star[k]
                                            - history.body_dstar[meridian_idx][k]);
                            }
                            history.body_dstar[meridian_idx] = out.clone();
                            out
                        };

                        // Fuselage transpiration (`0x411cc2..0x41206d`): uses stored `|V_total|`
                        let q_flux: Vec<f64> = (0..n_bays)
                            .map(|k| dstar_blend[k] * vmag_m[k] * body_len)
                            .collect();
                        let mut s_arc = vec![0.0_f64; n_bays];
                        for k in 1..n_bays {
                            s_arc[k] = s_arc[k - 1]
                                + body_len * (x_m[k] - x_m[k - 1]).hypot(y_m[k] - y_m[k - 1]).max(1.0e-5);
                        }
                        let dq_ds = lagrange_3pt_derivative(&s_arc, &q_flux);
                        for (k, &p_idx) in col_panels.iter().enumerate() {
                            transpiration_vn[p_idx] = dq_ds[k].clamp(-0.08, 0.08);
                        }
                    }
                }
                meridian_idx += 1;
            }
        }
        s_cursor = s_end;
    }

    ViscousResult {
        cx_friction: total_cx_fric,
        cx_sky: total_cx_sky,
        transpiration_vn,
    }
}

/// Convert `Cp` to dimensionless isentropic edge speed `U_e / U_inf` (`0x4111a9..0x411247`).
#[inline]
fn ue_from_cp(cp: f64, mach: f64) -> f64 {
    let m2 = mach * mach;
    if m2 >= MACH_SQ_EPS {
        let p_rat = (1.0 + 0.5 * GAMMA_AIR * m2 * cp).max(0.05);
        let g1 = 0.5 * (GAMMA_AIR - 1.0);
        let exp = (GAMMA_AIR - 1.0) / GAMMA_AIR;
        let u_sq = (1.0 - (p_rat.powf(exp) - 1.0) / (g1 * m2)).clamp(0.01, 9.0);
        u_sq.sqrt()
    } else {
        (1.0 - cp).clamp(0.01, 9.0).sqrt()
    }
}

/// Exact 3-point non-uniform Lagrange derivative stencil with clamped endpoints
/// (`0x41142d..0x41149a` and `0x411e8e..0x411efb`).
fn lagrange_3pt_derivative(s: &[f64], q: &[f64]) -> Vec<f64> {
    let n = s.len().min(q.len());
    let mut out = vec![0.0_f64; n];
    if n < 2 {
        return out;
    }
    if n == 2 {
        let d = (q[1] - q[0]) / (s[1] - s[0]).max(1.0e-6);
        out[0] = d;
        out[1] = d;
        return out;
    }
    for i in 1..(n - 1) {
        let s0 = s[i - 1];
        let s1 = s[i];
        let s2 = s[i + 1];
        let d01 = s0 - s1;
        let d12 = s1 - s2;
        let d02 = s0 - s2;
        if d01.abs() < 1.0e-8 || d12.abs() < 1.0e-8 || d02.abs() < 1.0e-8 {
            out[i] = 0.0;
            continue;
        }
        let term1 = ((q[i - 1] - q[i]) * d12) / d01;
        let term2 = ((q[i] - q[i + 1]) * d01) / d12;
        out[i] = (term1 + term2) / d02;
    }
    // Native endpoint clamping (`DAT_00d6a920 = DAT_00d6a928`, `F64_00d6a918[N] = F64_00d6a910[N]`)
    out[0] = out[1];
    out[n - 1] = out[n - 2];
    out
}
