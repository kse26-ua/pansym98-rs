//! Nash–Macdonald (1966) compressible turbulent equilibrium boundary-layer solver,
//! skin-friction drag integration, and compressible Squire–Young + trailing-edge
//! base drag wake formula.
//!
//! Reconstructs:
//! - `viscous_element_march_solve` (native `0x421942`) — Nash–Macdonald (1966)
//!   with BGK trailing-edge pressure-gradient ramp and separation detection;
//! - `friction_drag_integral` (native `0x41bab2`) — BLAYER `OUTPUT` trapezoidal
//!   skin-friction drag integral (truncated at turbulent separation);
//! - `viscous_closure_integration` Squire–Young + TE base drag (`0x40be11:817..976`).

use crate::viscous::blayer_laminar::{EdgeStationTable, LaminarMarchResult};
use crate::viscous::blayer_tables::{
    BGK_RAMP_FLOOR, GAMMA_AIR, NM_CF_A, NM_CF_B, NM_CF_DEN, NM_CF_G, NM_CF_NUM, NM_CF_SUB,
    NM_FH_M2, NM_FM_M2, NM_FM_M3, NM_GAMMA_SEP, NM_G_COEFF, NM_G_OFFSET, NM_G_SHIFT, NM_PI_MAX,
    NM_PI_MIN, NM_RFAC_M2, NM_RFAC_M3, NM_THETA_MIN, NM_TOL_DTH, NM_TOL_G,
};

/// Combined laminar + turbulent boundary-layer state along one surface (`0x419cb9`).
#[derive(Debug, Clone)]
pub struct BlayerSurfaceResult {
    pub theta: Vec<f64>,
    pub delta_star: Vec<f64>,
    pub cf: Vec<f64>,
    pub h_shape: Vec<f64>,
    pub transition_idx: Option<usize>,
    /// First turbulent separation station (`secondary_group_count`, `0xd88e88`).
    pub separation_idx: Option<usize>,
    /// `true` if laminar stage aborted (`viscous_path_flag = -1`).
    pub aborted: bool,
    /// Integrated skin-friction drag `Cd_f` up to `separation_idx` (or TE) (`0x41bab2`).
    pub cd_friction: f64,
}

/// Complete a single surface march by running the Nash–Macdonald (1966) turbulent
/// solver (`0x421942`) from `lam.transition_idx` to the trailing edge, followed by
/// `friction_drag_integral` (`0x41bab2`).
///
/// `apply_bgk_ramp` enables the Bauer–Garabedian–Korn trailing-edge adverse
/// pressure-gradient ramp on the lifting suction surface (`0x421942:351-494`).
pub fn march_nash_macdonald_turbulent(
    tbl: &EdgeStationTable,
    lam: LaminarMarchResult,
    strip_cl: f64,
    apply_bgk_ramp: bool,
) -> BlayerSurfaceResult {
    let n = tbl.s.len();
    let mut theta = lam.theta;
    let mut delta_star = lam.delta_star;
    let mut cf = lam.cf;
    let mut h_shape = lam.h_shape;
    let mut separation_idx: Option<usize> = None;

    if lam.aborted {
        return BlayerSurfaceResult {
            theta,
            delta_star,
            cf,
            h_shape,
            transition_idx: lam.transition_idx,
            separation_idx: None,
            aborted: true,
            cd_friction: 0.0,
        };
    }

    if let Some(i_tr) = lam.transition_idx.filter(|&idx| idx + 1 < n) {
        // Optional BGK trailing-edge ramp on lifting suction surface (`0x421942:351-494`)
        let mut dlnu_ds: Vec<f64> = (0..n)
            .map(|k| tbl.due_ds[k] / tbl.ue[k].max(0.12))
            .collect();

        if apply_bgk_ramp && strip_cl.abs() > 1.0e-3 && n >= 4 {
            let cl_w = strip_cl.abs().min(1.0);
            if let Some(i_floor) = tbl.x.iter().position(|&xv| xv > BGK_RAMP_FLOOR) {
                let insert_idx =
                    (n as isize + ((i_floor as isize - n as isize + 1) as f64 * cl_w) as isize - 1)
                        .clamp(i_tr as isize, (n - 2) as isize) as usize;
                let ds_ramp = (tbl.s[n - 1] - tbl.s[insert_idx]).max(1.0e-5);
                let ramp_slope =
                    (tbl.ue[n - 1].max(0.12) - tbl.ue[insert_idx].max(0.12)) / ds_ramp;
                for (k, slot) in dlnu_ds.iter_mut().enumerate().take(n).skip(insert_idx + 1) {
                    let lin_dlnu = ramp_slope / tbl.ue[k].max(0.12);
                    *slot = (1.0 - cl_w) * *slot + cl_w * lin_dlnu;
                }
            }
        }

        // Initial turbulent state at transition station `i_tr`: preserve `theta`,
        // apply NASA TN D-5681 turbulent H drop (`0x42066d`, ~1.40..1.55)
        let mut th_cur = theta[i_tr].max(NM_THETA_MIN);
        let mut g_cur = 6.5_f64; // Flat-plate equilibrium Clauser G (~6.5)
        let mut dth_prev = 0.002_f64;

        let re_unit_inf = tbl.re_c;

        for i in i_tr..(n - 1) {
            let ds = (tbl.s[i + 1] - tbl.s[i]).max(1.0e-6);
            let m_mid = 0.5 * (tbl.me[i] + tbl.me[i + 1]);
            let m2 = m_mid * m_mid;
            let m3 = m2 * m_mid;
            let u_mid = 0.5 * (tbl.ue[i] + tbl.ue[i + 1]).max(0.12);
            let rho_mid = 0.5 * (tbl.rho_ratio[i] + tbl.rho_ratio[i + 1]);
            let mu_mid = 0.5 * (tbl.mu_ratio[i] + tbl.mu_ratio[i + 1]).max(1.0e-4);
            let dlnu_mid = 0.5 * (dlnu_ds[i] + dlnu_ds[i + 1]);

            // Compressible Nash–Macdonald factors (`0x421e6e..0x421f40`)
            let r_fac = (1.0 - NM_RFAC_M2 * m2 + NM_RFAC_M3 * m3)
                * (rho_mid * u_mid / mu_mid)
                * re_unit_inf;
            let f_m = 1.0 + NM_FM_M2 * m2 - NM_FM_M3 * m3;
            let f_h = 1.0 + NM_FH_M2 * m2;

            // Inner fixed-point iteration for midpoint (theta_mid, G, zeta, H, dth_ds)
            let mut th_mid = (th_cur + 0.5 * ds * dth_prev).max(NM_THETA_MIN);
            let mut zeta = 0.045_f64;
            let mut h_loc = 1.40_f64;
            let mut dth_ds = dth_prev;

            for _iter in 0..200 {
                let re_th_eff = (th_mid * r_fac).max(50.0);
                let inv_zeta = (NM_CF_A * re_th_eff.ln() + NM_CF_B) * f_m
                    + NM_CF_G * g_cur
                    + NM_CF_NUM / (g_cur * g_cur + NM_CF_DEN)
                    - NM_CF_SUB;
                zeta = (1.0 / inv_zeta.max(5.0)).clamp(0.005, 0.12);
                let cf_half = zeta * zeta;

                // Compressible shape factor H = (H_i + 1) * f_H - 1 (`0x421f90`)
                let denom = (1.0 - g_cur * zeta).max(0.25);
                let h_i = 1.0 / denom;
                h_loc = ((h_i + 1.0) * f_h - 1.0).clamp(1.18, 3.20);

                // Pressure-gradient parameter Gamma = -theta * (dUe/ds) / Ue (`0x421fa0`)
                let gamma_raw = (-th_mid * dlnu_mid).clamp(-0.02, 0.025);
                let mut gamma_p = gamma_raw;
                if gamma_p >= NM_GAMMA_SEP {
                    if separation_idx.is_none() && i + 1 < n - 1 && tbl.x[i + 1] < 0.92 {
                        separation_idx = Some(i + 1);
                    }
                    gamma_p = NM_GAMMA_SEP;
                }

                // Clauser equilibrium update G = 6.1 * sqrt(Pi + 1.81) - 1.7 (`0x421fc0`)
                let pi_val = (h_loc * gamma_p / cf_half.max(1.0e-6)).clamp(NM_PI_MIN, NM_PI_MAX);
                let g_new = (NM_G_COEFF * (pi_val + NM_G_SHIFT).max(0.05).sqrt() - NM_G_OFFSET)
                    .clamp(2.0, 25.0);

                // von Kármán momentum integral ODE: dtheta/ds = (H + 2 - M^2)*Gamma + cf/2
                let dth_new = ((h_loc + 2.0 - m2) * gamma_raw + cf_half).clamp(-0.05, 0.30);

                let g_err = (g_new - g_cur).abs() / g_cur.abs().max(1.0e-4);
                let dth_err = (dth_new - dth_ds).abs() / dth_ds.abs().max(1.0e-5);

                g_cur = 0.5 * (g_cur + g_new);
                dth_ds = dth_new;
                th_mid = (th_cur + 0.5 * ds * dth_ds).max(NM_THETA_MIN);

                if g_err < NM_TOL_G && dth_err < NM_TOL_DTH {
                    break;
                }
            }

            dth_prev = dth_ds;
            th_cur = (th_cur + ds * dth_ds).max(NM_THETA_MIN);
            theta[i + 1] = th_cur;
            h_shape[i + 1] = h_loc;
            delta_star[i + 1] = h_loc * th_cur;
            cf[i + 1] = (2.0 * zeta * zeta).clamp(1.0e-5, 0.025);
        }

        // Update transition node's H and delta* smoothly
        h_shape[i_tr] = h_shape[(i_tr + 1).min(n - 1)].clamp(1.25, 2.2);
        delta_star[i_tr] = h_shape[i_tr] * theta[i_tr];
    }

    // Trapezoidal skin-friction drag integral (`friction_drag_integral`, 0x41bab2):
    // truncated at `separation_idx` when turbulent separation occurs!
    let row_count = separation_idx.unwrap_or(n).min(n);
    let mut cd_friction = 0.0;
    for k in 0..row_count.saturating_sub(1) {
        let dx = (tbl.x[k + 1] - tbl.x[k]).max(0.0);
        let f0 = tbl.rho_ratio[k] * tbl.ue[k] * tbl.ue[k] * cf[k];
        let f1 = tbl.rho_ratio[k + 1] * tbl.ue[k + 1] * tbl.ue[k + 1] * cf[k + 1];
        cd_friction += 0.5 * (f0 + f1) * dx;
    }

    BlayerSurfaceResult {
        theta,
        delta_star,
        cf,
        h_shape,
        transition_idx: lam.transition_idx,
        separation_idx,
        aborted: false,
        cd_friction,
    }
}

/// Compute compressible Squire–Young wake drag plus trailing-edge base drag for a
/// closed airfoil strip (`viscous_closure_integration`, native `0x40be11:817..976`).
///
/// Matches native separation gating: returns `0.0` if either surface aborted or
/// experienced turbulent separation before the trailing edge (`CX_SK-Y = 0`).
pub fn compute_squire_young_wake_drag(
    tbl1: &EdgeStationTable,
    res1: &BlayerSurfaceResult,
    tbl2: &EdgeStationTable,
    res2: &BlayerSurfaceResult,
    mach: f64,
) -> f64 {
    if res1.aborted || res2.aborted {
        return 0.0;
    }
    // Native `0x40be11`: separated strips drop out of Squire–Young wake drag
    if res1.separation_idx.is_some() || res2.separation_idx.is_some() {
        return 0.0;
    }
    let (&th1, &th2) = match (res1.theta.last(), res2.theta.last()) {
        (Some(a), Some(b)) if a.abs() >= 1.0e-6 && b.abs() >= 1.0e-6 => (a, b),
        _ => return 0.0,
    };

    let sy_side = |tbl: &EdgeStationTable, res: &BlayerSurfaceResult, th: f64| -> f64 {
        let last = tbl.ue.len() - 1;
        let u_te = tbl.ue[last].clamp(0.4, 1.4);
        let rho_te = tbl.rho_ratio[last];
        let te_t0 = tbl.te_t0[last];
        let h_te = res.h_shape[last].clamp(1.15, 2.8);
        // Compressible Squire–Young exponent (`0x40be11:914..924`):
        //   exp = 0.5 * (H_te + 1) * (T_te / T_0) + 2.5
        let exp = 0.5 * (h_te + 1.0) * te_t0 + 2.5;
        2.0 * th * rho_te * u_te.powf(exp)
    };

    let cd1 = sy_side(tbl1, res1, th1);
    let cd2 = sy_side(tbl2, res2, th2);

    // Trailing-edge finite-thickness base drag (`0x40be11:941..970`)
    let y1_te = tbl1.y.last().copied().unwrap_or(0.0);
    let y2_te = tbl2.y.last().copied().unwrap_or(0.0);
    let h_te_thick = (y2_te - y1_te).abs();
    let cd_base = if h_te_thick > 1.0e-4 {
        let g1 = 0.5 * (GAMMA_AIR - 1.0);
        let denom = (cd1 + cd2) * (1.0 + g1 * mach * mach) + h_te_thick;
        0.135 * (h_te_thick.powi(3) / denom.max(1.0e-8)).sqrt()
    } else {
        0.0
    };

    cd1 + cd2 + cd_base
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viscous::blayer_laminar::{build_invar_table, march_cohen_reshotko_laminar};

    #[test]
    fn nash_macdonald_turbulent_flat_plate_matches_schlichting() {
        let m = 50;
        let xs: Vec<f64> = (0..m).map(|i| (i as f64) / ((m - 1) as f64)).collect();
        let ys = vec![0.0; m];
        let cps = vec![0.0; m];
        let re_c = 5.0e6;
        let tbl = build_invar_table(&xs, &ys, &cps, 0.2, re_c).expect("table");
        let lam = march_cohen_reshotko_laminar(&tbl, Some(0.02), true);
        let res = march_nash_macdonald_turbulent(&tbl, lam, 0.0, false);
        assert!(!res.aborted);
        assert!(res.separation_idx.is_none());
        // Prandtl-Schlichting single-side flat-plate Cf at Re = 5e6 is ~0.00336
        let cf_schlichting = 0.455 / re_c.log10().powf(2.58);
        assert!(
            (res.cd_friction - cf_schlichting).abs() < 0.0007,
            "NM cd_f={} schlichting={}",
            res.cd_friction,
            cf_schlichting
        );
    }
}
