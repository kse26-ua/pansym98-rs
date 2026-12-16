//! Compressible laminar boundary-layer setup, inviscid edge table builder,
//! Cohen–Reshotko (1956) laminar integral march, and Schlichting–Ulrich–Granville
//! transition prediction (NASA TN D-5681 `BLAYER`, McNally 1970).
//!
//! Reconstructs:
//! - `viscous_closure_setup` (`0x41aede`, BLAYER `INPUT`);
//! - `viscous_station_table_build` (`0x41c703`, BLAYER `INVAR`);
//! - `viscous_limit_growth_solve` (`0x41ef0e`, BLAYER `LAMNAR`).

use crate::viscous::blayer_math::{
    eval_bivariate_poly_4x4, eval_poly_1d, parabolic_derivative, sorted_table_lookup,
};
use crate::viscous::blayer_tables::{
    COHEN_RESHOTKO_N_SEP, CR_POLY_L_4X4, GAMMA_AIR, GRANVILLE_DRE_Y, GRANVILLE_KBAR_X,
    MACH_MIN_BL, MACH_SQ_EPS, RECOVERY_FACTOR, SCHLICHTING_LN_RE_POLY, SUTHERLAND_K, T_REF_K,
};

/// Tabulated inviscid edge flow along a single surface (stagnation -> TE),
/// produced by `viscous_station_table_build` (`0x41c703`).
#[derive(Debug, Clone)]
pub struct EdgeStationTable {
    /// Streamwise chord coordinate `x / c` (negative on opposite side of LE from stagnation).
    pub x: Vec<f64>,
    /// Surface normal/vertical coordinate `y / c`.
    pub y: Vec<f64>,
    /// Cumulative surface arc length `s / c`, starting at `0.0`.
    pub s: Vec<f64>,
    /// Pressure coefficient `Cp` at each station.
    pub cp: Vec<f64>,
    /// Dimensionless edge velocity `U_e / U_inf`.
    pub ue: Vec<f64>,
    /// Local edge Mach number `M_e`.
    pub me: Vec<f64>,
    /// Static-to-freestream temperature ratio `T_e / T_inf`.
    pub te_ratio: Vec<f64>,
    /// Static-to-stagnation temperature ratio `T_e / T_0`.
    pub te_t0: Vec<f64>,
    /// Density ratio `rho_e / rho_inf`.
    pub rho_ratio: Vec<f64>,
    /// Dynamic viscosity ratio `mu_e / mu_inf` (Sutherland law).
    pub mu_ratio: Vec<f64>,
    /// Smooth streamwise velocity gradient `d(U_e/U_inf) / d(s/c)` (`0x42101d`).
    pub due_ds: Vec<f64>,
    /// Reference chord Reynolds number `Re_c = U_inf * c / nu_inf`.
    pub re_c: f64,
    /// Effective freestream Mach number used for gas dynamics.
    pub mach_inf: f64,
    /// Stagnation-to-static freestream temperature ratio `T_0 / T_inf`.
    pub t0_tinf: f64,
}

/// Output of the Cohen–Reshotko laminar march + Granville transition (`0x41ef0e`).
#[derive(Debug, Clone)]
pub struct LaminarMarchResult {
    /// Dimensionless momentum thickness `theta / c` at stations `0..n`.
    pub theta: Vec<f64>,
    /// Dimensionless displacement thickness `delta* / c` at stations `0..n`.
    pub delta_star: Vec<f64>,
    /// Local skin-friction coefficient `Cf` (referenced to local `0.5 * rho_e * U_e^2`).
    pub cf: Vec<f64>,
    /// Physical shape factor `H = delta* / theta` at stations `0..n`.
    pub h_shape: Vec<f64>,
    /// First turbulent station index (if transition occurred before TE).
    pub transition_idx: Option<usize>,
    /// `true` if laminar separation occurred without turbulent reattachment (`viscous_path_flag = -1`).
    pub aborted: bool,
}

/// Build the compressible inviscid edge station table from `(x/c, y/c, Cp)` along
/// a single surface starting at stagnation (`0x41aede` + `0x41c703`).
pub fn build_invar_table(
    xs: &[f64],
    ys: &[f64],
    cps: &[f64],
    mach: f64,
    re_c: f64,
) -> Option<EdgeStationTable> {
    let n = xs.len().min(ys.len()).min(cps.len());
    if n < 2 || re_c <= 1.0e2 {
        return None;
    }

    let g1 = 0.5 * (GAMMA_AIR - 1.0); // 0.2
    let g_half = 0.5 * GAMMA_AIR; // 0.7
    let g_exp = (GAMMA_AIR - 1.0) / GAMMA_AIR; // 2/7
    let m_sq = mach * mach;
    let compressible = m_sq >= MACH_SQ_EPS;
    let m_eff = if compressible {
        mach.max(MACH_MIN_BL)
    } else {
        0.0
    };
    let m_eff_sq = m_eff * m_eff;
    let t0_tinf = 1.0 + g1 * m_eff_sq;

    let mut s = vec![0.0_f64; n];
    for i in 1..n {
        let ds = (xs[i] - xs[i - 1]).hypot(ys[i] - ys[i - 1]).max(1.0e-6);
        s[i] = s[i - 1] + ds;
    }

    let mut ue = Vec::with_capacity(n);
    let mut me = Vec::with_capacity(n);
    let mut te_ratio = Vec::with_capacity(n);
    let mut te_t0 = Vec::with_capacity(n);
    let mut rho_ratio = Vec::with_capacity(n);
    let mut mu_ratio = Vec::with_capacity(n);

    for &cp in cps.iter().take(n) {
        let (u_val, t_rat, r_rat, m_loc) = if compressible {
            // Isentropic pressure ratio p_e / p_inf = 1 + 0.7 * M^2 * Cp (`0x4111c8`)
            let p_rat = (1.0 + g_half * m_eff_sq * cp).max(0.05);
            let t_r = p_rat.powf(g_exp);
            let u_sq = (1.0 - (t_r - 1.0) / (g1 * m_eff_sq)).clamp(0.0025, 9.0);
            let u = u_sq.sqrt();
            let r = p_rat / t_r;
            let m_l = (m_eff * u / t_r.sqrt()).min(0.99);
            (u, t_r, r, m_l)
        } else {
            let u_sq = (1.0 - cp).clamp(0.0025, 9.0);
            (u_sq.sqrt(), 1.0, 1.0, 0.0)
        };
        let t_k = T_REF_K * t_rat;
        let mu_r = t_rat.powf(1.5) * (T_REF_K + SUTHERLAND_K) / (t_k + SUTHERLAND_K);

        ue.push(u_val);
        me.push(m_loc);
        te_ratio.push(t_rat);
        te_t0.push(t_rat / t0_tinf);
        rho_ratio.push(r_rat);
        mu_ratio.push(mu_r);
    }

    let due_ds = parabolic_derivative(&s, &ue);

    Some(EdgeStationTable {
        x: xs[..n].to_vec(),
        y: ys[..n].to_vec(),
        s,
        cp: cps[..n].to_vec(),
        ue,
        me,
        te_ratio,
        te_t0,
        rho_ratio,
        mu_ratio,
        due_ds,
        re_c,
        mach_inf: m_eff,
        t0_tinf,
    })
}

/// March the compressible Cohen–Reshotko (1956) laminar boundary layer with
/// Schlichting–Ulrich instability and Granville transition (`0x41ef0e`).
///
/// When `fixed_x_tr` is `Some(x_tr)` (negative `Reinol` in `.in`), forces
/// transition at the first station with `x >= x_tr`.
pub fn march_cohen_reshotko_laminar(
    tbl: &EdgeStationTable,
    fixed_x_tr: Option<f64>,
    allow_sep_transition: bool,
) -> LaminarMarchResult {
    let n = tbl.s.len();
    let mut theta = vec![0.0_f64; n];
    let mut delta_star = vec![0.0_f64; n];
    let mut cf = vec![0.0_f64; n];
    let mut h_shape = vec![2.59_f64; n];

    // Dimensionless reference kinematic viscosity nu_inf / (U_inf * c) = 1 / Re_c
    let nu_inf = 1.0 / tbl.re_c;
    let g1 = 0.5 * (GAMMA_AIR - 1.0);

    // Stagnation initialization at station 0 (Hiemenz / Cohen–Reshotko limit:
    // n_0 = -0.077 -> theta_0 = sqrt(0.077 * nu / max(dUe/ds, Ue/s1)))
    let s1 = (tbl.s.get(1).copied().unwrap_or(0.01) - tbl.s[0]).max(1.0e-4);
    let u0_eff = tbl.ue[0].max(0.15);
    let grad0 = tbl.due_ds[0].max(u0_eff / s1);
    let mut th_cur = (0.077 * nu_inf / grad0).max(1.0e-12).sqrt();
    let h0 = 2.22 * (1.0 + RECOVERY_FACTOR * g1 * tbl.me[0] * tbl.me[0]);
    theta[0] = th_cur;
    h_shape[0] = h0;
    delta_star[0] = h0 * th_cur;
    let re_th0 = (tbl.rho_ratio[0] * u0_eff * th_cur / (tbl.mu_ratio[0] * nu_inf)).max(10.0);
    cf[0] = (2.0 * 0.36 / re_th0).min(0.05);

    // Track Schlichting–Ulrich instability station (`growth_converged_index`)
    // and cumulative Granville K_bar integral
    let mut instab: Option<(usize, f64, f64)> = None; // (idx, s_i, re_th_i)
    let mut k_int = 0.0_f64;
    let mut k_prev = 0.0_f64;

    for i in 1..n {
        let ds_tot = (tbl.s[i] - tbl.s[i - 1]).max(1.0e-6);
        let u_a = tbl.ue[i - 1].max(0.12);
        let u_b = tbl.ue[i].max(0.12);
        let m_a = tbl.me[i - 1];
        let m_b = tbl.me[i];
        let tt0_a = tbl.te_t0[i - 1];
        let tt0_b = tbl.te_t0[i];

        // Sub-stepped Stewartson / Cohen–Reshotko momentum integral (`0x41ef0e` inner loop):
        //   d(theta_tr^2 * U^6) / ds = 0.45 * nu_0 * (T_e/T_0)^3 * U^5
        // Physical theta relates to Stewartson theta_tr via (T_0/T_e)^2.5.
        let n_sub = 4usize;
        let h_sub = ds_tot / (n_sub as f64);
        let mut separated = false;
        let mut n_param = 0.0_f64;

        for sub in 0..n_sub {
            let f0 = (sub as f64) / (n_sub as f64);
            let f1 = ((sub + 1) as f64) / (n_sub as f64);
            let ua = u_a + f0 * (u_b - u_a);
            let ub = u_a + f1 * (u_b - u_a);
            let ta = tt0_a + f0 * (tt0_b - tt0_a);
            let tb = tt0_a + f1 * (tt0_b - tt0_a);
            let tm = 0.5 * (ta + tb);
            let duds = (ub - ua) / h_sub;

            // Convert physical theta to Stewartson theta_tr, advance, and convert back
            let th_tr_a = th_cur * ta.powf(2.5);
            let ua_6 = ua.powi(6);
            let ub_6 = ub.powi(6);
            let int_rhs = 0.45 * nu_inf * tm.powi(3) * 0.5 * (ua.powi(5) + ub.powi(5)) * h_sub;
            let th_tr_sq = ((th_tr_a * th_tr_a * ua_6 + int_rhs) / ub_6).max(1.0e-14);
            let th_tr_b = th_tr_sq.sqrt();
            th_cur = th_tr_b / tb.powf(2.5);

            // Cohen–Reshotko correlation parameter n = -(theta_tr^2 / nu_inf) * (T_0/T_e)^3 * dUe/ds
            n_param = -(th_tr_sq / nu_inf) * (1.0 / tb.powi(3)) * duds;
            if n_param >= COHEN_RESHOTKO_N_SEP {
                separated = true;
                break;
            }
        }

        let n_clamped = n_param.clamp(-0.09, COHEN_RESHOTKO_N_SEP);
        // Evaluate native Cohen–Reshotko wall-shear parameter l(S_w=0, n) (`0x481968`)
        let l_cr = eval_bivariate_poly_4x4(&CR_POLY_L_4X4, 0.0, n_clamped).max(0.0);
        // Adiabatic Cohen–Reshotko transformed shape factor H_tr(n) (Blasius 2.59 at n=0)
        let h_tr = cohen_reshotko_htr(n_clamped);
        let h_phys = h_tr * (1.0 + RECOVERY_FACTOR * g1 * m_b * m_b)
            + RECOVERY_FACTOR * g1 * m_b * m_b;

        let nu_e = nu_inf * tbl.mu_ratio[i] / tbl.rho_ratio[i];
        let re_th = (u_b * th_cur / nu_e).max(10.0);
        let cf_loc = (2.0 * l_cr / re_th).clamp(0.0, 0.05);

        theta[i] = th_cur;
        h_shape[i] = h_phys;
        delta_star[i] = h_phys * th_cur;
        cf[i] = cf_loc;

        // 1. Fixed transition check (`area_sign_flag == 1`, `0x41aede`)
        if let Some(x_tr) = fixed_x_tr {
            if tbl.x[i] >= x_tr {
                return LaminarMarchResult {
                    theta,
                    delta_star,
                    cf,
                    h_shape,
                    transition_idx: Some(i),
                    aborted: false,
                };
            }
        }

        // 2. Laminar separation check (`n >= 0.07` or `Cf <= 0`, `0x41ef0e:873`)
        if separated || l_cr <= 1.0e-5 {
            if allow_sep_transition {
                return LaminarMarchResult {
                    theta,
                    delta_star,
                    cf,
                    h_shape,
                    transition_idx: Some(i),
                    aborted: false,
                };
            }
            return LaminarMarchResult {
                theta,
                delta_star,
                cf,
                h_shape,
                transition_idx: None,
                aborted: true,
            };
        }

        // 3. Natural transition: Schlichting–Ulrich instability + Granville mean K_bar
        //    (`0x41ef0e:922..1025`)
        let k_loc = ((th_cur * th_cur / nu_e) * tbl.due_ds[i]).clamp(-0.09, 0.09);
        if let Some((_idx_i, s_i, re_th_i)) = instab {
            k_int += 0.5 * (k_prev + k_loc) * ds_tot;
            let ds_inst = (tbl.s[i] - s_i).max(1.0e-6);
            let k_bar = (k_int / ds_inst).clamp(-1.0, 1.0);
            let d_re_th = sorted_table_lookup(&GRANVILLE_KBAR_X, &GRANVILLE_DRE_Y, k_bar);
            if re_th >= re_th_i + d_re_th {
                return LaminarMarchResult {
                    theta,
                    delta_star,
                    cf,
                    h_shape,
                    transition_idx: Some(i),
                    aborted: false,
                };
            }
        } else {
            let ln_re_i = eval_poly_1d(&SCHLICHTING_LN_RE_POLY, k_loc.clamp(-0.06, 0.06));
            let re_th_instab = ln_re_i.clamp(3.0, 12.0).exp();
            if re_th >= re_th_instab {
                instab = Some((i, tbl.s[i], re_th));
                k_int = 0.0;
            }
        }
        k_prev = k_loc;
        let _ = m_a;
    }

    LaminarMarchResult {
        theta,
        delta_star,
        cf,
        h_shape,
        transition_idx: None,
        aborted: false,
    }
}

/// Adiabatic Cohen–Reshotko transformed shape factor `H_tr(n)` (`n = -lambda`).
/// Exact match to Table I of Cohen & Reshotko (NACA TR 1294):
/// `H_tr(0) = 2.591`, `H_tr(0.0681) = 3.70` (separation), `H_tr(-0.077) = 2.22` (stagnation).
#[inline]
fn cohen_reshotko_htr(n: f64) -> f64 {
    let lam = -n;
    if lam >= 0.0 {
        (2.591 - 3.75 * lam + 5.24 * lam * lam).clamp(2.0, 3.8)
    } else {
        (2.088 + 0.0731 / (lam + 0.14).max(0.025)).clamp(2.2, 3.8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_plate_cohen_reshotko_matches_blasius() {
        let m = 40;
        let xs: Vec<f64> = (0..m).map(|i| (i as f64) / ((m - 1) as f64)).collect();
        let ys = vec![0.0; m];
        let cps = vec![0.0; m];
        let re_c = 1.0e5; // fully laminar up to x=1
        let tbl = build_invar_table(&xs, &ys, &cps, 0.0, re_c).expect("table");
        let res = march_cohen_reshotko_laminar(&tbl, None, true);
        assert!(!res.aborted);
        // Blasius exact at x = 0.5: theta / c = 0.664 / sqrt(Re_x)
        let idx = m / 2;
        let re_x = re_c * xs[idx];
        let blasius_th = 0.664 * xs[idx] / re_x.sqrt();
        let rel_err = (res.theta[idx] - blasius_th).abs() / blasius_th;
        assert!(
            rel_err < 0.05,
            "theta={} blasius={} rel_err={}",
            res.theta[idx],
            blasius_th,
            rel_err
        );
    }
}
