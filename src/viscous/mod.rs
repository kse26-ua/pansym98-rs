//! Quasi-2D compressible strip integral boundary-layer solver and viscous-inviscid
//! transpiration coupling.
//!
//! Reconstructs the aerodynamic closure embedded in `Pansym98.exe`:
//! - `build_viscous_profile_factors` (native `FUN_0041062a`, `0x41062a..0x412156`):
//!   extracts per-strip edge-velocity distributions `U_e(s)` along upper and lower
//!   surfaces starting from the leading-edge stagnation point, marches the 2D
//!   boundary layer on each strip, and computes Lighthill equivalent transpiration
//!   velocities `v_n = d(U_e * delta*) / ds` for viscous-inviscid decambering
//!   (`WQZKIJ ZAHOD` iterations);
//! - NASA TN D-5681 (`BLAYER`, McNally 1970) embedded at `0x419a85..0x421942`:
//!   compressible laminar integral march (Thwaites / Cohen-Reshotko), transition
//!   prediction (Michel / Granville / laminar-separation bubble), compressible
//!   turbulent integral march (Head entrainment + Ludwieg-Tillmann skin friction
//!   with Eckert reference-temperature compressibility scaling), integrated
//!   skin-friction drag `CX_TREN` (`friction_drag_integral`, `0x41bab2`), and
//!   Squire-Young trailing-edge profile drag `CX_SK-Y` (`0x40be11`).

pub mod blayer_driver;
pub mod blayer_laminar;
pub mod blayer_math;
pub mod blayer_tables;
pub mod blayer_turbulent;

pub use blayer_driver::{evaluate_native_blayer_pass, BlayerHistory};

use crate::model::{AircraftMesh, PanelFlow, StripKind, Vec3};

/// Per-panel and global outputs of one viscous boundary-layer evaluation pass.
#[derive(Debug, Clone)]
pub struct ViscousResult {
    /// Integrated skin-friction drag coefficient `CX_TREN`.
    pub cx_friction: f64,
    /// Squire-Young trailing-edge profile drag coefficient `CX_SK-Y`.
    pub cx_sky: f64,
    /// Lighthill equivalent transpiration normal velocity `v_n = d(U_e * delta*) / ds`
    /// per panel, used to perturb the Neumann boundary condition in viscous-inviscid
    /// coupling iterations.
    pub transpiration_vn: Vec<f64>,
}

/// Result of marching a 2D boundary layer along a single surface (upper or lower)
/// from stagnation (`s = 0`) to trailing edge (`s = s_te`).
struct SurfaceBlResult {
    /// Displacement thickness `delta*(s)` (dimensional, meters) at each panel station.
    delta_star: Vec<f64>,
    /// Integrated skin-friction drag contribution `int c_f (U_e/U_inf)^2 (rho_e/rho_inf) (dx/c)`.
    cd_friction: f64,
    /// Squire-Young trailing-edge profile drag contribution `2 (theta_te / c) (U_te)^(H_te + 5)/2`.
    cd_squire_young: f64,
}

/// Evaluate boundary-layer friction drag (`CX_TREN`), Squire-Young profile drag
/// (`CX_SK-Y`), and panel transpiration velocities for the entire aircraft mesh
/// given the current panel surface velocities (`0x41062a` + `0x41bab2`).
pub fn evaluate_viscous_strip_bl(
    mesh: &AircraftMesh,
    panel_flows: &[PanelFlow],
    mach: f64,
    reynolds_millions: f64,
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

    let s_ref = mesh.ref_dims.ref_area.max(1.0e-12);
    let b_ref = mesh.ref_dims.ref_chord.max(1.0e-12);

    let mut total_cx_fric = 0.0;
    let mut total_cx_sky = 0.0;

    // Precompute axial length L_body = x_max - x_min per non-lifting element ID
    // so fuselage Reynolds numbers use body length `L_body / B_ref` (native `0x411a21..0x411c72`).
    let mut body_x_bounds: Vec<(i32, f64, f64)> = Vec::new();
    for strip in &mesh.strips {
        if strip.kind != StripKind::NonLifting || strip.panel_count == 0 {
            continue;
        }
        let mut x_lo = f64::INFINITY;
        let mut x_hi = f64::NEG_INFINITY;
        for p in &mesh.panels[strip.panel_start..strip.panel_start + strip.panel_count] {
            for c in &p.corners {
                x_lo = x_lo.min(c.x);
                x_hi = x_hi.max(c.x);
            }
        }
        if let Some(entry) = body_x_bounds.iter_mut().find(|e| e.0 == strip.element_id) {
            entry.1 = entry.1.min(x_lo);
            entry.2 = entry.2.max(x_hi);
        } else {
            body_x_bounds.push((strip.element_id, x_lo, x_hi));
        }
    }

    for strip in &mesh.strips {
        if strip.panel_count == 0 {
            continue;
        }
        let area_weight = strip.strip_area / s_ref;
        let chord = strip.chord.max(1.0e-6);
        let re_strip = (re_ref * (chord / b_ref)).max(1.0e4);

        match strip.kind {
            StripKind::LiftingClosed => {
                let m = strip.panel_count / 2;
                if m < 2 {
                    continue;
                }
                let p0 = strip.panel_start;

                // Collect upper (0..m) and lower (m..2m) 3D centroids and surface speeds
                let mut pts_up = Vec::with_capacity(m);
                let mut u_up = Vec::with_capacity(m);
                let mut pts_lo = Vec::with_capacity(m);
                let mut u_lo = Vec::with_capacity(m);

                for j in 0..m {
                    let pu = &mesh.panels[p0 + j];
                    let pl = &mesh.panels[p0 + m + j];
                    pts_up.push(pu.centroid);
                    u_up.push(panel_flows[p0 + j].velocity.norm().max(0.05));

                    pts_lo.push(pl.centroid);
                    u_lo.push(panel_flows[p0 + m + j].velocity.norm().max(0.05));
                }

                // Leading-edge nose point from panel 0 front edge
                let le_pt = mesh.panels[p0]
                    .corners[0]
                    .add(mesh.panels[p0].corners[1])
                    .scale(0.5);

                // Locate stagnation point in the leading-edge region (first ~1/3 of chord)
                // on the wrap-around contour `upper_TE..upper_LE -> lower_LE..lower_TE`
                // (matches `0x410a39..0x41100e` stagnation splitting in `BLAYER`).
                let nose_lim = (m / 3).clamp(1, m);
                let mut best_up = (0usize, f64::INFINITY);
                let mut best_lo = (0usize, f64::INFINITY);
                for j in 0..nose_lim {
                    if u_up[j] < best_up.1 {
                        best_up = (j, u_up[j]);
                    }
                    if u_lo[j] < best_lo.1 {
                        best_lo = (j, u_lo[j]);
                    }
                }

                // Preserve exact symmetry when upper/lower nose speeds match (e.g. alpha=0 or FIN)
                let (nose_s_up, nose_s_lo) = if (best_up.1 - best_lo.1).abs() < 1.0e-4 {
                    (0.0, 0.0)
                } else if best_lo.1 < best_up.1 {
                    (pts_lo[best_lo.0].sub(le_pt).norm(), 0.0)
                } else {
                    (0.0, pts_up[best_up.0].sub(le_pt).norm())
                };

                let bl_up = march_surface_bl(
                    &pts_up, &u_up, le_pt, nose_s_up, chord, re_strip, mach,
                );
                let bl_lo = march_surface_bl(
                    &pts_lo, &u_lo, le_pt, nose_s_lo, chord, re_strip, mach,
                );

                total_cx_fric += area_weight * (bl_up.cd_friction + bl_lo.cd_friction);
                total_cx_sky += area_weight * (bl_up.cd_squire_young + bl_lo.cd_squire_young);

                // Compute Lighthill equivalent transpiration velocity v_n = d(U_e * delta*) / ds
                // along upper and lower surfaces (`0x411d35..0x41206d`).
                // Skip transpiration perturbation on symmetry-plane fins (`FIN >= 1` with `suM > 0`),
                // where the panel sits directly on top of its own Z=0 mirror image (`0x41171b`).
                if !(mesh.symmetry > 0 && strip.fin >= 1) {
                    compute_transpiration(
                        &pts_up,
                        &u_up,
                        &bl_up.delta_star,
                        &mut transpiration_vn[p0..p0 + m],
                    );
                    compute_transpiration(
                        &pts_lo,
                        &u_lo,
                        &bl_lo.delta_star,
                        &mut transpiration_vn[p0 + m..p0 + 2 * m],
                    );
                }
            }
            StripKind::LiftingThin => {
                // Thin surface: evaluate both sides using local speed magnitude
                let m = strip.panel_count;
                if m < 2 {
                    continue;
                }
                let p0 = strip.panel_start;
                let pts: Vec<Vec3> = (0..m).map(|j| mesh.panels[p0 + j].centroid).collect();
                let us: Vec<f64> = (0..m)
                    .map(|j| panel_flows[p0 + j].velocity.norm().max(0.05))
                    .collect();
                let le_pt = mesh.panels[p0]
                    .corners[0]
                    .add(mesh.panels[p0].corners[1])
                    .scale(0.5);
                let bl = march_surface_bl(&pts, &us, le_pt, 0.0, chord, re_strip, mach);
                total_cx_fric += 2.0 * area_weight * bl.cd_friction;
                total_cx_sky += 2.0 * area_weight * bl.cd_squire_young;
            }
            StripKind::NonLifting => {
                // Fuselage / body bay: compressible turbulent skin friction weighted by
                // wetted panel area using body-length Reynolds number (`0x411932..0x4120b6`).
                // Native `0x41206d` accumulates body friction into `CX_TREN` only (not `CX_SK-Y`).
                let body_len = body_x_bounds
                    .iter()
                    .find(|e| e.0 == strip.element_id)
                    .map(|e| (e.2 - e.1).max(b_ref))
                    .unwrap_or(b_ref);
                let re_body = (re_ref * (body_len / b_ref)).max(1.0e4);
                let p0 = strip.panel_start;
                let mut bay_area = 0.0;
                let mut avg_u2 = 0.0;
                for j in 0..strip.panel_count {
                    let p = &mesh.panels[p0 + j];
                    let u = panel_flows[p0 + j].velocity.norm();
                    bay_area += p.area;
                    avg_u2 += p.area * u * u;
                }
                if bay_area > 1.0e-12 {
                    avg_u2 /= bay_area;
                    let cf_turb = schlichting_cf(re_body, mach);
                    let df = cf_turb * avg_u2 * (bay_area / s_ref);
                    total_cx_fric += df;
                }
            }
        }
    }

    ViscousResult {
        cx_friction: total_cx_fric,
        cx_sky: total_cx_sky,
        transpiration_vn,
    }
}

/// March a 2D compressible integral boundary layer along one airfoil surface
/// (from leading edge to trailing edge) using Thwaites laminar integration,
/// Michel / laminar-separation transition, and Head turbulent entrainment with
/// Ludwieg-Tillmann skin friction and Squire-Young trailing-edge drag.
#[allow(clippy::too_many_arguments)]
fn march_surface_bl(
    pts: &[Vec3],
    us: &[f64],
    le_pt: Vec3,
    nose_s_offset: f64,
    chord: f64,
    re_chord: f64,
    mach: f64,
) -> SurfaceBlResult {
    let m = pts.len();
    let mut s = vec![0.0_f64; m];
    s[0] = (nose_s_offset + pts[0].sub(le_pt).norm()).max(1.0e-4 * chord);
    for j in 1..m {
        s[j] = s[j - 1] + pts[j].sub(pts[j - 1]).norm().max(1.0e-5 * chord);
    }

    // Compressibility factor (Eckert reference temperature ratio for adiabatic wall)
    let mach_sq = mach * mach;
    let comp_factor = (1.0 + 0.144 * mach_sq).powf(-0.65);

    // Kinematic viscosity in normalized units (U_inf = 1, L = chord -> nu = chord / Re_c)
    let nu = chord / re_chord;

    // Laminar stagnation initialization at station 0 (Thwaites / Hiemenz)
    let u_init = us[0].max(0.2);
    let mut theta = (0.45 * nu * s[0] / u_init).sqrt();
    let mut h_shape = 2.59_f64;
    let mut is_turbulent = false;

    let mut delta_star = vec![0.0_f64; m];
    let mut cf_arr = vec![0.0_f64; m];

    // Evaluate station 0 skin friction and displacement thickness
    {
        let re_th = (u_init * theta / nu).max(20.0);
        cf_arr[0] = (0.441 / re_th).min(0.05) * comp_factor;
        delta_star[0] = h_shape * theta;
    }

    // Track Head's entrainment shape parameter H1 = (delta - delta*) / theta
    let mut h1 = head_h1_from_h(1.4);

    for j in 1..m {
        let ds = (s[j] - s[j - 1]).max(1.0e-6 * chord);
        let u0 = us[j - 1].max(0.20);
        let u1 = us[j].max(0.20);
        let u_mid = 0.5 * (u0 + u1);

        // Sub-step each panel interval so laminar separation transition triggers
        // cleanly before any large (u0/u1)^6 overshoot can occur on cusped airfoils.
        let n_sub = 4usize;
        let h_sub = ds / (n_sub as f64);
        for sub in 0..n_sub {
            let frac0 = (sub as f64) / (n_sub as f64);
            let frac1 = ((sub + 1) as f64) / (n_sub as f64);
            let ua = u0 + frac0 * (u1 - u0);
            let ub = u0 + frac1 * (u1 - u0);
            let um = 0.5 * (ua + ub);
            let duds_sub = (ub - ua) / h_sub;
            let s_sub = s[j - 1] + frac1 * ds;

            if !is_turbulent {
                // 1. Thwaites laminar momentum integral sub-step:
                //    d(theta^2 * U^6) / ds = 0.45 * nu * U^5
                let ua_6 = ua.powi(6);
                let ub_6 = ub.powi(6);
                let int_u5 = 0.5 * (ua.powi(5) + ub.powi(5)) * h_sub;
                let th_sq = (theta * theta * ua_6 + 0.45 * nu * int_u5) / ub_6;
                theta = th_sq.max(1.0e-12 * chord * chord).sqrt();

                let lambda = ((theta * theta / nu) * duds_sub).clamp(-0.095, 0.25);
                let (l_func, h_lam) = thwaites_correlations(lambda);
                h_shape = h_lam;

                let re_th = (ub * theta / nu).max(15.0);
                let re_s = (ub * s_sub / nu).max(100.0);
                cf_arr[j] = (2.0 * l_func / re_th).clamp(0.0, 0.05) * comp_factor;

                // Transition checks:
                // (a) Michel / Granville criterion: Re_theta >= 1.174 * (1 + 22400 / Re_s) * Re_s^0.46
                let re_th_crit = 1.174 * (1.0 + 22_400.0 / re_s) * re_s.powf(0.46);
                // (b) Laminar separation bubble (lambda <= -0.088) -> immediate turbulent reattachment
                if re_th >= re_th_crit || lambda <= -0.088 {
                    is_turbulent = true;
                    h_shape = 1.40;
                    h1 = head_h1_from_h(h_shape);
                }
            } else {
                // 2. Turbulent boundary layer: Head entrainment + von Kármán momentum
                let re_th = (um * theta / nu).max(100.0);
                let cf = ludwieg_tillmann_cf(re_th, h_shape) * comp_factor;

                // Momentum equation: d(theta)/ds = cf/2 - (H + 2) * (theta / U) * dU/ds
                let dth_ds = 0.5 * cf - (h_shape + 2.0) * (theta / um) * duds_sub;
                // Head's entrainment equation: d(U * theta * H1)/ds = U * F(H1)
                let entrain_f = 0.0306 * (h1 - 3.0).max(0.3).powf(-0.6169);
                let d_uth1_ds = um * entrain_f;

                let uth1_old = ua * theta * h1;
                let theta_new = (theta + h_sub * dth_ds).max(1.0e-7 * chord);
                let uth1_new = (uth1_old + h_sub * d_uth1_ds).max(3.3 * ub * theta_new);

                theta = theta_new;
                h1 = (uth1_new / (ub * theta)).clamp(3.3, 12.0);
                h_shape = head_h_from_h1(h1).clamp(1.22, 2.80);
                cf_arr[j] = ludwieg_tillmann_cf((ub * theta / nu).max(100.0), h_shape) * comp_factor;
            }
        }

        // Compressible displacement-thickness growth factor (1 + 0.2 * M^2)
        let h_comp = h_shape * (1.0 + 0.2 * mach_sq * (u_mid * u_mid));
        delta_star[j] = h_comp * theta;
    }

    // Integrated skin-friction drag along surface (`friction_drag_integral`, 0x41bf7f):
    //   cd_fric = int cf * (U_e / U_inf)^2 * (rho_e / rho_inf) * (dx / c)
    let mut cd_friction = 0.0;
    // Leading-edge interval [le_pt.x .. pts[0].x]
    {
        let dx0 = (pts[0].x - le_pt.x).max(0.0);
        let rho_ratio = isentropic_rho_ratio(mach, us[0]);
        cd_friction += 0.5 * cf_arr[0] * us[0] * us[0] * rho_ratio * (dx0 / chord);
    }
    for j in 1..m {
        let dx = (pts[j].x - pts[j - 1].x).max(0.0);
        let r0 = isentropic_rho_ratio(mach, us[j - 1]);
        let r1 = isentropic_rho_ratio(mach, us[j]);
        let f0 = cf_arr[j - 1] * us[j - 1] * us[j - 1] * r0;
        let f1 = cf_arr[j] * us[j] * us[j] * r1;
        cd_friction += 0.5 * (f0 + f1) * (dx / chord);
    }
    // Trailing-edge closure interval [pts[m-1].x .. le_pt.x + chord]
    {
        let dx_te = (le_pt.x + chord - pts[m - 1].x).max(0.0);
        let rho_ratio = isentropic_rho_ratio(mach, us[m - 1]);
        cd_friction += cf_arr[m - 1] * us[m - 1] * us[m - 1] * rho_ratio * (dx_te / chord);
    }

    // Squire-Young trailing-edge profile drag (`CX_SK-Y`, 0x40be11):
    //   Cd_SY = 2 * (theta_TE / c) * (U_e,TE / U_inf)^((H_TE + 5) / 2)
    let u_te = us[m - 1].clamp(0.5, 1.3);
    let h_te = h_shape.clamp(1.25, 2.6);
    let cd_squire_young = 2.0 * (theta / chord) * u_te.powf(0.5 * (h_te + 5.0));

    SurfaceBlResult {
        delta_star,
        cd_friction,
        cd_squire_young,
    }
}

/// Thwaites laminar correlation functions `l(lambda)` and `H(lambda)`.
#[inline]
fn thwaites_correlations(lambda: f64) -> (f64, f64) {
    if lambda >= 0.0 {
        let l = 0.22 + 1.57 * lambda - 1.8 * lambda * lambda;
        let h = 2.61 - 3.75 * lambda + 5.24 * lambda * lambda;
        (l.max(0.0), h.clamp(2.0, 3.8))
    } else {
        let l = 0.22 + 1.402 * lambda + (0.018 * lambda) / (lambda + 0.107);
        let z = 0.25 - lambda;
        let h = 2.088 + 0.0731 / (lambda + 0.14).max(0.025);
        let _ = z;
        (l.max(0.0), h.clamp(2.2, 3.8))
    }
}

/// Ludwieg-Tillmann turbulent skin-friction law: `cf = 0.246 * 10^(-0.678 * H) * Re_theta^(-0.268)`.
#[inline]
fn ludwieg_tillmann_cf(re_theta: f64, h: f64) -> f64 {
    (0.246 * 10.0_f64.powf(-0.678 * h) * re_theta.powf(-0.268)).clamp(1.0e-5, 0.02)
}

/// Head's entrainment shape parameter `H1(H)` (`Cebeci & Bradshaw`).
#[inline]
fn head_h1_from_h(h: f64) -> f64 {
    if h <= 1.6 {
        3.3 + 0.8234 * (h - 1.1).max(0.05).powf(-1.287)
    } else {
        3.3 + 1.5501 * (h - 0.6778).max(0.1).powf(-3.064)
    }
}

/// Inverse of Head's relation `H(H1)`.
#[inline]
fn head_h_from_h1(h1: f64) -> f64 {
    if h1 >= 5.3 {
        1.1 + ((h1 - 3.3) / 0.8234).max(1.0e-4).powf(-1.0 / 1.287)
    } else {
        0.6778 + ((h1 - 3.3) / 1.5501).max(1.0e-4).powf(-1.0 / 3.064)
    }
}

/// Prandtl-Schlichting compressible turbulent flat-plate skin friction coefficient
/// used for non-lifting body bays.
#[inline]
fn schlichting_cf(re: f64, mach: f64) -> f64 {
    let cf_inc = 0.455 / re.max(1.0e4).log10().powf(2.58);
    cf_inc * (1.0 + 0.144 * mach * mach).powf(-0.65)
}

/// Isentropic edge-to-freestream density ratio `rho_e / rho_inf`.
#[inline]
fn isentropic_rho_ratio(mach: f64, u_over_uinf: f64) -> f64 {
    let m2 = mach * mach;
    if m2 < 1.0e-4 {
        1.0
    } else {
        let t_ratio = (1.0 + 0.2 * m2 * (1.0 - u_over_uinf * u_over_uinf)).max(0.2);
        t_ratio.powf(2.5)
    }
}

/// Compute Lighthill transpiration velocity `v_n = d(U_e * delta*) / ds` along a
/// surface using centered differences (one-sided at endpoints), matching the
/// second-difference / derivative stencil in `0x411e8e..0x41206d`.
fn compute_transpiration(
    pts: &[Vec3],
    us: &[f64],
    delta_star: &[f64],
    out_vn: &mut [f64],
) {
    let m = pts.len();
    if m < 2 {
        return;
    }
    let mut s = vec![0.0_f64; m];
    let mut flux = vec![0.0_f64; m];
    flux[0] = us[0] * delta_star[0];
    for j in 1..m {
        s[j] = s[j - 1] + pts[j].sub(pts[j - 1]).norm().max(1.0e-6);
        flux[j] = us[j] * delta_star[j];
    }

    for j in 0..m {
        let vn = if j == 0 {
            (flux[1] - flux[0]) / (s[1] - s[0]).max(1.0e-6)
        } else if j + 1 == m {
            (flux[m - 1] - flux[m - 2]) / (s[m - 1] - s[m - 2]).max(1.0e-6)
        } else {
            (flux[j + 1] - flux[j - 1]) / (s[j + 1] - s[j - 1]).max(1.0e-6)
        };
        // Clamp transpiration to physical range to maintain panel-solver stability
        out_vn[j] = vn.clamp(-0.08, 0.08);
    }
}
