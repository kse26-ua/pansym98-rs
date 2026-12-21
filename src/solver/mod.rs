//! Potential-flow linear solver, unit-flow superposition, and flight-regime driver.
//!
//! Reconstructs:
//! - `freestream_flow_setup` (native `FUN_004127d8`, `0x4127d8..0x412b5e`) —
//!   freestream velocity vector `(Vx, Vy, Vz)` from `(Alpha, Beta, V8)` using the
//!   native angle factor `57.3f`;
//! - `combine_unit_flow_solutions` (native `FUN_0040f664`, `0x40f664..0x41062a`) —
//!   block-Jacobi preconditioned iteration with bordered Gram minimal-residual
//!   acceleration (up to 33 iterations, tolerance `1e-4`), solving the 3 unit
//!   freestream basis RHS vectors `b^(1) = -nx`, `b^(2) = -ny`, `b^(3) = -nz`
//!   and superposing them for any `(Alpha, Beta)` at fixed `(Mach, Hekr)`.

pub mod jet_coupling;
pub mod wake_rollup;

use crate::constants::DEG_PER_RAD_NATIVE;
use crate::influence::jet::evaluate_jet_velocity_at_point;
use crate::influence::kernels::MirrorConfig;
use crate::influence::offbody::OffBodyEvaluator;
use crate::influence::{assemble_aic, AicSystem};
use crate::linalg::{invert_full_pivot, solve_linear_system, Matrix, SingularMatrixError};
use crate::model::{
    AircraftMesh, FlightRegime, InviscidPassSnapshot, JetStreamtubeMesh, PansymInput,
    RegimeSolution, Vec3, ViscousIterRecord, ViscousMode,
};
use crate::output::evaluate_regime_aerodynamics;
use crate::output::probes::evaluate_probe_points;
use crate::output::streamlines::trace_streamline_band;
use crate::solver::jet_coupling::run_outer_jet_coupling;
use crate::solver::wake_rollup::{format_pel_wake_report, relax_wake_filaments};
use crate::viscous::{evaluate_native_blayer_pass, evaluate_viscous_strip_bl, BlayerHistory};

/// Solver execution options controlling optional viscous coupling.
#[derive(Debug, Clone, Copy)]
pub struct SolveOptions {
    /// When `true` and the `.in` card sets `viS != 0` with `Re > 0`, compute
    /// boundary-layer friction drag (`CX_TREN`), Squire-Young profile drag
    /// (`CX_SK-Y`), and run viscous-inviscid transpiration iterations.
    pub enable_viscous: bool,
    /// Boundary-layer closure engine (`NativeBlayer` default or `SmoothIntegral`).
    pub viscous_mode: ViscousMode,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            enable_viscous: true,
            viscous_mode: ViscousMode::NativeBlayer,
        }
    }
}

/// Maximum block-Jacobi / minimal-residual iterations in `FUN_0040f664` (`0xd7f530`).
const MAX_ITERATIONS: usize = 33;

/// Convergence tolerance on the `L_inf` normal-velocity residual (`0xd7f528`).
const SOLVER_TOL: f64 = 1.0e-4;

/// Freestream kinematics computed by `freestream_flow_setup` (`0x4127d8`).
#[derive(Debug, Clone, Copy)]
pub struct Freestream {
    /// Angle of attack `alpha` in radians (`Alf / 57.3f`).
    pub alpha_rad: f64,
    /// Native sideslip angle `beta_neg = -Beta / 57.3f` in radians.
    pub beta_neg_rad: f64,
    /// Freestream speed magnitude `V8` (default `1.0`).
    pub speed: f64,
    /// Freestream velocity vector `V_inf = (Vx, Vy, Vz)`.
    pub velocity: Vec3,
    /// Compressibility factor `beta = sqrt(1 - M^2)`.
    pub beta_mach: f64,
    /// Stretch factor `1 / beta`.
    pub inv_beta: f64,
}

impl Freestream {
    /// Construct freestream kinematics matching `freestream_flow_setup` (`0x4127d8`)
    /// and `panel_aero_calc_main` (`0x403426`: when jet/wake coupling `itR == 0`,
    /// dimensionless freestream speed `V8` is forced to `1.0`).
    pub fn from_regime(regime: &FlightRegime, jet_coupling_active: bool) -> Self {
        let alpha_rad = regime.alpha_deg / DEG_PER_RAD_NATIVE;
        let beta_neg_rad = -regime.beta_deg / DEG_PER_RAD_NATIVE;
        let speed = if jet_coupling_active && regime.v8.abs() >= 1.0e-4 {
            regime.v8
        } else {
            1.0
        };
        let ca = alpha_rad.cos();
        let sa = alpha_rad.sin();
        let cb = beta_neg_rad.cos();
        let sb = beta_neg_rad.sin();

        let velocity = Vec3::new(speed * ca * cb, speed * sa * cb, speed * sb);
        let beta_mach = (1.0 - regime.mach * regime.mach).max(1.0e-6).sqrt();
        Self {
            alpha_rad,
            beta_neg_rad,
            speed,
            velocity,
            beta_mach,
            inv_beta: 1.0 / beta_mach,
        }
    }
}

/// Cached unit-flow solutions for a single `(Mach, Hekr)` AIC matrix.
///
/// Solving the 3 unit freestream right-hand sides `b^(1) = -nx`, `b^(2) = -ny`,
/// `b^(3) = -nz` once per `(Mach, Hekr)` lets Pansym98 evaluate an entire
/// `(Alpha, Beta)` polar instantaneously by linear superposition.
#[derive(Debug, Clone)]
pub struct UnitFlowCache {
    pub mach: f64,
    pub ground_y: f64,
    pub aic: AicSystem,
    /// Unit solutions `[x^(1), x^(2), x^(3)]` corresponding to unit `Vx`, `Vy`, `Vz`.
    pub unit_solutions: [Vec<f64>; 3],
    pub last_iters: usize,
    pub last_residual: f64,
}

/// Solve `A x = b` using Pansym98's block-Jacobi iteration accelerated by
/// bordered-Gram minimal-residual extrapolation (`combine_unit_flow_solutions`,
/// native `FUN_0040f664`, `0x40f664..0x410325`).
///
/// Falls back cleanly to direct LU (`solve_linear_system`) if the iterative
/// residual does not converge below `SOLVER_TOL` within `MAX_ITERATIONS`
/// (e.g. for strongly coupled multi-body / ground-effect configurations).
pub fn solve_block_jacobi_minres(
    aic: &AicSystem,
    mesh: &AircraftMesh,
    rhs: &[f64],
) -> Result<(Vec<f64>, usize, f64), SingularMatrixError> {
    let n = aic.n_panels;
    if n == 0 {
        return Ok((Vec::new(), 0, 0.0));
    }

    // Apply block-diagonal preconditioner: x_0 = D^{-1} b
    let apply_diag_inv = |v: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (s_idx, strip) in mesh.strips.iter().enumerate() {
            let p0 = strip.panel_start;
            let cnt = strip.panel_count;
            let inv = &aic.diag_block_inverses[s_idx];
            for r in 0..cnt {
                let mut acc = 0.0;
                for c in 0..cnt {
                    acc += inv.get(r, c) * v[p0 + c];
                }
                out[p0 + r] = acc;
            }
        }
        out
    };

    let mut x_hist: Vec<Vec<f64>> = Vec::with_capacity(MAX_ITERATIONS + 1);
    let mut r_hist: Vec<Vec<f64>> = Vec::with_capacity(MAX_ITERATIONS + 1);

    let mut x = apply_diag_inv(rhs);
    let mut iters = 0usize;

    for iter in 0..MAX_ITERATIONS {
        iters = iter + 1;

        // Compute residual r = b - A x
        let ax = aic.normal_aic.matvec(&x);
        let mut r = vec![0.0; n];
        let mut max_r = 0.0_f64;
        for i in 0..n {
            r[i] = rhs[i] - ax[i];
            max_r = max_r.max(r[i].abs());
        }
        if max_r <= SOLVER_TOL {
            return Ok((x, iters, max_r));
        }

        // Next block-Jacobi iterate: x_next = x + D^{-1} r
        let dx = apply_diag_inv(&r);
        let mut x_next = vec![0.0; n];
        for i in 0..n {
            x_next[i] = x[i] + dx[i];
        }

        x_hist.push(x);
        r_hist.push(r);

        // Anderson / bordered-Gram minimal-residual extrapolation over history (native 0x410160..0x410320):
        // minimize || sum_k w_k r_k ||_2^2 subject to sum_k w_k = 1
        let m = r_hist.len();
        if m >= 2 {
            let dim = m + 1;
            let mut gram = Matrix::zeros(dim, dim);
            for a in 0..m {
                for b in a..m {
                    let dot: f64 = r_hist[a]
                        .iter()
                        .zip(&r_hist[b])
                        .map(|(&ra, &rb)| ra * rb)
                        .sum();
                    gram.set(a, b, dot);
                    gram.set(b, a, dot);
                }
                gram.set(a, m, 1.0);
                gram.set(m, a, 1.0);
            }
            gram.set(m, m, 0.0);

            if invert_full_pivot(&mut gram).is_ok() {
                // Weights are the last column of gram^{-1} (solution to Gram * [w; lambda] = [0..0, 1])
                let mut x_acc = vec![0.0; n];
                let mut r_acc = vec![0.0; n];
                for k in 0..m {
                    let wk = gram.get(k, m);
                    for i in 0..n {
                        x_acc[i] += wk * x_hist[k][i];
                        r_acc[i] += wk * r_hist[k][i];
                    }
                }
                let mut acc_res = 0.0_f64;
                for &v in &r_acc {
                    acc_res = acc_res.max(v.abs());
                }
                if acc_res.is_finite() && acc_res < max_r {
                    if acc_res <= SOLVER_TOL {
                        return Ok((x_acc, iters, acc_res));
                    }
                    // Preconditioned update from extrapolated point
                    let dx_acc = apply_diag_inv(&r_acc);
                    for i in 0..n {
                        x_next[i] = x_acc[i] + dx_acc[i];
                    }
                }
            }
        }

        x = x_next;
    }

    // Fallback to exact direct LU solve if iterative convergence wasn't achieved
    let x_exact = solve_linear_system(&aic.normal_aic, rhs)?;
    let ax = aic.normal_aic.matvec(&x_exact);
    let mut exact_res = 0.0_f64;
    for i in 0..n {
        exact_res = exact_res.max((rhs[i] - ax[i]).abs());
    }
    Ok((x_exact, iters, exact_res))
}

/// Build the AIC system and solve the 3 unit-freestream basis flows for a given
/// `(Mach, Hekr)` pair (`KRIGHTS[0..3]`).
pub fn build_unit_flow_cache(
    mesh: &AircraftMesh,
    krights: [i32; 5],
    mach: f64,
    ground_effect: i32,
    ground_y: f64,
) -> Result<UnitFlowCache, SingularMatrixError> {
    let aic = assemble_aic(mesh, mach, ground_effect, ground_y)?;
    let n = mesh.panels.len();

    let mut unit_solutions = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut last_iters = 0usize;
    let mut last_residual = 0.0_f64;

    // Basis 0: Vx = 1 -> rhs = -nx
    // Basis 1: Vy = 1 -> rhs = -ny
    // Basis 2: Vz = 1 -> rhs = -nz (skipped if suM > 0 and KRIGHTS[2] == 0)
    for axis in 0..3 {
        let active = krights[axis] != 0 || (axis < 2) || (mesh.symmetry == 0);
        if !active {
            continue;
        }
        let rhs: Vec<f64> = mesh
            .panels
            .iter()
            .map(|p| match axis {
                0 => -p.normal.x,
                1 => -p.normal.y,
                _ => -p.normal.z,
            })
            .collect();
        let (sol, iters, res) = solve_block_jacobi_minres(&aic, mesh, &rhs)?;
        unit_solutions[axis] = sol;
        last_iters = last_iters.max(iters);
        last_residual = last_residual.max(res);
    }

    Ok(UnitFlowCache {
        mach,
        ground_y,
        aic,
        unit_solutions,
        last_iters,
        last_residual,
    })
}

/// Superpose cached unit-flow solutions for a specific `(Alpha, Beta, V8)` regime
/// (native `0x410510..0x410597`).
pub fn superpose_strengths(cache: &UnitFlowCache, fs: &Freestream) -> Vec<f64> {
    let n = cache.aic.n_panels;
    let ca = fs.alpha_rad.cos();
    let sa = fs.alpha_rad.sin();
    let cb = fs.beta_neg_rad.cos();
    let sb = fs.beta_neg_rad.sin();

    let wx = fs.speed * ca * cb;
    let wy = fs.speed * sa * cb;
    let wz = fs.speed * sb;

    let mut gamma = vec![0.0; n];
    for (i, g) in gamma.iter_mut().enumerate() {
        *g = wx * cache.unit_solutions[0][i]
            + wy * cache.unit_solutions[1][i]
            + wz * cache.unit_solutions[2][i];
    }
    gamma
}

/// Execute all flight regimes defined in `input` with default options (viscous
/// closure enabled whenever `viS != 0` and `Re > 0`).
pub fn solve_all_regimes(
    input: &PansymInput,
    mesh: &AircraftMesh,
) -> Result<Vec<RegimeSolution>, SingularMatrixError> {
    solve_all_regimes_with_options(input, mesh, SolveOptions::default())
}

/// Execute all flight regimes defined in `input`, reusing the assembled AIC and
/// unit-flow basis whenever `(Mach, Hekr)` is unchanged between consecutive regimes
/// (matching the regime loop in `panel_aero_calc_main`, native `0x402c50..0x406050`).
pub fn solve_all_regimes_with_options(
    input: &PansymInput,
    mesh: &AircraftMesh,
    options: SolveOptions,
) -> Result<Vec<RegimeSolution>, SingularMatrixError> {
    let mut results = Vec::with_capacity(input.regimes.len());
    let mut cache: Option<UnitFlowCache> = None;
    let nonlinear_active = input.config.nonlinear_wake != 0 && !mesh.wake_filaments.is_empty();
    let mut working_mesh = if nonlinear_active {
        Some(mesh.clone())
    } else {
        None
    };

    for regime in &input.regimes {
        let active_mesh_ref: &AircraftMesh = working_mesh.as_ref().unwrap_or(mesh);
        let need_rebuild = nonlinear_active
            || match &cache {
                None => true,
                Some(c) => {
                    (c.mach - regime.mach).abs() > 1.0e-7
                        || (input.config.ground_effect != 0
                            && (c.ground_y - regime.ground_height).abs() > 1.0e-7)
                }
            };

        if need_rebuild {
            let new_cache = build_unit_flow_cache(
                active_mesh_ref,
                input.krights,
                regime.mach,
                input.config.ground_effect,
                regime.ground_height,
            )?;
            cache = Some(new_cache);
        }

        let fs = Freestream::from_regime(regime, input.config.outer_iters != 0);
        let mut base_strengths = superpose_strengths(cache.as_ref().expect("cache populated"), &fs);

        // Optional outer jet / propeller slipstream coupling (`itR != 0` & `IT = 4` jets,
        // native `0x406104`). Updates relaxed jet geometry + 5th jet RHS strengths without
        // rebuilding the aircraft AIC matrix.
        let mut active_jets: Vec<JetStreamtubeMesh> = Vec::new();
        let mut v_jet_panels: Option<Vec<Vec3>> = None;
        let mut slipstream_q_head: Option<Vec<f64>> = None;
        if input.config.outer_iters > 0 && !active_mesh_ref.jets.is_empty() {
            let jet_res = run_outer_jet_coupling(
                active_mesh_ref,
                &cache.as_ref().expect("cache populated").aic,
                regime,
                &fs,
                &base_strengths,
                input.config.outer_iters as usize,
                input.config.ground_effect,
            )?;
            for (g, &gj) in base_strengths.iter_mut().zip(&jet_res.gamma_jet) {
                *g += gj;
            }
            active_jets = jet_res.jets;
            v_jet_panels = Some(jet_res.v_jet_panels);
            slipstream_q_head = Some(jet_res.slipstream_q_head);
        }

        let jet_mirror = MirrorConfig::new(
            active_mesh_ref.symmetry,
            input.config.ground_effect,
            regime.ground_height,
        );
        let jet_rvr = active_mesh_ref.ref_dims.rvr;
        let eval_jet_vel = |pt: Vec3| -> Vec3 {
            if active_jets.is_empty() {
                Vec3::default()
            } else {
                evaluate_jet_velocity_at_point(&active_jets, pt, fs.inv_beta, jet_rvr, &jet_mirror)
            }
        };

        // Nonlinear free-wake rollup (`neL != 0`, native `0x403b1e..0x403d17`):
        // 20-sweep Simpson relaxation at fixed gamma -> full AIC rebuild -> re-solve -> `.pel`
        let mut pel_wake_text = None;
        if nonlinear_active {
            if let Some(ref mut wmesh) = working_mesh {
                let _stats = relax_wake_filaments(
                    wmesh,
                    &fs,
                    &base_strengths,
                    regime.mach,
                    input.config.ground_effect,
                    regime.ground_height,
                    input.wake_angle_deg,
                    &eval_jet_vel,
                );
                let rebuilt = build_unit_flow_cache(
                    wmesh,
                    input.krights,
                    regime.mach,
                    input.config.ground_effect,
                    regime.ground_height,
                )?;
                base_strengths = superpose_strengths(&rebuilt, &fs);
                if input.config.outer_iters > 0 && !wmesh.jets.is_empty() {
                    let jet_res = run_outer_jet_coupling(
                        wmesh,
                        &rebuilt.aic,
                        regime,
                        &fs,
                        &base_strengths,
                        input.config.outer_iters as usize,
                        input.config.ground_effect,
                    )?;
                    for (g, &gj) in base_strengths.iter_mut().zip(&jet_res.gamma_jet) {
                        *g += gj;
                    }
                    active_jets = jet_res.jets;
                    v_jet_panels = Some(jet_res.v_jet_panels);
                    slipstream_q_head = Some(jet_res.slipstream_q_head);
                }
                pel_wake_text = Some(format_pel_wake_report(wmesh, fs.alpha_rad));
                cache = Some(rebuilt);
            }
        }

        let active_mesh: &AircraftMesh = working_mesh.as_ref().unwrap_or(mesh);
        let active_cache = cache.as_ref().expect("cache populated");

        let mut sol = evaluate_regime_aerodynamics(
            input,
            active_mesh,
            &active_cache.aic,
            regime,
            &fs,
            &base_strengths,
            v_jet_panels.as_deref(),
            slipstream_q_head.as_deref(),
            active_cache.last_iters,
            active_cache.last_residual,
        );
        sol.pel_wake_text = pel_wake_text;

        // Optional viscous boundary-layer closure and Lighthill transpiration loop
        // (`WQZKIJ ZAHOD`, native `0x402713..0x402734`, `0x403f47..0x4042e6`, `FUN_0041062a`)
        if options.enable_viscous
            && input.config.viscous_iters != 0
            && regime.reynolds_millions.abs() > 1.0e-4
        {
            // Snapshot initial inviscid pass so full `.ou` export reproduces both the initial
            // inviscid pass and the subsequent `WQZKIJ ZAHOD NOMER 1..viS` viscous sequence.
            let inviscid_snap = Box::new(InviscidPassSnapshot {
                solver_iters: sol.solver_iters,
                solver_residual: sol.solver_residual,
                body_coeffs: sol.body_coeffs,
                wind_coeffs: sol.wind_coeffs,
                cx_ind: sol.cx_ind,
                cy_ind: sol.cy_ind,
                lambda_eff: sol.lambda_eff,
                cx_total_prof: sol.cx_total_prof,
                panel_flows: sol.panel_flows.clone(),
                strip_aero: sol.strip_aero.clone(),
            });
            let mut viscous_history = Vec::new();

            // Native `0x402713..0x402734`: `abs(viS) == 1` defaults to 6 viscous passes.
            let abs_vis = input.config.viscous_iters.unsigned_abs() as usize;
            let max_visc_iters = if abs_vis == 1 { 6 } else { abs_vis.min(12) };

            let n = active_mesh.panels.len();
            let mut vn_cur = vec![0.0_f64; n];
            let mut blayer_hist = BlayerHistory::default();

            for v_iter in 0..max_visc_iters {
                let visc = match options.viscous_mode {
                    ViscousMode::NativeBlayer => {
                        let strip_cn: Vec<f64> = sol.strip_aero.iter().map(|s| s.cn).collect();
                        evaluate_native_blayer_pass(
                            active_mesh,
                            &sol.panel_flows,
                            &strip_cn,
                            regime.mach,
                            regime.reynolds_millions,
                            v_iter,
                            &mut blayer_hist,
                        )
                    }
                    ViscousMode::SmoothIntegral => evaluate_viscous_strip_bl(
                        active_mesh,
                        &sol.panel_flows,
                        regime.mach,
                        regime.reynolds_millions,
                    ),
                };
                sol.cx_friction = visc.cx_friction;
                sol.cx_sky = visc.cx_sky;

                // Native BLAYER already under-relaxes delta* and Cp inside `smooth_viscous_history`
                // (`0x419d24`) and applies full weight `1.0` (`0x4120b6`); smooth mode blends at 0.5.
                let relax = match options.viscous_mode {
                    ViscousMode::NativeBlayer => 1.0,
                    ViscousMode::SmoothIntegral => 0.5,
                };
                let mut max_delta = 0.0_f64;
                for (cur, &target) in vn_cur.iter_mut().zip(&visc.transpiration_vn) {
                    let vn_new = (1.0 - relax) * *cur + relax * target;
                    max_delta = max_delta.max((vn_new - *cur).abs());
                    *cur = vn_new;
                }

                // Solve perturbation A * d_gamma = vn_cur and superpose with inviscid base
                let (d_gamma, iters, res) =
                    solve_block_jacobi_minres(&active_cache.aic, active_mesh, &vn_cur)?;
                let mut coupled_strengths = vec![0.0; n];
                for i in 0..n {
                    coupled_strengths[i] = base_strengths[i] + fs.speed * d_gamma[i];
                }

                // Native `0x4223f8:1372`: add `v_tr = -vn_cur * n` (plus any jet slipstream velocity)
                // onto `V_total` so `V_total . n = 0` on the displaced surface.
                let extra_v: Vec<Vec3> = active_mesh
                    .panels
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let base = v_jet_panels
                            .as_ref()
                            .and_then(|vj| vj.get(i).copied())
                            .unwrap_or_default();
                        base.add(p.normal.scale(-vn_cur[i]))
                    })
                    .collect();

                let saved_pel = sol.pel_wake_text.take();
                sol = evaluate_regime_aerodynamics(
                    input,
                    active_mesh,
                    &active_cache.aic,
                    regime,
                    &fs,
                    &coupled_strengths,
                    Some(&extra_v),
                    slipstream_q_head.as_deref(),
                    iters,
                    res,
                );
                sol.cx_friction = visc.cx_friction;
                sol.cx_sky = visc.cx_sky;
                sol.pel_wake_text = saved_pel;

                viscous_history.push(ViscousIterRecord {
                    iter: v_iter + 1,
                    solver_iters: iters,
                    solver_residual: res,
                    body_coeffs: sol.body_coeffs,
                    wind_coeffs: sol.wind_coeffs,
                    cx_friction: sol.cx_friction,
                    cx_sky: sol.cx_sky,
                });

                if options.viscous_mode == ViscousMode::SmoothIntegral && max_delta < 1.0e-4 {
                    break;
                }
            }
            sol.inviscid_pass = Some(inviscid_snap);
            sol.viscous_history = viscous_history;
        }

        // Optional off-body velocity probes (`plV > 0`, 0x4267a4) and
        // streamline / contour band tracing (`lnT > 0`, 0x42558c)
        if !regime.probes.is_empty() || !regime.streamline_bands.is_empty() {
            let final_strengths: Vec<f64> = sol.panel_flows.iter().map(|pf| pf.strength).collect();
            let evaluator = OffBodyEvaluator::new(
                active_mesh,
                regime.mach,
                input.config.ground_effect,
                regime.ground_height,
            );
            let eval_jet_post = |pt: Vec3| -> Vec3 {
                if active_jets.is_empty() {
                    Vec3::default()
                } else {
                    evaluate_jet_velocity_at_point(
                        &active_jets,
                        pt,
                        fs.inv_beta,
                        active_mesh.ref_dims.rvr,
                        &jet_mirror,
                    )
                }
            };

            if !regime.probes.is_empty() {
                sol.probe_results = evaluate_probe_points(
                    &evaluator,
                    &regime.probes,
                    fs.velocity,
                    fs.alpha_rad,
                    regime.mach,
                    &final_strengths,
                    &sol.panel_flows,
                    eval_jet_post,
                );
            }
            if !regime.streamline_bands.is_empty() {
                sol.streamline_results = regime
                    .streamline_bands
                    .iter()
                    .map(|band| {
                        trace_streamline_band(
                            &evaluator,
                            band,
                            fs.velocity,
                            &final_strengths,
                            &sol.panel_flows,
                            &eval_jet_post,
                        )
                    })
                    .collect();
            }
        }

        results.push(sol);
    }

    Ok(results)
}
