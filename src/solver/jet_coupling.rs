//! Outer nonlinear jet / propeller slipstream coupling driver (`itR != 0`).
//!
//! Reconstructs:
//! - `freestream_flow_setup` (native `0x4127d8`) — initializes density-ratio jump
//!   `s = sqrt(rho_j/rho_inf)`, total-pressure jump `Delta_q`, and initial jet
//!   vortex/source sheet densities `lambda` and `mu`;
//! - `panel_row_carry_build` (`0x4165c0`) — streamwise integration of jet vortex carry;
//! - `zero_mach_correction_pass` (`0x4152ea`) — incompressible (`Mach == 0`) actuator-disk
//!   doublet update with `W1`;
//! - `panel_surface_update_pass` (`0x4157a7`) — streamline marching of jet streamtube
//!   boundary + `W2` geometry blending + `W1` Bernoulli `lambda` update + axis alignment;
//! - `outer_iteration_driver` (`0x406104`) — `1..=itR` outer coupling loop with
//!   `(0, 0.5*W, W)` relaxation ramp and 5th jet RHS aircraft re-solve (no AIC rebuild).

use crate::geometry::jet_mesh::recompute_jet_panels;
use crate::influence::jet::{
    block_influence_accumulate, evaluate_jet_velocity_at_point, probe_slipstream_containment,
};
use crate::influence::kernels::MirrorConfig;
use crate::influence::offbody::OffBodyEvaluator;
use crate::influence::AicSystem;
use crate::linalg::SingularMatrixError;
use crate::model::{AircraftMesh, FlightRegime, JetStreamtubeMesh, Vec3};
use crate::solver::{solve_block_jacobi_minres, Freestream};

/// Outputs of the `itR != 0` jet/propeller slipstream outer coupling loop (`0x406104`).
#[derive(Debug, Clone)]
pub struct JetCouplingResult {
    /// Updated relaxed jet streamtube meshes.
    pub jets: Vec<JetStreamtubeMesh>,
    /// Jet-induced aircraft singularity perturbation `gamma_jet` (5th RHS column, unscaled by `V8`).
    pub gamma_jet: Vec<f64>,
    /// Jet-induced velocity `V_jet` at every aircraft panel centroid.
    pub v_jet_panels: Vec<Vec3>,
    /// Per-panel total-head ratio `q_head` from slipstream containment probe (`0x405c30`).
    pub slipstream_q_head: Vec<f64>,
    /// Final jet geometry residual.
    pub geom_residual: f64,
    /// Final jet Bernoulli `lambda` residual.
    pub lambda_residual: f64,
}

/// Initialize jet streamtube vortex-sheet (`lambda`), compressibility source (`mu`),
/// and actuator-disk strengths prior to outer iterations (`freestream_flow_setup`, `0x4127d8`).
pub fn init_jet_freestream(jets: &mut [JetStreamtubeMesh], fs: &Freestream, mach: f64) {
    let v_ext = if fs.speed.abs() > 1.0e-4 {
        fs.speed
    } else {
        0.0
    };
    let beta = fs.beta_mach;

    for jet in jets.iter_mut() {
        jet.axis = Vec3::new(1.0, 0.0, 0.0);
        let s = jet.rho_ratio.max(0.01).sqrt();
        let v_j = jet.jet_velocity;
        // Native `0x4127d8`: initial sheet density lambda_0 = (V_ext - s * V_j) * beta
        let lambda_0 = (v_ext - s * v_j) * beta;
        let mu_0 = if mach.abs() > 1.0e-4 {
            0.05 * mach * mach * (v_j - v_ext)
        } else {
            0.0
        };
        for jp in &mut jet.panels {
            jp.lambda = lambda_0;
            jp.mu = mu_0;
        }
        for d in &mut jet.disk_strengths {
            *d = 0.5 * (v_j - v_ext);
        }
        panel_row_carry_build(jet);
    }
}

/// Integrate streamwise vortex carry along each jet generator (`panel_row_carry_build`, `0x4165c0`).
pub fn panel_row_carry_build(jet: &mut JetStreamtubeMesh) {
    let n_ax = jet.n_axial;
    let n_circ = jet.n_circ;
    if n_ax == 0 || n_circ == 0 {
        return;
    }
    for j in 0..n_circ {
        let mut accum = 0.0_f64;
        for i in 0..n_ax {
            let idx = i * n_circ + j;
            if let Some(jp) = jet.panels.get_mut(idx) {
                let ds = 0.5
                    * (jp.corners[2].sub(jp.corners[0]).norm()
                        + jp.corners[3].sub(jp.corners[1]).norm());
                accum += jp.lambda * ds;
                jp.carry = accum;
            }
        }
    }
}

/// Incompressible (`Mach == 0.0`) actuator-disk doublet update (`zero_mach_correction_pass`, `0x4152ea`).
fn zero_mach_correction_pass(
    jets: &mut [JetStreamtubeMesh],
    evaluator: &OffBodyEvaluator<'_>,
    fs: &Freestream,
    strengths: &[f64],
    mirror: &MirrorConfig,
    w1_eff: f64,
) {
    let rvr = evaluator.mesh.ref_dims.rvr;
    let jets_snap = jets.to_vec();
    let v_ext = if fs.speed.abs() > 1.0e-4 {
        fs.speed
    } else {
        0.0
    };
    for jet in jets.iter_mut() {
        if jet.nodes.is_empty() {
            continue;
        }
        let dq_head = jet.rho_ratio * jet.jet_velocity * jet.jet_velocity - v_ext * v_ext;
        let ring0 = &jet.nodes[0];
        let n_circ = ring0.len().saturating_sub(1);
        for j in 0..n_circ {
            let mid = ring0[j].add(ring0[j + 1]).scale(0.5);
            let vj = evaluate_jet_velocity_at_point(&jets_snap, mid, fs.inv_beta, rvr, mirror);
            let vtot = evaluator.total_velocity(mid, fs.velocity, strengths, None, vj);
            let v_ax = vtot.dot(jet.axis).abs().max(0.25);
            // Actuator-disk strength driven by total-head jump: vanishes identically when
            // rho_j * V_j^2 == V_ext^2, and reduces to 0.5 * (V_j - V_ext) when v_ax == V_ext.
            let denom = v_ax + jet.jet_velocity.abs().max(0.25);
            let target = 0.5 * dq_head / denom;
            if let Some(slot) = jet.disk_strengths.get_mut(j) {
                *slot = w1_eff * *slot + (1.0 - w1_eff) * target;
            }
        }
    }
}

/// Update jet streamtube geometry (streamline march + `W2` blend) and vortex-sheet
/// density `lambda` (Bernoulli total-pressure-jump BC + `W1` blend)
/// (`panel_surface_update_pass`, native `0x4157a7`).
#[allow(clippy::too_many_arguments)]
fn panel_surface_update_pass(
    jets: &mut [JetStreamtubeMesh],
    evaluator: &OffBodyEvaluator<'_>,
    fs: &Freestream,
    strengths: &[f64],
    mirror: &MirrorConfig,
    w1_eff: f64,
    w2_eff: f64,
) -> (f64, f64) {
    let rvr = evaluator.mesh.ref_dims.rvr;
    let jets_snap = jets.to_vec();
    let v_ext = if fs.speed.abs() > 1.0e-4 {
        fs.speed
    } else {
        0.0
    };

    let mut max_geom_res = 0.0_f64;
    let mut max_lam_res = 0.0_f64;

    for jet in jets.iter_mut() {
        let n_ax = jet.n_axial;
        let n_circ = jet.n_circ;
        if n_ax == 0 || n_circ == 0 || jet.nodes.len() <= n_ax {
            continue;
        }

        // 1. Evaluate total velocity at every jet panel centroid (`0x415800`)
        let mut panel_vels = Vec::with_capacity(n_ax * n_circ);
        for jp in &jet.panels {
            let vj =
                evaluate_jet_velocity_at_point(&jets_snap, jp.centroid, fs.inv_beta, rvr, mirror);
            let vtot = evaluator.total_velocity(jp.centroid, fs.velocity, strengths, None, vj);
            panel_vels.push(vtot);
        }

        // 2. March streamtube surface nodes downstream along local streamlines + W2 blend
        let mut new_nodes = jet.nodes.clone();
        for i in 0..n_ax {
            for j in 0..=n_circ {
                let p_prev = new_nodes[i][j];
                let p_old = jet.nodes[i + 1][j];
                let ds = p_old.sub(jet.nodes[i][j]).norm().max(1.0e-4);

                // Average adjacent panel velocities around generator j
                let v_dir = if j == 0 {
                    panel_vels[i * n_circ]
                } else if j >= n_circ {
                    panel_vels[i * n_circ + n_circ - 1]
                } else {
                    panel_vels[i * n_circ + j - 1]
                        .add(panel_vels[i * n_circ + j])
                        .scale(0.5)
                };
                let vmag = v_dir.norm();
                let marched = if vmag > 1.0e-6 {
                    p_prev.add(v_dir.scale(ds / vmag))
                } else {
                    p_old
                };
                let blended = p_old.scale(w2_eff).add(marched.scale(1.0 - w2_eff));
                max_geom_res = max_geom_res.max(blended.sub(p_old).norm());
                new_nodes[i + 1][j] = blended;
            }
        }
        jet.nodes = new_nodes;

        // 3. Recompute jet panel normals/centroids (`0x43eea6`)
        recompute_jet_panels(jet);

        // 4. Update Bernoulli vortex-sheet density `lambda` using W1_eff (`0x415d00`)
        //    Bernoulli total-pressure jump: Delta_q = 0.5 * (V_ext^2 - (rho_j/rho_inf) * V_j^2)
        //    => |V_inner|^2 - |V_outer|^2 = -2 * Delta_q => lambda_target = -Delta_q / V_mean
        let delta_q = 0.5 * (v_ext * v_ext - jet.rho_ratio * jet.jet_velocity * jet.jet_velocity);
        for (idx, jp) in jet.panels.iter_mut().enumerate() {
            let v_tan = panel_vels[idx].norm().max(0.1);
            let lam_target = (delta_q / v_tan) * fs.beta_mach;
            let lam_new = w1_eff * jp.lambda + (1.0 - w1_eff) * lam_target;
            max_lam_res = max_lam_res.max((lam_new - jp.lambda).abs());
            jp.lambda = lam_new;
        }

        // 5. Update downstream jet far-axis vector from last axial bay (`0x416450`)
        let c_prev = ring_centroid(&jet.nodes[n_ax - 1]);
        let c_last = ring_centroid(&jet.nodes[n_ax]);
        let ax_vec = c_last.sub(c_prev);
        if ax_vec.norm() > 1.0e-6 {
            jet.axis = ax_vec.normalize();
        }

        // 6. Tail call: streamwise carry integration (`panel_row_carry_build`, 0x4165c0)
        panel_row_carry_build(jet);
    }

    (max_geom_res, max_lam_res)
}

fn ring_centroid(ring: &[Vec3]) -> Vec3 {
    if ring.is_empty() {
        return Vec3::default();
    }
    let mut s = Vec3::default();
    for &p in ring {
        s = s.add(p);
    }
    s.scale(1.0 / (ring.len() as f64))
}

/// Run the full `1..=itR` outer jet/propeller slipstream coupling loop
/// (`outer_iteration_driver`, native `FUN_00406104`).
#[allow(clippy::too_many_arguments)]
pub fn run_outer_jet_coupling(
    mesh: &AircraftMesh,
    aic: &AicSystem,
    regime: &FlightRegime,
    fs: &Freestream,
    base_strengths: &[f64],
    it_r: usize,
    ground_effect: i32,
) -> Result<JetCouplingResult, SingularMatrixError> {
    let n = mesh.panels.len();
    let mut jets = mesh.jets.clone();
    if jets.is_empty() || it_r == 0 {
        return Ok(JetCouplingResult {
            jets,
            gamma_jet: vec![0.0; n],
            v_jet_panels: vec![Vec3::default(); n],
            slipstream_q_head: vec![1.0; n],
            geom_residual: 0.0,
            lambda_residual: 0.0,
        });
    }

    init_jet_freestream(&mut jets, fs, regime.mach);
    let mirror = MirrorConfig::new(mesh.symmetry, ground_effect, regime.ground_height);
    let evaluator = OffBodyEvaluator::new(mesh, regime.mach, ground_effect, regime.ground_height);

    let mut gamma_jet = vec![0.0_f64; n];
    let mut total_strengths = base_strengths.to_vec();
    let mut v_jet_panels = vec![Vec3::default(); n];
    let mut geom_residual = 0.0_f64;
    let mut lambda_residual = 0.0_f64;

    let w1 = regime.w1.clamp(0.0, 0.95);
    let w2 = regime.w2.clamp(0.0, 0.95);

    for iter in 1..=it_r {
        // Native `0x406104` relaxation ramp: (0, 0.5*W, W)
        let (w1_eff, w2_eff) = match iter {
            1 => (0.0, 0.0),
            2 => (0.5 * w1, 0.5 * w2),
            _ => (w1, w2),
        };

        if regime.mach.abs() < 1.0e-6 {
            zero_mach_correction_pass(&mut jets, &evaluator, fs, &total_strengths, &mirror, w1_eff);
        }

        let (gr, lr) = panel_surface_update_pass(
            &mut jets,
            &evaluator,
            fs,
            &total_strengths,
            &mirror,
            w1_eff,
            w2_eff,
        );
        geom_residual = gr;
        lambda_residual = lr;

        // Evaluate V_jet at every aircraft panel centroid (`block_influence_accumulate`, 0x416c05)
        v_jet_panels =
            block_influence_accumulate(mesh, &jets, fs.inv_beta, ground_effect, regime.ground_height);

        // Solve ONLY the 5th jet RHS column `b_jet[i] = -(n_i . V_jet_i)` (NO AIC rebuild!)
        let rhs_jet: Vec<f64> = mesh
            .panels
            .iter()
            .enumerate()
            .map(|(i, p)| -p.normal.dot(v_jet_panels[i]))
            .collect();
        let (sol_jet, _iters, _res) = solve_block_jacobi_minres(aic, mesh, &rhs_jet)?;
        gamma_jet = sol_jet;

        // Superpose: gamma = gamma_base (V8-scaled) + gamma_jet (unscaled by V8, 0x40f664)
        for i in 0..n {
            total_strengths[i] = base_strengths[i] + gamma_jet[i];
        }
    }

    let slipstream_q_head = probe_slipstream_containment(mesh, &jets, fs.speed);

    Ok(JetCouplingResult {
        jets,
        gamma_jet,
        v_jet_panels,
        slipstream_q_head,
        geom_residual,
        lambda_residual,
    })
}
