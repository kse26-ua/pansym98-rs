//! 3D Aerodynamic Influence Coefficient (AIC) matrix assembly.
//!
//! Reconstructs `apply_gunpack_transform` (native `FUN_00406af4`, `0x406af4..0x408ab1`).
//!
//! For a given compressibility factor `beta = sqrt(1 - M^2)` and ground height
//! `Hekr`, Pansym98 builds three `N x N` velocity-influence matrices `(Vx, Vy, Vz)`
//! where entry `(i, j)` is the physical velocity vector induced at collocation
//! point `i` by unit unknown `j`, then projects along each collocation panel's
//! outward unit normal to form the Neumann boundary-condition matrix:
//!
//! ```text
//! A[i, j] = Vx[i, j] * nx[i] + Vy[i, j] * ny[i] + Vz[i, j] * nz[i]
//! ```
//!
//! Unknown layout per strip (`IBLOCK`):
//! - Closed lifting strip (`StripKind::LiftingClosed`, `IME = 1`, `2*M` panels:
//!   `0..M-1` upper LE->TE, `M..2M-1` lower LE->TE):
//!   - Columns `0..M-1`: `M` piecewise-linear nodal vorticity strengths `gamma_0..gamma_{M-1}`
//!     (shared by upper and lower surfaces, with Kutta condition `gamma_M = 0` at TE
//!     enforced directly by dropping the `phi_1` contribution of TE panel `M-1`,
//!     closed by Helmholtz chordwise side-edges and semi-infinite trailing wake filaments).
//!   - Columns `M..2M-1`: `M` constant quadrilateral source densities `q_0..q_{M-1}`
//!     (paired symmetrically across upper panel `j` and lower panel `M + j`).
//! - Thin lifting strip (`StripKind::LiftingThin`, `IME = 2`, `M` panels):
//!   - Columns `0..M-1`: `M` piecewise-linear nodal vorticity strengths with Kutta condition
//!     and wake closure.
//! - Non-lifting body strip (`StripKind::NonLifting`, `IME = 3`, `K` panels):
//!   - Columns `0..K-1`: `K` constant quadrilateral source densities evaluated by
//!     `panel_influence_source_only` (`0x412b5e`).

pub mod jet;
pub mod kernels;
pub mod offbody;
pub mod wake;

use crate::influence::kernels::{
    panel_influence_lifting, panel_influence_source_only, MirrorConfig, StretchedQuad,
};
use crate::influence::wake::wake_network_influence;
use crate::linalg::{invert_full_pivot, Matrix, SingularMatrixError};
use crate::model::{AircraftMesh, Strip, StripKind, Vec3};

/// Assembled 3D aerodynamic influence matrices for one `(Mach, Hekr)` pair.
///
/// Unlike the 1998 Fortran binary (which streamed float32 strips through scratch
/// unit `2` on disk to fit in 1990s RAM), the Rust solver retains the full
/// `f64` velocity influence matrices in memory for fast multi-regime superposition
/// and exact surface velocity reconstruction.
#[derive(Debug, Clone)]
pub struct AicSystem {
    pub n_panels: usize,
    /// Compressibility factor `beta = sqrt(1 - M^2)`.
    pub beta: f64,
    /// Prandtl-Glauert stretch factor `inv_beta = 1 / beta`.
    pub inv_beta: f64,
    /// `N x N` physical `Vx` induced-velocity influence matrix.
    pub vx: Matrix,
    /// `N x N` physical `Vy` induced-velocity influence matrix.
    pub vy: Matrix,
    /// `N x N` physical `Vz` induced-velocity influence matrix.
    pub vz: Matrix,
    /// `N x N` normal-velocity Neumann AIC matrix `A[i, j] = V[i, j] . n[i]`.
    pub normal_aic: Matrix,
    /// Inverted diagonal strip blocks `A_{II}^{-1}` used as block-Jacobi
    /// preconditioners in `combine_unit_flow_solutions` (`0x40f664`).
    pub diag_block_inverses: Vec<Matrix>,
}

/// Determine the side-edge shedding selector `cVar21 in 0..=3` for strip `s_idx`
/// (native `0x4070ec..0x4071d0`).
///
/// For standard wings (`IBO = 0`) this is always `0` (include both inboard `side_a`
/// and outboard `side_b` chordwise vortex closures). When `IBO in {1, 2, 3}`, edge
/// strips of an element drop the side-edge vorticity that is shed into a separate
/// side-edge wake.
fn side_edge_selector(strips: &[Strip], s_idx: usize) -> u8 {
    let st = &strips[s_idx];
    let ibo = st.ibo;
    if ibo == 0 {
        return 0;
    }

    // Find contiguous strip range [first..=last] belonging to the same element
    let elem_id = st.element_id;
    let is_mir = st.is_mirrored;
    let mut first = s_idx;
    while first > 0
        && strips[first - 1].element_id == elem_id
        && strips[first - 1].is_mirrored == is_mir
    {
        first -= 1;
    }
    let mut last = s_idx;
    while last + 1 < strips.len()
        && strips[last + 1].element_id == elem_id
        && strips[last + 1].is_mirrored == is_mir
    {
        last += 1;
    }

    // Native `0x407100..0x4071c5` index comparison
    let at_left = s_idx == first;
    let at_right = s_idx == last;
    match ibo {
        1 if at_left => 1,
        2 if at_right => 2,
        3 => match (at_left, at_right) {
            (true, true) => 3,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 0,
        },
        _ => 0,
    }
}

/// Select the side-edge velocity combination according to `c_sel` (`0x4078f6..0x40797c`).
#[inline]
fn select_side_edge(c_sel: u8, side_a: Vec3, side_b: Vec3) -> Vec3 {
    match c_sel {
        1 => side_b,
        2 => side_a,
        3 => Vec3::default(),
        _ => side_a.add(side_b),
    }
}

/// Assemble the full 3D velocity-influence matrices `(Vx, Vy, Vz)`, normal AIC
/// matrix `A`, and inverted diagonal strip blocks `A_{II}^{-1}` (`0x406af4`).
pub fn assemble_aic(
    mesh: &AircraftMesh,
    mach: f64,
    ground_effect: i32,
    ground_y: f64,
) -> Result<AicSystem, SingularMatrixError> {
    let n = mesh.panels.len();
    let beta_sq = (1.0 - mach * mach).max(1.0e-6);
    let beta = beta_sq.sqrt();
    let inv_beta = 1.0 / beta;
    let mirror = MirrorConfig::new(mesh.symmetry, ground_effect, ground_y);

    // Precompute stretched panel quads and stretched collocation centroids
    let stretched_quads: Vec<StretchedQuad> = mesh
        .panels
        .iter()
        .map(|p| StretchedQuad::from_corners(&p.corners, inv_beta))
        .collect();
    let collocation_stretched: Vec<Vec3> = mesh
        .panels
        .iter()
        .map(|p| Vec3::new(p.centroid.x * inv_beta, p.centroid.y, p.centroid.z))
        .collect();

    // Stage 1 (native 0x406bc2..0x40700d): precompute wake filament velocities
    // wake_vel[fil_idx * n + row] for every collocation point `row` and filament `fil_idx`.
    let n_fils = mesh.wake_filaments.len();
    let mut wake_vel: Vec<Vec3> = vec![Vec3::default(); n_fils * n];
    for (f_idx, fil) in mesh.wake_filaments.iter().enumerate() {
        let base = f_idx * n;
        for (row, panel) in mesh.panels.iter().enumerate() {
            wake_vel[base + row] = wake_network_influence(
                fil,
                panel.centroid,
                inv_beta,
                mesh.ref_dims.rvr,
                &mirror,
            );
        }
    }

    let mut vx = Matrix::zeros(n, n);
    let mut vy = Matrix::zeros(n, n);
    let mut vz = Matrix::zeros(n, n);

    // Stage 2 (native 0x40700d..0x4087ec): assemble strip-column blocks
    for (s_idx, strip) in mesh.strips.iter().enumerate() {
        let col0 = strip.panel_start;
        let k_cnt = strip.panel_count;
        if k_cnt == 0 {
            continue;
        }

        match strip.kind {
            StripKind::NonLifting => {
                // Non-lifting body strip (IME = 3, KGSS = 3): constant source panels only (0x40733f)
                for j in 0..k_cnt {
                    let src_idx = col0 + j;
                    let q = &stretched_quads[src_idx];
                    let col = col0 + j;
                    for (row, &colloc) in collocation_stretched.iter().enumerate() {
                        let is_self = row == src_idx;
                        let v = panel_influence_source_only(q, colloc, is_self, &mirror);
                        vx.add_assign(row, col, v.x * inv_beta);
                        vy.add_assign(row, col, v.y);
                        vz.add_assign(row, col, v.z);
                    }
                }
            }
            StripKind::LiftingClosed => {
                // Closed thick lifting strip (IME = 1, 2*M panels: upper 0..M-1, lower M..2M-1)
                let m = k_cnt / 2;
                let c_sel = side_edge_selector(&mesh.strips, s_idx);
                let mut s_len = vec![0.0_f64; m];
                let mut s_pair = vec![0.0_f64; m];

                // Two passes: pass 0 = upper surface (0..M-1), pass 1 = lower surface (M..2M-1)
                for pass in 0..2 {
                    let is_lower = pass == 1;
                    let pass_offset = pass * m;

                    for j in 0..m {
                        let src_idx = col0 + pass_offset + j;
                        let q = &stretched_quads[src_idx];
                        s_len[j] = q.l20;
                        if j >= 1 {
                            s_pair[j - 1] = s_len[j - 1] + s_len[j];
                        }

                        for (row, &colloc) in collocation_stretched.iter().enumerate() {
                            let is_self = row == src_idx;
                            let inf =
                                panel_influence_lifting(q, colloc, is_self, is_lower, &mirror);

                            // 1. Downstream vorticity basis phi_1 -> col (j + 1), dropped at TE (j == M - 1)
                            //    to enforce the Kutta condition gamma_M = 0 (0x407841).
                            if j + 1 < m {
                                let c = col0 + j + 1;
                                vx.add_assign(row, c, inf.v_phi1.x * inv_beta);
                                vy.add_assign(row, c, inf.v_phi1.y);
                                vz.add_assign(row, c, inf.v_phi1.z);
                            }

                            // 2. Upstream vorticity basis phi_2 -> col j (0x407889)
                            {
                                let c = col0 + j;
                                vx.add_assign(row, c, inf.v_phi2.x * inv_beta);
                                vy.add_assign(row, c, inf.v_phi2.y);
                                vz.add_assign(row, c, inf.v_phi2.z);
                            }

                            // 3. Constant source density -> col (M + j), paired across upper & lower (0x4078c0)
                            {
                                let c = col0 + m + j;
                                vx.add_assign(row, c, inf.v_source.x * inv_beta);
                                vy.add_assign(row, c, inf.v_source.y);
                                vz.add_assign(row, c, inf.v_source.z);
                            }

                            // 4. Helmholtz cumulative side-edge closures for upstream panels 0..j (0x4078f6)
                            if j >= 1 {
                                let v_sel = select_side_edge(c_sel, inf.v_side_a, inf.v_side_b);
                                let v_both = inf.v_side_a.add(inf.v_side_b);

                                // Col 0 weighted by s_0 (selected side edges)
                                let w0 = s_len[0];
                                vx.add_assign(row, col0, v_sel.x * inv_beta * w0);
                                vy.add_assign(row, col0, v_sel.y * w0);
                                vz.add_assign(row, col0, v_sel.z * w0);

                                // Col j weighted by s_{j-1} (always both side edges, 0x4079c3)
                                let wp = s_len[j - 1];
                                vx.add_assign(row, col0 + j, v_both.x * inv_beta * wp);
                                vy.add_assign(row, col0 + j, v_both.y * wp);
                                vz.add_assign(row, col0 + j, v_both.z * wp);

                                // Intermediate cols 1..j-1 weighted by (s_{k-1} + s_k) (0x407a20)
                                for k in 1..j {
                                    let wk = s_pair[k - 1];
                                    let c = col0 + k;
                                    vx.add_assign(row, c, v_sel.x * inv_beta * wk);
                                    vy.add_assign(row, c, v_sel.y * wk);
                                    vz.add_assign(row, c, v_sel.z * wk);
                                }
                            }
                        }
                    }

                    // 5. Trailing-wake closure pass (native 0x407c6f..0x407f0b):
                    //    add S_c * (v_wake_left - v_wake_right) into vorticity cols 0..M-1
                    if let Some((left_fil, right_fil)) = mesh.strip_wake_links[s_idx] {
                        let base_l = left_fil * n;
                        let base_r = right_fil * n;
                        for j in 0..m {
                            let weight = if j == 0 { s_len[0] } else { s_pair[j - 1] };
                            let col = col0 + j;
                            for row in 0..n {
                                let dv = wake_vel[base_l + row].sub(wake_vel[base_r + row]);
                                vx.add_assign(row, col, (weight * dv.x) * inv_beta);
                                vy.add_assign(row, col, weight * dv.y);
                                vz.add_assign(row, col, weight * dv.z);
                            }
                        }
                    }
                }

                // 6. Wing-body carry-through virtual strip (native 0x407ff1..0x4087ec):
                //    adds bound vorticity (no source unknowns) and carry-through wake
                //    closures for fuselage-coupled root strips (`ICO > 0`).
                if let Some(ref ct_quads) = strip.carry_through_quads {
                    if ct_quads.len() == 2 * m {
                        let ct_stretched: Vec<StretchedQuad> = ct_quads
                            .iter()
                            .map(|c| StretchedQuad::from_corners(c, inv_beta))
                            .collect();
                        let mut ct_s_len = vec![0.0_f64; m];
                        let mut ct_s_pair = vec![0.0_f64; m];

                        for pass in 0..2 {
                            let is_lower = pass == 1;
                            let pass_offset = pass * m;

                            for j in 0..m {
                                let q = &ct_stretched[pass_offset + j];
                                ct_s_len[j] = q.l20;
                                if j >= 1 {
                                    ct_s_pair[j - 1] = ct_s_len[j - 1] + ct_s_len[j];
                                }

                                for (row, &colloc) in collocation_stretched.iter().enumerate() {
                                    // Native `DAT_024e2dec = -1` -> never a self-panel
                                    let inf =
                                        panel_influence_lifting(q, colloc, false, is_lower, &mirror);

                                    if j + 1 < m {
                                        let c = col0 + j + 1;
                                        vx.add_assign(row, c, inf.v_phi1.x * inv_beta);
                                        vy.add_assign(row, c, inf.v_phi1.y);
                                        vz.add_assign(row, c, inf.v_phi1.z);
                                    }
                                    {
                                        let c = col0 + j;
                                        vx.add_assign(row, c, inf.v_phi2.x * inv_beta);
                                        vy.add_assign(row, c, inf.v_phi2.y);
                                        vz.add_assign(row, c, inf.v_phi2.z);
                                    }
                                    if j >= 1 {
                                        // Unconditional side_a + side_b sum (0x40824b)
                                        let v_both = inf.v_side_a.add(inf.v_side_b);

                                        let w0 = ct_s_len[0];
                                        vx.add_assign(row, col0, v_both.x * inv_beta * w0);
                                        vy.add_assign(row, col0, v_both.y * w0);
                                        vz.add_assign(row, col0, v_both.z * w0);

                                        let wp = ct_s_len[j - 1];
                                        vx.add_assign(row, col0 + j, v_both.x * inv_beta * wp);
                                        vy.add_assign(row, col0 + j, v_both.y * wp);
                                        vz.add_assign(row, col0 + j, v_both.z * wp);

                                        for k in 1..j {
                                            let wk = ct_s_pair[k - 1];
                                            let c = col0 + k;
                                            vx.add_assign(row, c, v_both.x * inv_beta * wk);
                                            vy.add_assign(row, c, v_both.y * wk);
                                            vz.add_assign(row, c, v_both.z * wk);
                                        }
                                    }
                                }
                            }

                            if let Some((ct_left, ct_right)) = mesh.carry_through_wake_links[s_idx]
                            {
                                let base_l = ct_left * n;
                                let base_r = ct_right * n;
                                for j in 0..m {
                                    let weight = if j == 0 {
                                        ct_s_len[0]
                                    } else {
                                        ct_s_pair[j - 1]
                                    };
                                    let col = col0 + j;
                                    for row in 0..n {
                                        let dv =
                                            wake_vel[base_l + row].sub(wake_vel[base_r + row]);
                                        vx.add_assign(row, col, (weight * dv.x) * inv_beta);
                                        vy.add_assign(row, col, weight * dv.y);
                                        vz.add_assign(row, col, weight * dv.z);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            StripKind::LiftingThin => {
                // Thin lifting surface strip (IME = 2, M panels, vorticity unknowns only)
                let m = k_cnt;
                let c_sel = side_edge_selector(&mesh.strips, s_idx);
                let mut s_len = vec![0.0_f64; m];
                let mut s_pair = vec![0.0_f64; m];

                for j in 0..m {
                    let src_idx = col0 + j;
                    let q = &stretched_quads[src_idx];
                    s_len[j] = q.l20;
                    if j >= 1 {
                        s_pair[j - 1] = s_len[j - 1] + s_len[j];
                    }

                    for (row, &colloc) in collocation_stretched.iter().enumerate() {
                        let is_self = row == src_idx;
                        let inf = panel_influence_lifting(q, colloc, is_self, false, &mirror);

                        if j + 1 < m {
                            let c = col0 + j + 1;
                            vx.add_assign(row, c, inf.v_phi1.x * inv_beta);
                            vy.add_assign(row, c, inf.v_phi1.y);
                            vz.add_assign(row, c, inf.v_phi1.z);
                        }
                        {
                            let c = col0 + j;
                            vx.add_assign(row, c, inf.v_phi2.x * inv_beta);
                            vy.add_assign(row, c, inf.v_phi2.y);
                            vz.add_assign(row, c, inf.v_phi2.z);
                        }
                        if j >= 1 {
                            let v_sel = select_side_edge(c_sel, inf.v_side_a, inf.v_side_b);
                            let v_both = inf.v_side_a.add(inf.v_side_b);

                            let w0 = s_len[0];
                            vx.add_assign(row, col0, v_sel.x * inv_beta * w0);
                            vy.add_assign(row, col0, v_sel.y * w0);
                            vz.add_assign(row, col0, v_sel.z * w0);

                            let wp = s_len[j - 1];
                            vx.add_assign(row, col0 + j, v_both.x * inv_beta * wp);
                            vy.add_assign(row, col0 + j, v_both.y * wp);
                            vz.add_assign(row, col0 + j, v_both.z * wp);

                            for k in 1..j {
                                let wk = s_pair[k - 1];
                                let c = col0 + k;
                                vx.add_assign(row, c, v_sel.x * inv_beta * wk);
                                vy.add_assign(row, c, v_sel.y * wk);
                                vz.add_assign(row, c, v_sel.z * wk);
                            }
                        }
                    }
                }

                if let Some((left_fil, right_fil)) = mesh.strip_wake_links[s_idx] {
                    let base_l = left_fil * n;
                    let base_r = right_fil * n;
                    for j in 0..m {
                        let weight = if j == 0 { s_len[0] } else { s_pair[j - 1] };
                        let col = col0 + j;
                        for row in 0..n {
                            let dv = wake_vel[base_l + row].sub(wake_vel[base_r + row]);
                            vx.add_assign(row, col, (weight * dv.x) * inv_beta);
                            vy.add_assign(row, col, weight * dv.y);
                            vz.add_assign(row, col, weight * dv.z);
                        }
                    }
                }

                // Carry-through virtual strip for fuselage-coupled thin wings (0x407ff1)
                if let Some(ref ct_quads) = strip.carry_through_quads {
                    if ct_quads.len() == m {
                        let ct_stretched: Vec<StretchedQuad> = ct_quads
                            .iter()
                            .map(|c| StretchedQuad::from_corners(c, inv_beta))
                            .collect();
                        let mut ct_s_len = vec![0.0_f64; m];
                        let mut ct_s_pair = vec![0.0_f64; m];
                        for j in 0..m {
                            let q = &ct_stretched[j];
                            ct_s_len[j] = q.l20;
                            if j >= 1 {
                                ct_s_pair[j - 1] = ct_s_len[j - 1] + ct_s_len[j];
                            }
                            for (row, &colloc) in collocation_stretched.iter().enumerate() {
                                let inf =
                                    panel_influence_lifting(q, colloc, false, false, &mirror);
                                if j + 1 < m {
                                    let c = col0 + j + 1;
                                    vx.add_assign(row, c, inf.v_phi1.x * inv_beta);
                                    vy.add_assign(row, c, inf.v_phi1.y);
                                    vz.add_assign(row, c, inf.v_phi1.z);
                                }
                                {
                                    let c = col0 + j;
                                    vx.add_assign(row, c, inf.v_phi2.x * inv_beta);
                                    vy.add_assign(row, c, inf.v_phi2.y);
                                    vz.add_assign(row, c, inf.v_phi2.z);
                                }
                                if j >= 1 {
                                    let v_both = inf.v_side_a.add(inf.v_side_b);
                                    let w0 = ct_s_len[0];
                                    vx.add_assign(row, col0, v_both.x * inv_beta * w0);
                                    vy.add_assign(row, col0, v_both.y * w0);
                                    vz.add_assign(row, col0, v_both.z * w0);
                                    let wp = ct_s_len[j - 1];
                                    vx.add_assign(row, col0 + j, v_both.x * inv_beta * wp);
                                    vy.add_assign(row, col0 + j, v_both.y * wp);
                                    vz.add_assign(row, col0 + j, v_both.z * wp);
                                    for k in 1..j {
                                        let wk = ct_s_pair[k - 1];
                                        let c = col0 + k;
                                        vx.add_assign(row, c, v_both.x * inv_beta * wk);
                                        vy.add_assign(row, c, v_both.y * wk);
                                        vz.add_assign(row, c, v_both.z * wk);
                                    }
                                }
                            }
                        }
                        if let Some((ct_left, ct_right)) = mesh.carry_through_wake_links[s_idx] {
                            let base_l = ct_left * n;
                            let base_r = ct_right * n;
                            for j in 0..m {
                                let weight = if j == 0 {
                                    ct_s_len[0]
                                } else {
                                    ct_s_pair[j - 1]
                                };
                                let col = col0 + j;
                                for row in 0..n {
                                    let dv = wake_vel[base_l + row].sub(wake_vel[base_r + row]);
                                    vx.add_assign(row, col, (weight * dv.x) * inv_beta);
                                    vy.add_assign(row, col, weight * dv.y);
                                    vz.add_assign(row, col, weight * dv.z);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Stage 3 (native 0x40884b..0x4089b5): project (Vx, Vy, Vz) onto collocation normals
    let mut normal_aic = Matrix::zeros(n, n);
    for row in 0..n {
        let nrm = mesh.panels[row].normal;
        let off = row * n;
        for col in 0..n {
            normal_aic.data[off + col] = vx.data[off + col] * nrm.x
                + vy.data[off + col] * nrm.y
                + vz.data[off + col] * nrm.z;
        }
    }

    // Stage 4 (native 0x4089b5..0x408a44): invert each diagonal strip block A_{II}
    let mut diag_block_inverses = Vec::with_capacity(mesh.strips.len());
    for strip in &mesh.strips {
        let mut blk = normal_aic.submatrix(
            strip.panel_start,
            strip.panel_count,
            strip.panel_start,
            strip.panel_count,
        );
        invert_full_pivot(&mut blk)?;
        diag_block_inverses.push(blk);
    }

    Ok(AicSystem {
        n_panels: n,
        beta,
        inv_beta,
        vx,
        vy,
        vz,
        normal_aic,
        diag_block_inverses,
    })
}
