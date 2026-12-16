//! 3D quadrilateral panel velocity influence kernels (incompressible, stretched X).
//!
//! Reconstructs:
//! - `gunpack_config_init` (native `FUN_0041219b`, `0x41219b..0x4122f1`) — 4-quadrant
//!   symmetry (`Z = 0`) and ground-effect (`Y = Hekr`) image configuration;
//! - `panel_self_influence_f5` (native `FUN_004137c3`, `0x4137c3..0x4152d5`) — lifting
//!   quadrilateral kernel computing piecewise-linear vorticity basis velocities
//!   (`phi_1`, `phi_2`), chordwise side-edge vortex closures (`side_a`, `side_b`),
//!   constant source velocity (`source`), and analytical self-induction jumps;
//! - `reduced_quadrilateral_influence` (native `FUN_00412b5e`, `0x412b5e..0x4137c3`) —
//!   constant-source-only quadrilateral kernel for non-lifting body strips (`IME = 3`).
//!
//! All coordinates passed to these kernels must already be Prandtl-Glauert / Göthert
//! stretched along the streamwise axis (`x' = x / beta`, where `beta = sqrt(1 - M^2)`).
//! After evaluating the incompressible induced velocity `(vx', vy, vz)`, the caller
//! scales `vx = vx' / beta` to obtain the compressible velocity in physical space.

use crate::model::Vec3;

/// `1 / (8 * pi)` literal stored in `Pansym98.exe` `.rdata` at `0x0047a7b0`.
///
/// The factor of `1/2` absorbed into `1/(8*pi) = (1/2) * 1/(4*pi)` matches the
/// trapezoidal nodal-vorticity weights (`s_0`, `s_{k-1} + s_k`, `s_{j-1}`) used
/// when closing Helmholtz side-edge and trailing-wake circulation.
pub const INV_8PI_NATIVE: f64 = 0.039_788_7;

/// `1 / (2 * pi)` literal stored in `Pansym98.exe` `.rdata` at `0x0047a7c0`.
///
/// Used as the constant-source strip prefactor (`L20 / (2 * N) * 1 / (2 * pi) = L20 / (4 * pi * N)`).
pub const INV_2PI_NATIVE: f64 = 0.159_154_9;

/// Symmetry (`Z = 0`) and ground-effect (`Y = ground_offset`) image-pass descriptor
/// (mirrors `gunpack_config_init`, native `0x41219b`).
#[derive(Debug, Clone, Copy)]
pub struct MirrorConfig {
    /// Active Z-plane reflection (`suM > 0`: reflect `(x, y, z) -> (x, y, -z)`).
    pub mirror_z: bool,
    /// Active ground-plane reflection (`ekR != 0`: reflect `y -> 2 * ground_y - y`).
    pub mirror_y: bool,
    /// Ground-plane coordinate `Hekr` (`DAT_02673538`; in Pansym98 ground sits at
    /// `Y = Hekr`, typically `Hekr <= 0` below the aircraft).
    pub ground_y: f64,
}

/// One active mirror image pass: `(is_primary, mirrored_eval_point, velocity_sign)`.
pub type MirrorPass = (bool, Vec3, Vec3);

impl MirrorConfig {
    /// Construct mirror configuration from solver flags.
    pub fn new(symmetry: i32, ground_effect: i32, ground_y: f64) -> Self {
        Self {
            mirror_z: symmetry > 0,
            mirror_y: ground_effect != 0,
            ground_y,
        }
    }

    /// Return the active image passes `(is_primary, eval_point, vel_sign)` for a
    /// stretched collocation point `xp`.
    ///
    /// Pass ordering matches native `0x4151e7..0x4152d5`:
    /// 0. Primary: `(x, y, z)`, sign `(+1, +1, +1)`
    /// 1. Z-image (`suM > 0`): `(x, y, -z)`, sign `(+1, +1, -1)`
    /// 2. Y-image (`ekR != 0`): `(x, 2*H - y, z)`, sign `(+1, -1, +1)`
    /// 3. Y+Z image (both): `(x, 2*H - y, -z)`, sign `(+1, -1, -1)`
    #[inline]
    pub fn passes(&self, xp: Vec3) -> ([Option<MirrorPass>; 4], usize) {
        let mut out = [None; 4];
        let mut n = 0;

        out[n] = Some((true, xp, Vec3::new(1.0, 1.0, 1.0)));
        n += 1;

        if self.mirror_z {
            out[n] = Some((
                false,
                Vec3::new(xp.x, xp.y, -xp.z),
                Vec3::new(1.0, 1.0, -1.0),
            ));
            n += 1;
        }

        if self.mirror_y {
            let y_mir = 2.0 * self.ground_y - xp.y;
            out[n] = Some((
                false,
                Vec3::new(xp.x, y_mir, xp.z),
                Vec3::new(1.0, -1.0, 1.0),
            ));
            n += 1;

            if self.mirror_z {
                out[n] = Some((
                    false,
                    Vec3::new(xp.x, y_mir, -xp.z),
                    Vec3::new(1.0, -1.0, -1.0),
                ));
                n += 1;
            }
        }

        (out, n)
    }
}

/// Precomputed geometric invariants of a single Prandtl-Glauert-stretched
/// quadrilateral panel `(P0, P1, P2, P3)`, reused across all collocation points
/// (`fs[0..20]` scratch block in native `0x4137c3` and `0x412b5e`).
#[derive(Debug, Clone, Copy)]
pub struct StretchedQuad {
    /// Stretched panel corners `[P0, P1, P2, P3]`.
    pub p: [Vec3; 4],
    /// Arithmetic center `0.25 * (P0 + P1 + P2 + P3)`.
    pub center: Vec3,
    /// Rear spanwise edge `e23 = P3 - P2`.
    pub e23: Vec3,
    /// Inboard chordwise edge `e20 = P0 - P2` (rear -> front).
    pub e20: Vec3,
    /// Outboard chordwise edge `e13 = P3 - P1` (front -> rear).
    pub e13: Vec3,
    /// Edge sum `e20 + e13` (rate of change of spanwise strip vector `L_k`).
    pub e_sum: Vec3,
    /// Squared length `|e20|^2`.
    pub l20_sq: f64,
    /// Length `|e20|`.
    pub l20: f64,
    /// Squared length `|e13|^2`.
    pub l13_sq: f64,
}

impl StretchedQuad {
    /// Precompute stretched panel invariants from physical corners and `inv_beta = 1 / beta`.
    pub fn from_corners(corners: &[Vec3; 4], inv_beta: f64) -> Self {
        let p = [
            Vec3::new(corners[0].x * inv_beta, corners[0].y, corners[0].z),
            Vec3::new(corners[1].x * inv_beta, corners[1].y, corners[1].z),
            Vec3::new(corners[2].x * inv_beta, corners[2].y, corners[2].z),
            Vec3::new(corners[3].x * inv_beta, corners[3].y, corners[3].z),
        ];
        let e23 = p[3].sub(p[2]);
        let e20 = p[0].sub(p[2]);
        let e13 = p[3].sub(p[1]);
        let e_sum = e20.add(e13);
        let center = p[0].add(p[1]).add(p[2]).add(p[3]).scale(0.25);
        let l20_sq = e20.norm_sq();
        let l20 = l20_sq.sqrt();
        let l13_sq = e13.norm_sq();
        Self {
            p,
            center,
            e23,
            e20,
            e13,
            e_sum,
            l20_sq,
            l20,
            l13_sq,
        }
    }
}

/// Output velocity influence vectors returned by [`panel_influence_lifting`] (`0x4137c3`).
///
/// All five vectors are incompressible velocities in stretched space; the caller
/// must multiply each `.x` component by `inv_beta = 1 / sqrt(1 - M^2)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiftingInfluence {
    /// Downstream linear vorticity basis `phi_1(t) = 1 - t` (`f5_acc_01..03`, `0x24e2d58`).
    pub v_phi1: Vec3,
    /// Upstream linear vorticity basis `phi_2(t) = t` (`f5_acc_04..06`, `0x24e2d70`).
    pub v_phi2: Vec3,
    /// Full inboard side-edge filament `P2 -> P0` (`f5_acc_07..09`, `0x24e2d88`).
    pub v_side_a: Vec3,
    /// Full outboard side-edge filament `P1 -> P3` (`f5_acc_10..12`, `0x24e2da0`).
    pub v_side_b: Vec3,
    /// Constant quadrilateral source density `q` (`f5_acc_13..15`, `0x24e2db8`).
    pub v_source: Vec3,
}

/// Choose adaptive Gauss-midpoint subdivision count `N in {2, 4, 8, 16, 32}`
/// based on squared relative distance `rho^2 = |Xp - X0|^2 / |e20|^2`.
///
/// Mirrors the native integer-division loop (`0x100 / (N * N)` vs `rho^2`) at
/// `0x413b68..0x413b98` and `0x412e59..0x412e85`.
#[inline]
fn adaptive_subdivisions(xp: Vec3, q: &StretchedQuad) -> usize {
    if q.l20_sq <= 1.0e-30 {
        return 2;
    }
    let rho2 = xp.sub(q.center).norm_sq() / q.l20_sq;
    let mut n: usize = 2;
    while n < 32 {
        let thresh = (256 / (n * n)) as f64;
        if thresh <= rho2 {
            break;
        }
        n *= 2;
    }
    n
}

/// Evaluate the full lifting-panel velocity influence kernel (`panel_self_influence_f5`,
/// native `FUN_004137c3`, `0x4137c3..0x4152d5`).
///
/// Integrates `N` spanwise horseshoe-vortex strips and line-source strips across
/// the quadrilateral using adaptive midpoint quadrature (`N in {2, 4, 8, 16, 32}`),
/// sums over all active symmetry/ground mirror images, and applies the analytical
/// Cauchy principal-value / jump correction on the primary pass when `is_self` is true.
pub fn panel_influence_lifting(
    q: &StretchedQuad,
    xp_stretched: Vec3,
    is_self: bool,
    is_lower_surface: bool,
    mirror: &MirrorConfig,
) -> LiftingInfluence {
    let mut out = LiftingInfluence::default();
    if q.l20 <= 1.0e-15 {
        return out;
    }

    let (passes, n_passes) = mirror.passes(xp_stretched);

    for pass in passes.iter().take(n_passes).flatten() {
        let (is_primary, xp, sgn) = *pass;
        let n = adaptive_subdivisions(xp, q);
        let nf = n as f64;
        let dt_half = 0.5 / nf; // 1 / (2*N)
        let c_source = (q.l20 * INV_2PI_NATIVE) * dt_half; // L20 / (4*pi*N)
        let c_vort = (q.l20 * INV_8PI_NATIVE) * (2.0 * dt_half) * (2.0 * dt_half); // L20 / (8*pi*N^2)

        // Side-edge invariants along inboard edge e20 (P2->P0) and outboard edge e13 (P1->P3)
        let da = xp.sub(q.p[2]); // Xp - P2
        let db = xp.sub(q.p[3]); // Xp - P3

        let da_sq = da.norm_sq();
        let db_sq = db.norm_sq();
        let dot_a0 = q.e20.dot(da);
        let dot_b0 = q.e13.dot(db);
        let g_a0 = dot_a0 / da_sq.sqrt();
        let g_b0 = -dot_b0 / db_sq.sqrt();

        // Cross products cA = (Xp - P2) x e20 and cB = (Xp - P3) x e13
        let c_a = da.cross(q.e20);
        let c_b = db.cross(q.e13);
        let c_a_norm2 = c_a.norm_sq();
        let c_b_norm2 = c_b.norm_sq();
        let inv_ca2 = if c_a_norm2 > 1.0e-30 {
            1.0 / c_a_norm2
        } else {
            0.0
        };
        let inv_cb2 = if c_b_norm2 > 1.0e-30 {
            1.0 / c_b_norm2
        } else {
            0.0
        };

        let mut acc_phi1 = Vec3::default();
        let mut acc_phi2 = Vec3::default();
        let mut acc_sa_phi1 = 0.0;
        let mut acc_sb_phi1 = 0.0;
        let mut acc_sa_phi2 = 0.0;
        let mut acc_sb_phi2 = 0.0;
        let mut acc_src = Vec3::default();

        for k in 0..n {
            // Midpoint coordinate t_k = (2*k + 1) / (2*N) marching from rear (P2,P3) to front (P0,P1)
            let t_k = (2 * k + 1) as f64 * dt_half;
            // Piecewise-linear nodal weights:
            //   w1 = 2*(N - k) - 1  -> phi_1(t) = 1 - t (downstream node j+1)
            //   w2 = 2*k + 1        -> phi_2(t) = t     (upstream node j)
            let w1 = (2 * (n - k) - 1) as f64;
            let w2 = (2 * k + 1) as f64;

            // Strip endpoints: A_k = P2 + t_k * e20, B_k = P3 - t_k * e13
            // Relative vectors: r1 = Xp - A_k = da - t_k * e20, r2 = Xp - B_k = db + t_k * e13
            let r1 = da.sub(q.e20.scale(t_k));
            let r2 = db.add(q.e13.scale(t_k));
            let r1_norm = r1.norm();
            let r2_norm = r2.norm();
            let inv_r1 = 1.0 / r1_norm;
            let inv_r2 = 1.0 / r2_norm;

            // Side-edge closure scalar integrals from P2->A_k and P3->B_k
            let dot_ak = dot_a0 - t_k * q.l20_sq;
            let g_ak = g_a0 - dot_ak * inv_r1;
            acc_sa_phi1 += g_ak * w1;
            acc_sa_phi2 += g_ak * w2;

            let dot_bk = dot_b0 + t_k * q.l13_sq;
            let g_bk = dot_bk * inv_r2 + g_b0;
            acc_sb_phi1 += g_bk * w1;
            acc_sb_phi2 += g_bk * w2;

            // Spanwise strip vector L_k = B_k - A_k = e23 - t_k * (e20 + e13)
            let l_k = q.e23.sub(q.e_sum.scale(t_k));
            let l_norm = l_k.norm();
            let c_k = r1.cross(l_k);
            let c_k_norm2 = c_k.norm_sq();

            let q_k = if c_k_norm2 > 1.0e-30 {
                (l_k.dot(r1) * inv_r1 - l_k.dot(r2) * inv_r2) / c_k_norm2
            } else {
                0.0
            };

            // Spanwise bound-vortex segment contribution to phi_1 and phi_2
            acc_phi1 = acc_phi1.add(c_k.scale(q_k * w1));
            acc_phi2 = acc_phi2.add(c_k.scale(q_k * w2));

            // Line-source strip contribution: (L x c) * (Q / |L|) + L * ((1/|r2| - 1/|r1|) / |L|)
            let q_over_l = q_k / l_norm;
            let ratio_l = (inv_r2 - inv_r1) / l_norm;
            let src_k = l_k.cross(c_k).scale(q_over_l).add(l_k.scale(ratio_l));
            acc_src = acc_src.add(src_k);
        }

        // Combine bound-vortex integral with its side-edge closures
        let v1_pass = acc_phi1
            .add(c_a.scale(acc_sa_phi1 * inv_ca2))
            .add(c_b.scale(acc_sb_phi1 * inv_cb2))
            .scale(c_vort);
        let v2_pass = acc_phi2
            .add(c_a.scale(acc_sa_phi2 * inv_ca2))
            .add(c_b.scale(acc_sb_phi2 * inv_cb2))
            .scale(c_vort);

        // Full side-edge filaments along P2->P0 (side_a) and P1->P3 (side_b)
        // Used by assembly to close cumulative vorticity from upstream panels on the same strip.
        let r_p0 = xp.sub(q.p[0]).norm();
        let dot_a_end = dot_a0 - q.l20_sq;
        let coeff_sa = (g_a0 - dot_a_end / r_p0) * (inv_ca2 * INV_8PI_NATIVE);
        let vsa_pass = c_a.scale(coeff_sa);

        let r_p1 = xp.sub(q.p[1]).norm();
        let dot_b_end = dot_b0 + q.l13_sq;
        let coeff_sb = (dot_b_end / r_p1 + g_b0) * (inv_cb2 * INV_8PI_NATIVE);
        let vsb_pass = c_b.scale(coeff_sb);

        let vsrc_pass = acc_src.scale(c_source);

        // Accumulate with mirror-pass velocity sign
        out.v_phi1 = out.v_phi1.add(mul_elem(v1_pass, sgn));
        out.v_phi2 = out.v_phi2.add(mul_elem(v2_pass, sgn));
        out.v_side_a = out.v_side_a.add(mul_elem(vsa_pass, sgn));
        out.v_side_b = out.v_side_b.add(mul_elem(vsb_pass, sgn));
        out.v_source = out.v_source.add(mul_elem(vsrc_pass, sgn));

        // Analytical singular self-influence jump (primary pass only, native 0x414f78..0x4151d9)
        if is_primary && is_self {
            let a1 = q.p[2].add(q.p[3]).sub(q.p[0]).sub(q.p[1]).scale(0.5);
            let a2 = q.p[1].add(q.p[3]).sub(q.p[0]).sub(q.p[2]).scale(0.5);
            let a2_norm = a2.norm();
            let n_vec = a2.cross(a1);
            let n_sq = n_vec.norm_sq();
            if n_sq > 1.0e-30 {
                let surf_sign = if is_lower_surface { -1.0 } else { 1.0 };
                // Source normal jump: +/- (0.5 * L20 * |a2| / |N|^2) * N
                let m_src = surf_sign * (0.5 * q.l20 * a2_norm) / n_sq;
                out.v_source = out.v_source.add(n_vec.scale(m_src));

                // Tangential vorticity jump: +/- (0.25 * L20 / |N|^2) * (N x a2),
                // added equally to both phi_1 and phi_2 (sum = 0.5 * gamma_mid)
                let m_vort = surf_sign * (0.25 * q.l20) / n_sq;
                let vort_jump = n_vec.cross(a2).scale(m_vort);
                out.v_phi1 = out.v_phi1.add(vort_jump);
                out.v_phi2 = out.v_phi2.add(vort_jump);
            }
        }
    }

    out
}

/// Evaluate the constant-source-only quadrilateral velocity influence kernel
/// (`reduced_quadrilateral_influence`, native `FUN_00412b5e`, `0x412b5e..0x4137c3`).
///
/// Used for non-lifting body / fuselage / tip-cap strips (`IME = 3`, `KGSS = 3`).
/// Returns the incompressible source velocity in stretched space; the caller must
/// scale `.x` by `inv_beta = 1 / sqrt(1 - M^2)`.
pub fn panel_influence_source_only(
    q: &StretchedQuad,
    xp_stretched: Vec3,
    is_self: bool,
    mirror: &MirrorConfig,
) -> Vec3 {
    let mut out = Vec3::default();
    if q.l20 <= 1.0e-15 {
        return out;
    }

    let (passes, n_passes) = mirror.passes(xp_stretched);

    for pass in passes.iter().take(n_passes).flatten() {
        let (is_primary, xp, sgn) = *pass;
        let n = adaptive_subdivisions(xp, q);
        let nf = n as f64;
        let dt_half = 0.5 / nf;
        let c_source = (q.l20 * INV_2PI_NATIVE) * dt_half;

        let da = xp.sub(q.p[2]);
        let db = xp.sub(q.p[3]);

        let mut acc_src = Vec3::default();
        for k in 0..n {
            let t_k = (2 * k + 1) as f64 * dt_half;
            let r1 = da.sub(q.e20.scale(t_k));
            let r2 = db.add(q.e13.scale(t_k));
            let inv_r1 = 1.0 / r1.norm();
            let inv_r2 = 1.0 / r2.norm();

            let l_k = q.e23.sub(q.e_sum.scale(t_k));
            let l_norm = l_k.norm();
            let c_k = r1.cross(l_k);
            let c_k_norm2 = c_k.norm_sq();

            let q_k = if c_k_norm2 > 1.0e-30 {
                (l_k.dot(r1) * inv_r1 - l_k.dot(r2) * inv_r2) / c_k_norm2
            } else {
                0.0
            };

            let q_over_l = q_k / l_norm;
            let ratio_l = (inv_r2 - inv_r1) / l_norm;
            let src_k = l_k.cross(c_k).scale(q_over_l).add(l_k.scale(ratio_l));
            acc_src = acc_src.add(src_k);
        }

        let vsrc_pass = acc_src.scale(c_source);
        out = out.add(mul_elem(vsrc_pass, sgn));

        // Analytical self-influence source normal jump (primary pass only, 0x41350d..0x4136ac)
        if is_primary && is_self {
            let a1 = q.p[2].add(q.p[3]).sub(q.p[0]).sub(q.p[1]).scale(0.5);
            let a2 = q.p[1].add(q.p[3]).sub(q.p[0]).sub(q.p[2]).scale(0.5);
            let a2_norm = a2.norm();
            let n_vec = a2.cross(a1);
            let n_sq = n_vec.norm_sq();
            if n_sq > 1.0e-30 {
                let m_src = (0.5 * q.l20 * a2_norm) / n_sq;
                out = out.add(n_vec.scale(m_src));
            }
        }
    }

    out
}

#[inline]
fn mul_elem(v: Vec3, s: Vec3) -> Vec3 {
    Vec3::new(v.x * s.x, v.y * s.y, v.z * s.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_unit_square_self_source_jump_is_half() {
        // Unit square in X-Z plane: P0=(0,0,0), P1=(0,0,1), P2=(1,0,0), P3=(1,0,1)
        let corners = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
        ];
        let q = StretchedQuad::from_corners(&corners, 1.0);
        let mirror = MirrorConfig::new(0, 0, 0.0);
        let xp = Vec3::new(0.5, 0.0, 0.5);

        // Source self-influence on a planar quad should produce Vy = +0.5 (outward +Y)
        let res = panel_influence_lifting(&q, xp, true, false, &mirror);
        assert!(
            (res.v_source.y - 0.5).abs() < 1e-6,
            "expected Vy = 0.5, got {:?}",
            res.v_source
        );
        // Vorticity self-influence sum (v_phi1 + v_phi2) should produce Vx = +0.5 (+X upper)
        let vx_tot = res.v_phi1.x + res.v_phi2.x;
        assert!(
            (vx_tot - 0.5).abs() < 1e-6,
            "expected Vx = 0.5, got {vx_tot}"
        );

        // Lower surface flips both signs
        let res_lo = panel_influence_lifting(&q, xp, true, true, &mirror);
        assert!((res_lo.v_source.y + 0.5).abs() < 1e-6);
        assert!(((res_lo.v_phi1.x + res_lo.v_phi2.x) + 0.5).abs() < 1e-6);
    }

    #[test]
    fn source_only_matches_lifting_source() {
        let corners = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
        ];
        let q = StretchedQuad::from_corners(&corners, 1.0);
        let mirror = MirrorConfig::new(1, 0, 0.0);
        let xp = Vec3::new(0.3, 0.7, 0.4);
        let lift = panel_influence_lifting(&q, xp, false, false, &mirror);
        let src = panel_influence_source_only(&q, xp, false, &mirror);
        assert!((lift.v_source.x - src.x).abs() < 1e-12);
        assert!((lift.v_source.y - src.y).abs() < 1e-12);
        assert!((lift.v_source.z - src.z).abs() < 1e-12);
    }
}
