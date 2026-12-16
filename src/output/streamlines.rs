//! 3D streamline / contour band marching and cubic Hermite plane interpolation (`lnT != 0`).
//!
//! Reconstructs:
//! - `contour_band_driver` (native `FUN_0042558c`, `0x42558c..0x42608a`);
//! - `contour_row_march` (native `FUN_0042608a`, `0x42608a..0x4266b6`);
//! - `cubic_hermite_eval` (native `FUN_004266b6`, `0x4266b6..0x4267a4`).

use std::fmt::Write as _;

use crate::influence::offbody::OffBodyEvaluator;
use crate::model::{PanelFlow, StreamlineBandResult, StreamlineBandSpec, Vec3};

/// Evaluate the cubic Hermite interpolant passing through `(x0, y0)` with slope `m0`
/// and `(x1, y1)` with slope `m1` at query point `x` (`cubic_hermite_eval`, `0x4266b6`).
pub fn cubic_hermite_eval(x0: f64, y0: f64, m0: f64, x1: f64, y1: f64, m1: f64, x: f64) -> f64 {
    let h = x1 - x0;
    if h.abs() < 1.0e-12 {
        return y0;
    }
    let t = ((x - x0) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
}

/// Trace all streamlines in one `lnT` contour band pass (`contour_band_driver`, `0x42558c`).
pub fn trace_streamline_band<F>(
    evaluator: &OffBodyEvaluator<'_>,
    spec: &StreamlineBandSpec,
    v_inf: Vec3,
    strengths: &[f64],
    panel_flows: &[PanelFlow],
    jet_vel_fn: &F,
) -> StreamlineBandResult
where
    F: Fn(Vec3) -> Vec3,
{
    let n_sl = spec
        .n_streamlines
        .min(spec.y_init.len())
        .min(spec.z_init.len());
    if n_sl == 0 {
        return StreamlineBandResult::default();
    }

    let dir = if spec.dir_sign < 0.0 { -1.0 } else { 1.0 };
    let mut lines: Vec<Vec<Vec3>> = (0..n_sl)
        .map(|i| vec![Vec3::new(spec.x_start, spec.y_init[i], spec.z_init[i])])
        .collect();
    let mut cur_pts: Vec<Vec3> = lines.iter().map(|l| l[0]).collect();

    let dx_band = spec.dx_step.abs().max(1.0e-3);
    let n_xs = spec.n_x_stations.max(1);
    let step_scale = spec.step_scale.abs().clamp(0.01, 2.0);
    let tol = spec.tol.abs().max(1.0e-5);

    let mut x_band = spec.x_start;
    let max_bands = 200usize;
    for _band in 0..max_bands {
        if (dir > 0.0 && x_band >= spec.x_end) || (dir < 0.0 && x_band <= spec.x_end) {
            break;
        }
        let target_xs: Vec<f64> = (1..=n_xs)
            .map(|k| x_band + dir * dx_band * (k as f64) / (n_xs as f64))
            .collect();

        for i in 0..n_sl {
            let sampled = march_single_streamline(
                evaluator,
                &mut cur_pts[i],
                &target_xs,
                dir,
                dx_band / (n_xs as f64) * step_scale,
                tol,
                v_inf,
                strengths,
                panel_flows,
                jet_vel_fn,
            );
            lines[i].extend(sampled);
        }

        x_band += dir * dx_band;
    }

    StreamlineBandResult { lines }
}

/// Predictor-corrector streamline march across target `x`-planes with cubic Hermite
/// plane crossings (`contour_row_march`, native `0x42608a`).
#[allow(clippy::too_many_arguments)]
fn march_single_streamline<F>(
    evaluator: &OffBodyEvaluator<'_>,
    pt: &mut Vec3,
    target_xs: &[f64],
    dir: f64,
    base_ds: f64,
    tol: f64,
    v_inf: Vec3,
    strengths: &[f64],
    panel_flows: &[PanelFlow],
    jet_vel_fn: &F,
) -> Vec<Vec3>
where
    F: Fn(Vec3) -> Vec3,
{
    let mut hits = Vec::with_capacity(target_xs.len());
    let mut next_target = 0usize;
    let max_ds = base_ds.clamp(1.0e-4, 0.25);
    let mut ds = (max_ds * 0.25).clamp(1.0e-4, 0.05);

    for _step in 0..20000 {
        if next_target >= target_xs.len() {
            break;
        }
        let p0 = *pt;
        let v0 = evaluator.total_velocity(p0, v_inf, strengths, Some(panel_flows), jet_vel_fn(p0));
        let v0_mag = v0.norm();
        if v0_mag < 1.0e-8 {
            break;
        }
        let d0 = v0.scale(dir / v0_mag);

        // Adaptive predictor-corrector (Heun / trapezoidal with step halving on curvature, 0x42608a)
        let (p1, v1) = loop {
            let mut p_cand = p0.add(d0.scale(ds));
            let mut v_cand = v0;
            for _corr in 0..5 {
                v_cand = evaluator.total_velocity(
                    p_cand,
                    v_inf,
                    strengths,
                    Some(panel_flows),
                    jet_vel_fn(p_cand),
                );
                let v1_mag = v_cand.norm().max(1.0e-8);
                let d1 = v_cand.scale(dir / v1_mag);
                let p_new = p0.add(d0.add(d1).scale(0.5 * ds));
                let err = p_new.sub(p_cand).norm();
                p_cand = p_new;
                if err < tol * 1.0e-3 {
                    break;
                }
            }
            let d1 = v_cand.scale(dir / v_cand.norm().max(1.0e-8));
            let trunc_err = 0.5 * ds * d1.sub(d0).norm();
            if trunc_err > tol && ds > 1.0e-3 {
                ds *= 0.5;
                continue;
            }
            if trunc_err < 0.2 * tol && ds < max_ds {
                ds = (ds * 1.5).min(max_ds);
            }
            break (p_cand, v_cand);
        };

        // Check whether segment [p0.x .. p1.x] crosses one or more target x-planes
        let vx0 = if v0.x.abs() > 1.0e-8 { v0.x } else { 1.0e-8 };
        let vx1 = if v1.x.abs() > 1.0e-8 { v1.x } else { 1.0e-8 };
        let my0 = v0.y / vx0;
        let mz0 = v0.z / vx0;
        let my1 = v1.y / vx1;
        let mz1 = v1.z / vx1;

        while next_target < target_xs.len() {
            let xt = target_xs[next_target];
            let crossed = if dir > 0.0 {
                p1.x >= xt
            } else {
                p1.x <= xt
            };
            if !crossed {
                break;
            }
            let yt = cubic_hermite_eval(p0.x, p0.y, my0, p1.x, p1.y, my1, xt);
            let zt = cubic_hermite_eval(p0.x, p0.z, mz0, p1.x, p1.z, mz1, xt);
            hits.push(Vec3::new(xt, yt, zt));
            next_target += 1;
        }

        *pt = p1;
    }

    hits
}

/// Format traced streamline bands into the native `.ou` table (`0x42558c`).
pub fn append_streamline_report(out: &mut String, bands: &[StreamlineBandResult]) {
    for (b_idx, band) in bands.iter().enumerate() {
        if band.lines.is_empty() {
            continue;
        }
        let _ = writeln!(
            out,
            " LINII TOKA (BAND {:2}, N ={:4})",
            b_idx + 1,
            band.lines.len()
        );
        let _ = writeln!(out, "    I         X          Y          Z");
        for (i, pts) in band.lines.iter().enumerate() {
            for p in pts {
                let _ = writeln!(out, " {:4} {:10.5} {:10.5} {:10.5}", i + 1, p.x, p.y, p.z);
            }
        }
        // Native trailing sentinel record `(-1, 0, 0, 0)`
        let _ = writeln!(out, "   -1    0.00000    0.00000    0.00000");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_hermite_recovers_cubic_polynomial_exact() {
        // y(x) = x^3 - 2x^2 + x + 3, y'(x) = 3x^2 - 4x + 1
        let f = |x: f64| x.powi(3) - 2.0 * x * x + x + 3.0;
        let df = |x: f64| 3.0 * x * x - 4.0 * x + 1.0;
        for &xq in &[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0] {
            let y = cubic_hermite_eval(0.0, f(0.0), df(0.0), 2.0, f(2.0), df(2.0), xq);
            assert!((y - f(xq)).abs() < 1e-12);
        }
    }
}
