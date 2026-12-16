//! Periodic angle-parameterized cubic spline interpolation and chordwise
//! cosine spacing tables.
//!
//! Reconstructs:
//! - `spacing_table_fill` (native `0x441690`),
//! - `spacing_table_fill_fraction` (native `0x441531`),
//! - `spline_knot_table_build` (native `0x44191b`),
//! - `spline_second_derivative_setup` (native `0x43fa51`),
//! - `knot_table_spline_eval` (native `0x44178f`).

use crate::constants::PANSYM_PI;

/// Truncated `2*pi` value stored at `0x0047ab98` for airfoil angle unwrapping.
#[allow(clippy::approx_constant)]
const SPLINE_TWO_PI: f64 = 6.283_185_3;

/// Exact knot match snap tolerance stored at `0x0047ab68`.
const KNOT_SNAP_TOL: f64 = 2.0e-5;

/// Full cosine spacing in `[0, 1]` with `n` points (`spacing_table_fill`,
/// native `0x441690`, selected when wing `NU < 0`).
pub fn cosine_spacing(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![0.0; n];
    }
    let denom = (n - 1) as f64;
    (0..n)
        .map(|i| {
            let theta = (i as f64) * std::f64::consts::PI / denom;
            0.5 * (1.0 - theta.cos())
        })
        .collect()
}

/// Fractional cosine spacing (`spacing_table_fill_fraction`, native `0x441531`,
/// selected when wing `NU > 100`).
///
/// Decodes `r = floor(nu / 100)`, `n = nu - 100 * r`, `f = r / 10.0`.
pub fn fractional_cosine_spacing(nu: i32) -> Vec<f64> {
    let r = (nu / 100) as f32;
    let n = (nu - 100 * (nu / 100)) as usize;
    let f = (r / 10.0_f32) as f64;
    if n <= 1 {
        return vec![0.0; n];
    }
    let denom = (n - 1) as f64;
    let raw: Vec<f64> = (0..n)
        .map(|i| {
            let theta = (i as f64) * PANSYM_PI * f / denom;
            0.5 * (1.0 - theta.cos())
        })
        .collect();
    let t0 = raw[0];
    let span = raw[n - 1] - t0;
    if span.abs() < 1e-15 {
        return raw;
    }
    raw.into_iter().map(|v| (v - t0) / span).collect()
}

/// Cubic spline segment coefficients on `[knots[k], knots[k+1]]`.
#[derive(Debug, Clone)]
pub struct CubicSpline {
    pub knots: Vec<f64>,
    pub c0: Vec<f64>,
    pub c1: Vec<f64>,
    pub c2: Vec<f64>,
    pub c3: Vec<f64>,
}

impl CubicSpline {
    /// Fit a cubic spline over strictly increasing `knots` and corresponding
    /// `values` (`spline_second_derivative_setup`, native `0x43fa51`).
    ///
    /// Uses clamped endpoint slopes `(bc_a, bc_b)` when `m > 3` (matching
    /// `0x43fa51` with default `bc_a = bc_b = 0.0`) and natural BCs for `m == 3`.
    pub fn fit(knots: &[f64], values: &[f64], bc_a: f64, bc_b: f64) -> Self {
        let m = knots.len();
        assert_eq!(m, values.len());
        let mut c0 = values.to_vec();
        let mut c1 = vec![0.0; m];
        let mut c2 = vec![0.0; m];
        let mut c3 = vec![0.0; m];

        if m <= 1 {
            return Self {
                knots: knots.to_vec(),
                c0,
                c1,
                c2,
                c3,
            };
        }
        if m == 2 {
            let h = knots[1] - knots[0];
            let slope = if h.abs() > 1e-15 {
                (values[1] - values[0]) / h
            } else {
                0.0
            };
            c1[0] = slope;
            c1[1] = slope;
            return Self {
                knots: knots.to_vec(),
                c0,
                c1,
                c2,
                c3,
            };
        }

        let h: Vec<f64> = (0..m - 1).map(|k| knots[k + 1] - knots[k]).collect();
        let mut diag = vec![0.0; m];
        let mut rhs = vec![0.0; m];

        diag[0] = 2.0 * h[0];
        for k in 1..m - 1 {
            diag[k] = 2.0 * (h[k - 1] + h[k]);
            rhs[k] = (values[k + 1] - values[k]) / h[k] - (values[k] - values[k - 1]) / h[k - 1];
        }
        diag[m - 1] = 2.0 * h[m - 2];

        if m == 3 {
            rhs[0] = 0.0;
            rhs[2] = 0.0;
        } else {
            rhs[0] = (values[1] - values[0]) / h[0] - bc_a;
            rhs[m - 1] = bc_b - (values[m - 1] - values[m - 2]) / h[m - 2];
        }

        // Thomas algorithm forward elimination
        for k in 0..m - 1 {
            let q = h[k] / diag[k];
            diag[k + 1] -= q * h[k];
            rhs[k + 1] -= q * rhs[k];
        }

        // Back-substitution for m_k = S''(t_k) / 6
        let mut s_m = vec![0.0; m];
        s_m[m - 1] = rhs[m - 1] / diag[m - 1];
        for k in (0..m - 1).rev() {
            s_m[k] = (rhs[k] - h[k] * s_m[k + 1]) / diag[k];
        }

        // Convert to Horner polynomial coefficients per interval
        for k in 0..m - 1 {
            c0[k] = values[k];
            c1[k] = (values[k + 1] - values[k]) / h[k] - (2.0 * s_m[k] + s_m[k + 1]) * h[k];
            c2[k] = 3.0 * s_m[k];
            c3[k] = (s_m[k + 1] - s_m[k]) / h[k];
        }
        c0[m - 1] = values[m - 1];
        c1[m - 1] =
            (values[m - 1] - values[m - 2]) / h[m - 2] + (2.0 * s_m[m - 1] + s_m[m - 2]) * h[m - 2];
        c2[m - 1] = 3.0 * s_m[m - 1];
        c3[m - 1] = c3[m - 2];

        Self {
            knots: knots.to_vec(),
            c0,
            c1,
            c2,
            c3,
        }
    }

    /// Evaluate the spline at query parameter `t` (`knot_table_spline_eval`,
    /// native `0x44178f`).
    pub fn eval(&self, t: f64) -> f64 {
        let m = self.knots.len();
        if m == 0 {
            return 0.0;
        }
        for k in 0..m {
            if (t - self.knots[k]).abs() <= KNOT_SNAP_TOL {
                return self.c0[k];
            }
        }
        // Binary search for bracketing interval [lo, lo + 1]
        let mut lo = 0usize;
        let mut hi = m - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if t < self.knots[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let dt = t - self.knots[lo];
        ((self.c3[lo] * dt + self.c2[lo]) * dt + self.c1[lo]) * dt + self.c0[lo]
    }
}

/// Clamp `2*x - 1` into `[-1, 1]` before `acos` (`0x44191b`).
#[inline]
fn clamp_acos_arg(x: f64) -> f64 {
    let s = 2.0 * x - 1.0;
    s.clamp(-1.0, 1.0)
}

/// Resample a closed airfoil contour `(x, y)` (ordered TE lower -> LE -> TE upper)
/// onto chordwise stations `t_stations` in `[0, 1]` using the $\theta$-parameterized
/// cubic spline (`spline_knot_table_build`, native `0x44191b`).
///
/// Returns `(x_out, y_out)` of length `2 * t_stations.len() - 1` ordered:
/// - `0..n`: lower surface from TE (`t_{n-1}`) to LE (`t_0`),
/// - `n..2n-1`: upper surface from `t_1` to TE (`t_{n-1}`).
pub fn resample_airfoil_contour(
    contour_x: &[f64],
    contour_y: &[f64],
    t_stations: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let m = contour_x.len();
    let mut theta = Vec::with_capacity(m);
    let mut prev = 0.0_f64;
    for &x in contour_x {
        let mut th = clamp_acos_arg(x).acos();
        if th < prev {
            th = SPLINE_TWO_PI - th;
        }
        theta.push(th);
        prev = th;
    }

    // Deduplicate near-identical knots so the tridiagonal system never divides by zero
    let mut clean_th: Vec<f64> = Vec::with_capacity(m);
    let mut clean_y: Vec<f64> = Vec::with_capacity(m);
    for (i, (&th, &y)) in theta.iter().zip(contour_y.iter()).enumerate() {
        if i == 0 || (th - *clean_th.last().unwrap()).abs() > 1e-12 {
            clean_th.push(th);
            clean_y.push(y);
        }
    }

    let spline = CubicSpline::fit(&clean_th, &clean_y, 0.0, 0.0);
    let n = t_stations.len();
    let mut x_out = Vec::with_capacity(2 * n - 1);
    let mut y_out = Vec::with_capacity(2 * n - 1);

    // Lower surface: TE (t_{n-1}) -> LE (t_0), theta in [0, pi]
    for r in 0..n {
        let x = t_stations[n - 1 - r];
        let th = clamp_acos_arg(x).acos();
        x_out.push(x);
        y_out.push(spline.eval(th));
    }
    // Upper surface: t_1 -> TE (t_{n-1}), theta in (pi, 2*pi]
    for r in 0..n.saturating_sub(1) {
        let x = t_stations[1 + r];
        let th = SPLINE_TWO_PI - clamp_acos_arg(x).acos();
        x_out.push(x);
        y_out.push(spline.eval(th));
    }

    (x_out, y_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_spacing_endpoints_and_symmetry() {
        let t = cosine_spacing(9);
        assert_eq!(t.len(), 9);
        assert!((t[0] - 0.0).abs() < 1e-14);
        assert!((t[4] - 0.5).abs() < 1e-14);
        assert!((t[8] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn cubic_spline_recovers_quadratic() {
        let xs: Vec<f64> = (0..11).map(|i| i as f64 * 0.1).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| x * (1.0 - x)).collect();
        let sp = CubicSpline::fit(&xs, &ys, 1.0, -1.0);
        for &xq in &[0.05, 0.25, 0.5, 0.73, 0.95] {
            let expected = xq * (1.0 - xq);
            assert!((sp.eval(xq) - expected).abs() < 1e-6);
        }
    }
}
