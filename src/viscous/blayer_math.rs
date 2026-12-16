//! Utility numerical primitives for the native `BLAYER` + Nash–Macdonald
//! viscous boundary-layer solver.
//!
//! Reconstructs:
//! - `monomial_series_accumulate` (native `0x42155e`) — bivariate polynomial evaluation;
//! - `weighted_station_smooth` (`0x42101d`) — BLAYER `DERIV` 3-point parabolic derivative;
//! - `adaptive_quadrature_driver` (`0x420b8b`) — adaptive Simpson's rule quadrature;
//! - `bisection_root_solve` (`0x42112f`) — bracketed bisection root finder;
//! - `sorted_table_lookup_interpolate` (`0x421876`) & `sorted_table_insert_aux` (`0x42173e`);
//! - `minmax_index_scan` (`0x420ab5`) & `spanwise_mirror_split` (`0x41a821`).

/// Evaluate a 4x4 bivariate polynomial `sum_{i=0..4} sum_{j=0..4} c[i][j] * x^i * y^j`
/// (`monomial_series_accumulate`, native `0x42155e`).
pub fn eval_bivariate_poly_4x4(c: &[[f64; 4]; 4], x: f64, y: f64) -> f64 {
    let mut sum = 0.0;
    let mut xp = 1.0;
    for row in c {
        let mut yp = 1.0;
        for &coeff in row {
            sum += coeff * xp * yp;
            yp *= y;
        }
        xp *= x;
    }
    sum
}

/// Evaluate a 1D polynomial `sum_{k} c[k] * x^k` using Horner's rule (`0x42155e`).
#[inline]
pub fn eval_poly_1d(c: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for &coeff in c.iter().rev() {
        acc = acc * x + coeff;
    }
    acc
}

/// Piecewise-linear lookup `y(x)` in a monotonically increasing table `(xs, ys)`,
/// clamped at endpoints (`sorted_table_lookup_interpolate`, native `0x421876`).
pub fn sorted_table_lookup(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return 0.0;
    }
    if n == 1 || x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let mut lo = 0usize;
    let mut hi = n - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dx = xs[hi] - xs[lo];
    if dx.abs() < 1.0e-15 {
        ys[lo]
    } else {
        let t = (x - xs[lo]) / dx;
        ys[lo] + t * (ys[hi] - ys[lo])
    }
}

/// Insert `(x, y)` into a sorted `(xs, ys)` table if `x` is not already present
/// within `1e-9` (`sorted_table_insert_aux`, native `0x42173e`). Returns insertion index.
pub fn sorted_table_insert(xs: &mut Vec<f64>, ys: &mut Vec<f64>, x: f64, y: f64) -> usize {
    let pos = xs.partition_point(|&v| v < x);
    if pos < xs.len() && (xs[pos] - x).abs() < 1.0e-9 {
        return pos;
    }
    xs.insert(pos, x);
    ys.insert(pos, y);
    pos
}

/// 3-point non-uniform parabolic derivative `df/ds` at all stations
/// (`weighted_station_smooth`, BLAYER `DERIV`, native `0x42101d`).
pub fn parabolic_derivative(s: &[f64], f: &[f64]) -> Vec<f64> {
    let n = s.len().min(f.len());
    let mut df = vec![0.0_f64; n];
    if n < 2 {
        return df;
    }
    if n == 2 {
        let ds = (s[1] - s[0]).max(1.0e-12);
        let slope = (f[1] - f[0]) / ds;
        df[0] = slope;
        df[1] = slope;
        return df;
    }

    // Interior stations: weighted central parabolic stencil
    for i in 1..n - 1 {
        let h1 = (s[i] - s[i - 1]).max(1.0e-12);
        let h2 = (s[i + 1] - s[i]).max(1.0e-12);
        df[i] = (h2 * (f[i] - f[i - 1]) / h1 + h1 * (f[i + 1] - f[i]) / h2) / (h1 + h2);
    }

    // Left endpoint: 3-point forward parabolic stencil
    {
        let h1 = (s[1] - s[0]).max(1.0e-12);
        let h2 = (s[2] - s[1]).max(1.0e-12);
        df[0] = ((2.0 * h1 + h2) * (f[1] - f[0]) / h1 - h1 * (f[2] - f[1]) / h2) / (h1 + h2);
    }

    // Right endpoint: 3-point backward parabolic stencil
    {
        let h1 = (s[n - 2] - s[n - 3]).max(1.0e-12);
        let h2 = (s[n - 1] - s[n - 2]).max(1.0e-12);
        df[n - 1] =
            ((h1 + 2.0 * h2) * (f[n - 1] - f[n - 2]) / h2 - h2 * (f[n - 2] - f[n - 3]) / h1)
                / (h1 + h2);
    }

    df
}

/// Adaptive Simpson's rule numerical quadrature on `[a, b]`
/// (`adaptive_quadrature_driver`, native `0x420b8b`).
pub fn adaptive_simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, tol: f64, max_depth: usize) -> f64 {
    if (b - a).abs() < 1.0e-15 {
        return 0.0;
    }
    let fa = f(a);
    let fb = f(b);
    let mid = 0.5 * (a + b);
    let fm = f(mid);
    let whole = (b - a) * (fa + 4.0 * fm + fb) / 6.0;
    adaptive_simpson_rec(&f, a, b, fa, fm, fb, whole, tol.max(1.0e-12), max_depth)
}

#[allow(clippy::too_many_arguments)]
fn adaptive_simpson_rec<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    fa: f64,
    fm: f64,
    fb: f64,
    whole: f64,
    tol: f64,
    depth: usize,
) -> f64 {
    let mid = 0.5 * (a + b);
    let lm = 0.5 * (a + mid);
    let rm = 0.5 * (mid + b);
    let flm = f(lm);
    let frm = f(rm);
    let left = (mid - a) * (fa + 4.0 * flm + fm) / 6.0;
    let right = (b - mid) * (fm + 4.0 * frm + fb) / 6.0;
    let delta = left + right - whole;
    if depth == 0 || delta.abs() <= 15.0 * tol {
        left + right + delta / 15.0
    } else {
        adaptive_simpson_rec(f, a, mid, fa, flm, fm, left, 0.5 * tol, depth - 1)
            + adaptive_simpson_rec(f, mid, b, fm, frm, fb, right, 0.5 * tol, depth - 1)
    }
}

/// Bracketed bisection root finder solving `f(x) == target` on `[a, b]`
/// (`bisection_root_solve`, native `0x42112f`).
pub fn bisection_root<F: Fn(f64) -> f64>(
    f: F,
    mut a: f64,
    mut b: f64,
    target: f64,
    tol: f64,
    max_iter: usize,
) -> f64 {
    let mut fa = f(a) - target;
    let fb = f(b) - target;
    if fa * fb > 0.0 {
        return if fa.abs() < fb.abs() { a } else { b };
    }
    for _ in 0..max_iter {
        let mid = 0.5 * (a + b);
        let fm = f(mid) - target;
        if fm.abs() <= tol || (b - a).abs() <= tol {
            return mid;
        }
        if fa * fm <= 0.0 {
            b = mid;
        } else {
            a = mid;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

/// Linear scan returning `(min_val, min_idx, max_val, max_idx)` (`minmax_index_scan`, `0x420ab5`).
pub fn minmax_index_scan(vals: &[f64]) -> (f64, usize, f64, usize) {
    if vals.is_empty() {
        return (0.0, 0, 0.0, 0);
    }
    let mut min_v = vals[0];
    let mut max_v = vals[0];
    let mut min_i = 0;
    let mut max_i = 0;
    for (i, &v) in vals.iter().enumerate().skip(1) {
        if v < min_v {
            min_v = v;
            min_i = i;
        }
        if v > max_v {
            max_v = v;
            max_i = i;
        }
    }
    (min_v, min_i, max_v, max_i)
}

/// Result of splitting a closed wrap-around airfoil contour at its stagnation point
/// (`spanwise_mirror_split`, native `0x41a821`).
#[derive(Debug, Clone)]
pub struct StagnationSplit {
    /// Stagnation pivot index in the original `[0..N)` wrap-around array.
    pub pivot: usize,
    /// Side 1 (`0..=pivot` reversed: stagnation -> backward TE).
    pub side1_x: Vec<f64>,
    pub side1_y: Vec<f64>,
    pub side1_cp: Vec<f64>,
    /// Side 2 (`pivot..N` forward: stagnation -> forward TE).
    pub side2_x: Vec<f64>,
    pub side2_y: Vec<f64>,
    pub side2_cp: Vec<f64>,
}

/// Split a closed airfoil wrap-around contour (ordered `backward_TE -> LE -> forward_TE`)
/// at the leading-edge stagnation point (`Cp_max` in middle 50% of stations, `0x41a821`).
pub fn spanwise_mirror_split(xs: &[f64], ys: &[f64], cps: &[f64]) -> StagnationSplit {
    let n = xs.len();
    if n < 4 {
        return StagnationSplit {
            pivot: n / 2,
            side1_x: xs.to_vec(),
            side1_y: ys.to_vec(),
            side1_cp: cps.to_vec(),
            side2_x: Vec::new(),
            side2_y: Vec::new(),
            side2_cp: Vec::new(),
        };
    }

    // Search middle 50% (`[n/4 .. 3*n/4]`) for maximum Cp (stagnation point, 0x41a821)
    let lo = n / 4;
    let hi = (3 * n / 4).max(lo + 1).min(n);
    let (_, _, _, rel_max) = minmax_index_scan(&cps[lo..hi]);
    let pivot = (lo + rel_max).clamp(1, n - 2);

    // Find geometric leading edge `x_min` index
    let (_, x_min_idx, _, _) = minmax_index_scan(xs);

    // Side 1: reversed from `pivot` down to `0` (stagnation -> backward TE)
    let n1 = pivot + 1;
    let mut s1_x = Vec::with_capacity(n1);
    let mut s1_y = Vec::with_capacity(n1);
    let mut s1_cp = Vec::with_capacity(n1);
    for k in (0..=pivot).rev() {
        let mut x = xs[k];
        if k > x_min_idx {
            x = -x;
        }
        s1_x.push(x);
        s1_y.push(ys[k]);
        s1_cp.push(cps[k]);
    }

    // Side 2: forward from `pivot` up to `n - 1` (stagnation -> forward TE)
    let n2 = n - pivot;
    let mut s2_x = Vec::with_capacity(n2);
    let mut s2_y = Vec::with_capacity(n2);
    let mut s2_cp = Vec::with_capacity(n2);
    for k in pivot..n {
        let mut x = xs[k];
        if k < x_min_idx {
            x = -x;
        }
        s2_x.push(x);
        s2_y.push(ys[k]);
        s2_cp.push(cps[k]);
    }

    StagnationSplit {
        pivot,
        side1_x: s1_x,
        side1_y: s1_y,
        side1_cp: s1_cp,
        side2_x: s2_x,
        side2_y: s2_y,
        side2_cp: s2_cp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_simpson_integrates_cubic_exactly() {
        let val = adaptive_simpson(|x| x.powi(3) + 2.0 * x * x - x + 1.0, 0.0, 2.0, 1e-10, 10);
        // Integral of x^3 + 2x^2 - x + 1 on [0, 2] = 4 + 16/3 - 2 + 2 = 28/3
        assert!((val - 28.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn parabolic_derivative_recovers_quadratic_exact() {
        let s = [0.0, 0.1, 0.35, 0.7, 1.0];
        let f: Vec<f64> = s.iter().map(|&x| 3.0 * x * x - 2.0 * x + 1.0).collect();
        let df = parabolic_derivative(&s, &f);
        for (&x, &d) in s.iter().zip(&df) {
            assert!((d - (6.0 * x - 2.0)).abs() < 1e-11);
        }
    }

    #[test]
    fn bisection_finds_sqrt_two() {
        let r = bisection_root(|x| x * x, 1.0, 2.0, 2.0, 1e-11, 80);
        assert!((r - 2.0_f64.sqrt()).abs() < 1e-10);
    }
}
