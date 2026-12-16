//! Dense linear algebra utilities and full-pivot Gauss-Jordan matrix inversion.
//!
//! Reconstructs `invert_full_pivot` (native `FUN_004122f1`, `0x4122f1..0x4127d8`)
//! using clean row-major Rust `Vec<f64>` storage.

use std::fmt;

/// A dense row-major `rows x cols` double-precision matrix.
#[derive(Debug, Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    /// Allocate a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Create an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn add_assign(&mut self, r: usize, c: usize, delta: f64) {
        self.data[r * self.cols + c] += delta;
    }

    /// Matrix-vector product `y = self * x`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), self.cols);
        let mut y = vec![0.0; self.rows];
        for (r, slot) in y.iter_mut().enumerate() {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0;
            for (c, &xv) in x.iter().enumerate() {
                acc += row[c] * xv;
            }
            *slot = acc;
        }
        y
    }

    /// Extract a contiguous submatrix `self[r0..r0+nr, c0..c0+nc]`.
    pub fn submatrix(&self, r0: usize, nr: usize, c0: usize, nc: usize) -> Self {
        let mut out = Self::zeros(nr, nc);
        for r in 0..nr {
            let src = &self.data[(r0 + r) * self.cols + c0..(r0 + r) * self.cols + c0 + nc];
            out.data[r * nc..(r + 1) * nc].copy_from_slice(src);
        }
        out
    }
}

/// Error returned when a linear system or matrix inversion encounters a singular pivot.
#[derive(Debug, Clone)]
pub struct SingularMatrixError {
    pub step: usize,
    pub max_pivot: f64,
}

impl fmt::Display for SingularMatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "singular matrix at elimination step {} (max pivot = {:.3e})",
            self.step, self.max_pivot
        )
    }
}

impl std::error::Error for SingularMatrixError {}

/// In-place Gauss-Jordan matrix inversion with complete (row + column) pivoting.
///
/// Mirrors `invert_full_pivot` (native `FUN_004122f1`, `0x4122f1..0x4127d8`),
/// which Pansym98 uses both to invert the diagonal strip AIC blocks `A_II`
/// during assembly and to invert the bordered Gram matrix during minimal-residual
/// acceleration in `combine_unit_flow_solutions` (`0x40f664`).
///
/// Replaces `a` with `a^{-1}` and returns `Ok(())`, or `Err(SingularMatrixError)`
/// if the maximum remaining pivot magnitude is zero (or `< 1e-30`).
pub fn invert_full_pivot(a: &mut Matrix) -> Result<(), SingularMatrixError> {
    assert_eq!(a.rows, a.cols, "invert_full_pivot requires a square matrix");
    let n = a.rows;
    if n == 0 {
        return Ok(());
    }

    let mut row_piv = vec![0usize; n];
    let mut col_piv = vec![0usize; n];

    for k in 0..n {
        // 1. Full pivot search over the trailing submatrix [k..n, k..n]
        let mut max_abs = 0.0_f64;
        let mut piv_r = k;
        let mut piv_c = k;
        for r in k..n {
            let row_off = r * n;
            for c in k..n {
                let v = a.data[row_off + c].abs();
                if v > max_abs {
                    max_abs = v;
                    piv_r = r;
                    piv_c = c;
                }
            }
        }
        if max_abs < 1.0e-30 || !max_abs.is_finite() {
            return Err(SingularMatrixError {
                step: k,
                max_pivot: max_abs,
            });
        }
        row_piv[k] = piv_r;
        col_piv[k] = piv_c;

        // 2. Swap pivot row `piv_r` into row `k`
        if piv_r != k {
            for c in 0..n {
                a.data.swap(k * n + c, piv_r * n + c);
            }
        }
        // 3. Swap pivot column `piv_c` into column `k`
        if piv_c != k {
            for r in 0..n {
                a.data.swap(r * n + k, r * n + piv_c);
            }
        }

        // 4. Gauss-Jordan elimination on column `k` and row `k`
        let piv = a.data[k * n + k];
        let inv_piv = 1.0 / piv;

        // Scale column `k` (excluding diagonal) by `-1 / piv`
        for r in 0..n {
            if r != k {
                a.data[r * n + k] *= -inv_piv;
            }
        }

        // Rank-1 update of all entries `(r != k, c != k)`
        for r in 0..n {
            if r == k {
                continue;
            }
            let factor = a.data[r * n + k];
            if factor == 0.0 {
                continue;
            }
            let r_off = r * n;
            let k_off = k * n;
            for c in 0..n {
                if c != k {
                    a.data[r_off + c] += factor * a.data[k_off + c];
                }
            }
        }

        // Scale row `k` (excluding diagonal) by `+1 / piv`
        for c in 0..n {
            if c != k {
                a.data[k * n + c] *= inv_piv;
            }
        }
        a.data[k * n + k] = inv_piv;
    }

    // 5. Undo row/column permutations in reverse order:
    //    - row swaps made on A correspond to column swaps on A^{-1}
    //    - column swaps made on A correspond to row swaps on A^{-1}
    for k in (0..n).rev() {
        let piv_c = col_piv[k];
        if piv_c != k {
            for c in 0..n {
                a.data.swap(k * n + c, piv_c * n + c);
            }
        }
        let piv_r = row_piv[k];
        if piv_r != k {
            for r in 0..n {
                a.data.swap(r * n + k, r * n + piv_r);
            }
        }
    }

    Ok(())
}

/// Solve a dense square linear system `A x = b` via LU factorization with
/// partial pivoting (fallback / direct verification solver).
pub fn solve_linear_system(a: &Matrix, b: &[f64]) -> Result<Vec<f64>, SingularMatrixError> {
    assert_eq!(a.rows, a.cols);
    let n = a.rows;
    assert_eq!(b.len(), n);
    let mut lu = a.data.clone();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let mut piv_r = k;
        let mut max_abs = lu[k * n + k].abs();
        for r in (k + 1)..n {
            let v = lu[r * n + k].abs();
            if v > max_abs {
                max_abs = v;
                piv_r = r;
            }
        }
        if max_abs < 1.0e-30 || !max_abs.is_finite() {
            return Err(SingularMatrixError {
                step: k,
                max_pivot: max_abs,
            });
        }
        if piv_r != k {
            for c in k..n {
                lu.swap(k * n + c, piv_r * n + c);
            }
            rhs.swap(k, piv_r);
        }
        let diag = lu[k * n + k];
        for r in (k + 1)..n {
            let factor = lu[r * n + k] / diag;
            lu[r * n + k] = factor;
            let r_off = r * n;
            let k_off = k * n;
            for c in (k + 1)..n {
                lu[r_off + c] -= factor * lu[k_off + c];
            }
            rhs[r] -= factor * rhs[k];
        }
    }

    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        let r_off = r * n;
        for c in (r + 1)..n {
            s -= lu[r_off + c] * x[c];
        }
        x[r] = s / lu[r_off + r];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_full_pivot_matches_identity() {
        let n = 5;
        let mut a = Matrix::zeros(n, n);
        let vals = [
            0.0, 2.0, 1.0, -1.0, 3.0,
            4.0, -1.0, 2.0, 0.5, -2.0,
            -3.0, 1.5, 0.0, 2.0, 1.0,
            1.0, 0.0, -2.5, 3.0, -0.5,
            2.0, -3.0, 1.0, -1.5, 4.0,
        ];
        a.data.copy_from_slice(&vals);
        let mut inv = a.clone();
        invert_full_pivot(&mut inv).expect("matrix should be invertible");

        let mut max_err = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                let mut dot = 0.0;
                for k in 0..n {
                    dot += a.get(r, k) * inv.get(k, c);
                }
                let expected = if r == c { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - expected).abs());
            }
        }
        assert!(max_err < 1.0e-13, "max |A*A^-1 - I| = {max_err:.3e}");
    }

    #[test]
    fn solve_linear_system_exact() {
        let mut a = Matrix::zeros(3, 3);
        a.data.copy_from_slice(&[3.0, 2.0, -1.0, 2.0, -2.0, 4.0, -1.0, 0.5, -1.0]);
        let b = [1.0, -2.0, 0.0];
        let x = solve_linear_system(&a, &b).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-13);
        assert!((x[1] + 2.0).abs() < 1e-13);
        assert!((x[2] + 2.0).abs() < 1e-13);
    }
}
