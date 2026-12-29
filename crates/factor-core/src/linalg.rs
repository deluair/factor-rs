//! Pure-std dense linear algebra, compensated summation, and symmetric
//! eigenvalue solvers (Cyclic Jacobi and Thick-Restart Symmetric Lanczos).
//!
//! All matrices use contiguous row-major `Vec<f64>` storage. Every operation
//! validates dimensions and finiteness and returns `Result<T, FactorError>`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::error::{FactorError, Result};
use crate::rng::Rng;

/// Global worker thread count override (`0` means automatic via `std::thread::available_parallelism`).
static CONFIGURED_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Return hardware concurrency reported by `std::thread::available_parallelism()`.
pub fn available_parallelism_count() -> usize {
    thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// Configure the maximum number of worker threads spawned by `std::thread::scope`
/// across `factor-core` (`None` restores automatic `std::thread::available_parallelism()`).
pub fn set_num_threads(threads: Option<usize>) -> Result<()> {
    match threads {
        Some(0) => Err(FactorError::invalid_parameter(
            "threads",
            "0",
            "thread count must be at least 1",
        )),
        Some(n) => {
            CONFIGURED_THREADS.store(n, Ordering::Relaxed);
            Ok(())
        }
        None => {
            CONFIGURED_THREADS.store(0, Ordering::Relaxed);
            Ok(())
        }
    }
}

/// Return the currently active maximum worker thread count.
pub fn current_num_threads() -> usize {
    let configured = CONFIGURED_THREADS.load(Ordering::Relaxed);
    if configured > 0 {
        configured
    } else {
        available_parallelism_count()
    }
}

/// Execute closure `f` under a temporary worker-thread limit, restoring the
/// previous thread configuration even if `f` returns an error.
pub fn with_num_threads<T, F>(threads: Option<usize>, f: F) -> Result<T>
where
    F: FnOnce() -> Result<T>,
{
    struct ThreadGuard(usize);
    impl Drop for ThreadGuard {
        fn drop(&mut self) {
            CONFIGURED_THREADS.store(self.0, Ordering::Relaxed);
        }
    }

    if let Some(0) = threads {
        return Err(FactorError::invalid_parameter(
            "threads",
            "0",
            "thread count must be at least 1",
        ));
    }
    let prev = CONFIGURED_THREADS.load(Ordering::Relaxed);
    let _guard = ThreadGuard(prev);
    CONFIGURED_THREADS.store(threads.unwrap_or(0), Ordering::Relaxed);
    f()
}

/// Contiguous row-major dense `f64` matrix of shape `(rows, cols)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Construct a zero-filled matrix of shape `(rows, cols)`.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Construct an $n \times n$ identity matrix $I_n$.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Construct a matrix from a flat row-major vector, verifying length and finiteness.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            FactorError::invalid_parameter(
                "shape",
                format!("{rows}x{cols}"),
                "matrix element count overflows usize",
            )
        })?;
        if data.len() != expected {
            return Err(FactorError::dimension_mismatch(
                "Matrix::from_vec",
                format!("{expected} elements ({rows}x{cols})"),
                format!("{} elements", data.len()),
            ));
        }
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                let r = idx.checked_div(cols).unwrap_or(0);
                let c = idx.checked_rem(cols).unwrap_or(idx);
                return Err(FactorError::non_finite("Matrix::from_vec", r, c, v));
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Construct a column matrix of shape `(values.len(), 1)`.
    pub fn from_col_vec(values: Vec<f64>) -> Result<Self> {
        let n = values.len();
        Self::from_vec(n, 1, values)
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Matrix shape `(nrows, ncols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Read-only view of the underlying row-major buffer.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable view of the underlying row-major buffer.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Read-only slice for row `i`.
    pub fn row(&self, i: usize) -> Result<&[f64]> {
        if i >= self.rows {
            return Err(FactorError::dimension_mismatch(
                "Matrix::row",
                format!("row < {}", self.rows),
                format!("row {i}"),
            ));
        }
        let start = i * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Checked element accessor `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(FactorError::dimension_mismatch(
                "Matrix::get",
                format!("index in (0..{}, 0..{})", self.rows, self.cols),
                format!("({row}, {col})"),
            ));
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Checked element mutator `(row, col)` enforcing finiteness.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(FactorError::dimension_mismatch(
                "Matrix::set",
                format!("index in (0..{}, 0..{})", self.rows, self.cols),
                format!("({row}, {col})"),
            ));
        }
        if !value.is_finite() {
            return Err(FactorError::non_finite("Matrix::set", row, col, value));
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Extract column `j` as a newly allocated `Vec<f64>`.
    pub fn col(&self, j: usize) -> Result<Vec<f64>> {
        if j >= self.cols {
            return Err(FactorError::dimension_mismatch(
                "Matrix::col",
                format!("col < {}", self.cols),
                format!("col {j}"),
            ));
        }
        let mut out = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            out.push(self.data[i * self.cols + j]);
        }
        Ok(out)
    }

    /// Return the transpose $A' \in \mathbb{R}^{\text{cols} \times \text{rows}}$.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            let row_off = i * self.cols;
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[row_off + j];
            }
        }
        out
    }

    /// Compute the Frobenius norm $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$ via
    /// 4x unrolled pairwise accumulation with overflow/underflow-safe scaling.
    pub fn frobenius_norm(&self) -> f64 {
        vec_norm_scaled(&self.data)
    }

    /// Compute the infinity norm $\|A\|_\infty = \max_i \sum_j |A_{ij}|$.
    pub fn inf_norm(&self) -> f64 {
        let mut max_sum = 0.0_f64;
        for i in 0..self.rows {
            let start = i * self.cols;
            let mut sum = 0.0;
            for j in 0..self.cols {
                sum += self.data[start + j].abs();
            }
            if sum > max_sum {
                max_sum = sum;
            }
        }
        max_sum
    }

    /// Compute the elementwise maximum absolute difference $\|A - B\|_\infty$.
    pub fn max_abs_diff(&self, other: &Matrix) -> Result<f64> {
        if self.shape() != other.shape() {
            return Err(FactorError::dimension_mismatch(
                "Matrix::max_abs_diff",
                format!("{}x{}", self.rows, self.cols),
                format!("{}x{}", other.rows, other.cols),
            ));
        }
        let mut max_d = 0.0_f64;
        for (idx, (&a, &b)) in self.data.iter().zip(other.data.iter()).enumerate() {
            let d = (a - b).abs();
            if !d.is_finite() {
                let r = idx.checked_div(self.cols).unwrap_or(0);
                let c = idx.checked_rem(self.cols).unwrap_or(idx);
                return Err(FactorError::non_finite("Matrix::max_abs_diff", r, c, d));
            }
            if d > max_d {
                max_d = d;
            }
        }
        Ok(max_d)
    }

    /// Elementwise matrix addition $A + B$.
    pub fn add(&self, other: &Matrix) -> Result<Matrix> {
        if self.shape() != other.shape() {
            return Err(FactorError::dimension_mismatch(
                "Matrix::add",
                format!("{}x{}", self.rows, self.cols),
                format!("{}x{}", other.rows, other.cols),
            ));
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }

    /// Elementwise matrix subtraction $A - B$.
    pub fn sub(&self, other: &Matrix) -> Result<Matrix> {
        if self.shape() != other.shape() {
            return Err(FactorError::dimension_mismatch(
                "Matrix::sub",
                format!("{}x{}", self.rows, self.cols),
                format!("{}x{}", other.rows, other.cols),
            ));
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }

    /// Scalar multiplication $c A$.
    pub fn scale(&self, factor: f64) -> Result<Matrix> {
        if !factor.is_finite() {
            return Err(FactorError::non_finite("Matrix::scale", 0, 0, factor));
        }
        let data = self.data.iter().map(|&x| x * factor).collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }

    /// Matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.cols != x.len() {
            return Err(FactorError::dimension_mismatch(
                "Matrix::matvec",
                format!("vector of length {}", self.cols),
                format!("length {}", x.len()),
            ));
        }
        let mut out = vec![0.0; self.rows];
        for (i, out_i) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            *out_i = dot_unrolled4(row, x);
        }
        Ok(out)
    }

    /// Validate that every entry of the matrix is finite.
    pub fn validate_finite(&self, context: &str) -> Result<()> {
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                let r = idx.checked_div(self.cols).unwrap_or(0);
                let c = idx.checked_rem(self.cols).unwrap_or(idx);
                return Err(FactorError::non_finite(context, r, c, v));
            }
        }
        Ok(())
    }
}

/// Neumaier (1974) improved Kahan-Babuška compensated summation.
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Internal compensated inner product for equal-length slices.
#[inline]
pub(crate) fn neumaier_dot(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let p = a * b;
        let t = sum + p;
        if sum.abs() >= p.abs() {
            comp += (sum - t) + p;
        } else {
            comp += (p - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// 4x unrolled inner product enabling LLVM auto-vectorization on AVX2 and NEON
/// while maintaining pairwise-reduced FP64 rounding error.
#[inline]
pub(crate) fn dot_unrolled4(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let n4 = (n / 4) * 4;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    for (xc, yc) in x[..n4].chunks_exact(4).zip(y[..n4].chunks_exact(4)) {
        s0 += xc[0] * yc[0];
        s1 += xc[1] * yc[1];
        s2 += xc[2] * yc[2];
        s3 += xc[3] * yc[3];
    }

    let mut tail = 0.0_f64;
    for i in n4..n {
        tail += x[i] * y[i];
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// 4x unrolled sum of squares $\sum_i x_i^2$ for auto-vectorized norms and RSS/TSS.
#[inline]
pub(crate) fn sum_sq_unrolled4(x: &[f64]) -> f64 {
    let n = x.len();
    let n4 = (n / 4) * 4;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    for xc in x[..n4].chunks_exact(4) {
        s0 += xc[0] * xc[0];
        s1 += xc[1] * xc[1];
        s2 += xc[2] * xc[2];
        s3 += xc[3] * xc[3];
    }

    let mut tail = 0.0_f64;
    for &v in &x[n4..] {
        tail += v * v;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// Overflow- and underflow-safe Euclidean norm $\|x\|_2$ with a zero-overhead
/// fast path for normal-scale IEEE-754 numbers.
#[inline]
pub(crate) fn vec_norm_scaled(x: &[f64]) -> f64 {
    let ss = sum_sq_unrolled4(x);
    if ss.is_finite() && ss >= 1e-280 {
        return ss.sqrt();
    }
    let mut max_abs = 0.0_f64;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv = 1.0 / max_abs;
    let mut scaled_ss = 0.0_f64;
    for &v in x {
        let s = v * inv;
        scaled_ss += s * s;
    }
    max_abs * scaled_ss.sqrt()
}

/// 4x unrolled vector update $y \leftarrow y + \alpha x$ for auto-vectorized AXPY loops.
#[inline]
pub(crate) fn axpy_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    if alpha == 0.0 {
        return;
    }
    let n = y.len().min(x.len());
    let n4 = (n / 4) * 4;
    for (yc, xc) in y[..n4].chunks_exact_mut(4).zip(x[..n4].chunks_exact(4)) {
        yc[0] += alpha * xc[0];
        yc[1] += alpha * xc[1];
        yc[2] += alpha * xc[2];
        yc[3] += alpha * xc[3];
    }
    for i in n4..n {
        y[i] += alpha * x[i];
    }
}

/// 4x unrolled Rutishauser Givens rotation on two equal-length slices.
#[inline]
fn givens_rot_unrolled4(xp: &mut [f64], xq: &mut [f64], s: f64, rho: f64) {
    let n = xp.len().min(xq.len());
    let n4 = (n / 4) * 4;
    for (pc, qc) in xp[..n4]
        .chunks_exact_mut(4)
        .zip(xq[..n4].chunks_exact_mut(4))
    {
        let a0 = pc[0];
        let b0 = qc[0];
        let a1 = pc[1];
        let b1 = qc[1];
        let a2 = pc[2];
        let b2 = qc[2];
        let a3 = pc[3];
        let b3 = qc[3];
        pc[0] = a0 - s * (b0 + rho * a0);
        qc[0] = b0 + s * (a0 - rho * b0);
        pc[1] = a1 - s * (b1 + rho * a1);
        qc[1] = b1 + s * (a1 - rho * b1);
        pc[2] = a2 - s * (b2 + rho * a2);
        qc[2] = b2 + s * (a2 - rho * b2);
        pc[3] = a3 - s * (b3 + rho * a3);
        qc[3] = b3 + s * (a3 - rho * b3);
    }
    for i in n4..n {
        let akp = xp[i];
        let akq = xq[i];
        xp[i] = akp - s * (akq + rho * akp);
        xq[i] = akq + s * (akp - rho * akq);
    }
}

/// Numerically stable $\operatorname{log-sum-exp}(x) = m + \ln \sum_i e^{x_i - m}$.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(FactorError::insufficient_observations(1, 0, "log_sum_exp"));
    }
    let mut max_v = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(FactorError::non_finite("log_sum_exp", 0, idx, v));
        }
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0;
    let mut comp = 0.0;
    for &v in values {
        let e = (v - max_v).exp();
        let t = sum + e;
        if sum.abs() >= e.abs() {
            comp += (sum - t) + e;
        } else {
            comp += (e - t) + sum;
        }
        sum = t;
    }
    Ok(max_v + (sum + comp).ln())
}

/// Welford (1962) single-pass online mean and variance accumulator.
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    /// Create an empty Welford accumulator.
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Incorporate one finite observation.
    pub fn update(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(FactorError::non_finite(
                "WelfordStats::update",
                0,
                self.count,
                value,
            ));
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        Ok(())
    }

    /// Number of observations accumulated.
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Sample mean, or error if empty.
    pub fn mean(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(FactorError::insufficient_observations(
                1,
                0,
                "WelfordStats::mean",
            ));
        }
        Ok(self.mean)
    }

    /// Population (MLE, denominator $n$) variance.
    pub fn variance_mle(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(FactorError::insufficient_observations(
                1,
                0,
                "WelfordStats::variance_mle",
            ));
        }
        Ok(self.m2 / (self.count as f64))
    }

    /// Unbiased sample variance (denominator $n - 1$).
    pub fn variance_unbiased(&self) -> Result<f64> {
        if self.count < 2 {
            return Err(FactorError::insufficient_observations(
                2,
                self.count,
                "WelfordStats::variance_unbiased",
            ));
        }
        Ok(self.m2 / ((self.count - 1) as f64))
    }
}

/// Algorithm selector for symmetric eigenvalue problems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EigenSolverMethod {
    /// Automatic dispatch: Cyclic Jacobi for small/moderate $n$ or large $K$,
    /// Thick-Restart Symmetric Lanczos with full reorthogonalization for large $n$ and small $K$.
    Auto,
    /// Exact Cyclic Jacobi sweeps over the full symmetric matrix.
    CyclicJacobi,
    /// Thick-Restart Symmetric Lanczos with Kahan-Parlett double reorthogonalization.
    SymmetricLanczos,
}

/// Configuration for symmetric eigensolvers.
#[derive(Debug, Clone, Copy)]
pub struct EigenConfig {
    /// Convergence tolerance on off-diagonal Frobenius norm (Jacobi) or Ritz residual (Lanczos).
    pub tol: f64,
    /// Maximum sweeps (Jacobi) or restart cycles (Lanczos).
    pub max_iter: usize,
    /// Optional Krylov subspace dimension for Lanczos (`None` uses adaptive sizing).
    pub lanczos_subspace: Option<usize>,
    /// Deterministic PRNG seed for Lanczos initial vector.
    pub seed: u64,
    /// Enable multi-core `std::thread::scope` matvec/matmul when matrix size warrants it.
    pub parallel: bool,
}

impl Default for EigenConfig {
    fn default() -> Self {
        Self {
            tol: 1e-13,
            max_iter: 100,
            lanczos_subspace: None,
            seed: 0x5EED_CAFE_1234_5678,
            parallel: true,
        }
    }
}

/// Result of a symmetric eigendecomposition $A = Q \operatorname{diag}(\lambda) Q'$.
#[derive(Debug, Clone)]
pub struct EigenDecomposition {
    /// Eigenvalues sorted in descending order $\lambda_1 \ge \dots \ge \lambda_k$.
    pub eigenvalues: Vec<f64>,
    /// Orthonormal eigenvector matrix $Q \in \mathbb{R}^{n \times k}$ (columns are eigenvectors,
    /// deterministically sign-normalized).
    pub eigenvectors: Matrix,
    /// Iterations (Jacobi sweeps or Lanczos restarts) executed.
    pub iterations: usize,
    /// Final achieved residual norm.
    pub residual: f64,
}

/// Thin singular value decomposition $A = U \operatorname{diag}(\sigma) V'$.
#[derive(Debug, Clone)]
pub struct SvdDecomposition {
    /// Left singular vectors $U \in \mathbb{R}^{m \times r}$.
    pub u: Matrix,
    /// Singular values sorted descending $\sigma_1 \ge \dots \ge \sigma_r \ge 0$.
    pub singular_values: Vec<f64>,
    /// Right singular vectors $V \in \mathbb{R}^{n \times r}$ (columns are right singular vectors).
    pub v: Matrix,
}

/// Cholesky lower-triangular factor $L$ satisfying $A = L L'$.
#[derive(Debug, Clone)]
pub struct CholeskyFactor {
    /// Lower-triangular matrix $L \in \mathbb{R}^{n \times n}$.
    pub lower: Matrix,
}

/// LU factorization with partial pivoting satisfying $P A = L U$.
#[derive(Debug, Clone)]
pub struct LuFactor {
    /// Combined packed $L$ (unit diagonal implicit) and $U$ (upper triangular).
    pub lu: Matrix,
    /// Row permutation indices $P$.
    pub pivots: Vec<usize>,
    /// Parity of row swaps (`+1` or `-1`) for determinant sign.
    pub parity: i8,
}

/// Thin Householder QR decomposition $A = Q R$.
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Orthonormal factor $Q \in \mathbb{R}^{m \times n}$ ($Q'Q = I_n$).
    pub q: Matrix,
    /// Upper triangular factor $R \in \mathbb{R}^{n \times n}$.
    pub r: Matrix,
}

/// Ordinary least squares solution for $Y = X B + E$.
#[derive(Debug, Clone)]
pub struct OlsResult {
    /// Coefficient matrix $\hat{B} \in \mathbb{R}^{p \times m}$.
    pub coefficients: Matrix,
    /// Residual matrix $\hat{E} = Y - X \hat{B} \in \mathbb{R}^{n \times m}$.
    pub residuals: Matrix,
    /// Numerical rank determined during QR/SVD solve.
    pub rank: usize,
}

/// Compensated inner product $x' y$.
pub fn dot_product(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err(FactorError::dimension_mismatch(
            "dot_product",
            format!("length {}", x.len()),
            format!("length {}", y.len()),
        ));
    }
    Ok(neumaier_dot(x, y))
}

/// Return number of worker threads to use for parallel linear algebra.
#[inline]
pub(crate) fn worker_count() -> usize {
    current_num_threads()
}

/// Overflow-safe $\sqrt{x^2 + 1}$ with a zero-overhead fast path for normal IEEE-754 inputs.
#[inline]
fn hypot_one(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 1e150 {
        (ax * ax + 1.0).sqrt()
    } else {
        ax.hypot(1.0)
    }
}

/// Minimum FLOPs before spawning `std::thread::scope` workers for dense kernels.
const PARALLEL_FLOP_THRESHOLD: usize = 16_000_000;

/// Compute load-balanced row partition boundaries `0 = r_0 < r_1 < ... < r_P = n`
/// aligned to `align`-row tiles so each chunk performs ~equal upper-triangle work
/// with zero false sharing across threads.
fn balanced_upper_triangle_splits_aligned(n: usize, n_threads: usize, align: usize) -> Vec<usize> {
    let a = align.max(1);
    let n_blocks = n.div_ceil(a);
    let p = n_threads.min(n_blocks).max(1);
    let mut splits = Vec::with_capacity(p + 1);
    splits.push(0);
    let nbf = n_blocks as f64;
    for t in 1..p {
        let rem_frac = (1.0 - (t as f64) / (p as f64)).max(0.0);
        let raw = (nbf * (1.0 - rem_frac.sqrt())).round() as usize;
        let prev_blk = splits[t - 1] / a;
        let max_blk = n_blocks.saturating_sub(p - t);
        let blk = raw.clamp(prev_blk + 1, max_blk.max(prev_blk + 1));
        splits.push((blk * a).min(n));
    }
    splits.push(n);
    splits
}

/// Zero-padded 4-column panel packing for a `p_len x n` slice of row-major `a_data`
/// starting at row `p0`. Output layout: `panels[b * p_len * 4 + t * 4 + c]`.
#[inline]
fn pack_cols_4(a_data: &[f64], p0: usize, p_len: usize, n: usize, dst: &mut [f64]) {
    let n_blk = n.div_ceil(4);
    let n_full = n / 4;
    for b in 0..n_full {
        let col = b * 4;
        let panel = &mut dst[b * p_len * 4..(b + 1) * p_len * 4];
        for t in 0..p_len {
            let src = &a_data[(p0 + t) * n + col..(p0 + t) * n + col + 4];
            panel[t * 4..t * 4 + 4].copy_from_slice(src);
        }
    }
    if n_full < n_blk {
        let col = n_full * 4;
        let rem = n - col;
        let panel = &mut dst[n_full * p_len * 4..n_blk * p_len * 4];
        for t in 0..p_len {
            let src = &a_data[(p0 + t) * n + col..(p0 + t) * n + n];
            let p_row = &mut panel[t * 4..t * 4 + 4];
            p_row[..rem].copy_from_slice(src);
            p_row[rem..].fill(0.0);
        }
    }
}

/// 4x4 register-tiled micro-kernel accumulating `pa` (`p_len x 4`) transposed times
/// `pb` (`p_len x 4`) into `c_tile = [[f64; 4]; 4]`.
#[inline]
fn kernel_panel_4x4(pa: &[f64], pb: &[f64]) -> [[f64; 4]; 4] {
    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c02 = 0.0_f64;
    let mut c03 = 0.0_f64;
    let mut c10 = 0.0_f64;
    let mut c11 = 0.0_f64;
    let mut c12 = 0.0_f64;
    let mut c13 = 0.0_f64;
    let mut c20 = 0.0_f64;
    let mut c21 = 0.0_f64;
    let mut c22 = 0.0_f64;
    let mut c23 = 0.0_f64;
    let mut c30 = 0.0_f64;
    let mut c31 = 0.0_f64;
    let mut c32 = 0.0_f64;
    let mut c33 = 0.0_f64;

    for (ac, bc) in pa.chunks_exact(4).zip(pb.chunks_exact(4)) {
        let a0 = ac[0];
        let a1 = ac[1];
        let a2 = ac[2];
        let a3 = ac[3];
        let b0 = bc[0];
        let b1 = bc[1];
        let b2 = bc[2];
        let b3 = bc[3];
        c00 += a0 * b0;
        c01 += a0 * b1;
        c02 += a0 * b2;
        c03 += a0 * b3;
        c10 += a1 * b0;
        c11 += a1 * b1;
        c12 += a1 * b2;
        c13 += a1 * b3;
        c20 += a2 * b0;
        c21 += a2 * b1;
        c22 += a2 * b2;
        c23 += a2 * b3;
        c30 += a3 * b0;
        c31 += a3 * b1;
        c32 += a3 * b2;
        c33 += a3 * b3;
    }

    [
        [c00, c01, c02, c03],
        [c10, c11, c12, c13],
        [c20, c21, c22, c23],
        [c30, c31, c32, c33],
    ]
}

/// Write a 4x4 accumulator tile into the upper-triangle chunk `g_chunk`, clipping cleanly
/// to `[0..chunk_rows, 0..n]`.
#[inline]
fn store_panel_tile_upper(
    g_chunk: &mut [f64],
    local_i: usize,
    bi: usize,
    bj: usize,
    chunk_rows: usize,
    n: usize,
    c: &[[f64; 4]; 4],
) {
    let r_lim = 4.min(chunk_rows - local_i);
    let c_lim = 4.min(n - bj);
    if r_lim == 4 && c_lim == 4 {
        for (r, cr) in c.iter().enumerate() {
            let off = (local_i + r) * n + bj;
            g_chunk[off] += cr[0];
            g_chunk[off + 1] += cr[1];
            g_chunk[off + 2] += cr[2];
            g_chunk[off + 3] += cr[3];
        }
    } else {
        for (r, cr) in c.iter().enumerate().take(r_lim) {
            let row_i = bi + r;
            let off = (local_i + r) * n + bj;
            for (s, &val) in cr.iter().enumerate().take(c_lim) {
                if bj + s >= row_i {
                    g_chunk[off + s] += val;
                }
            }
        }
    }
}

/// Compute upper-triangle rows `[r_start, r_start + chunk_rows)` of `G = A' A` from a
/// pre-packed panel slice `panels` for one `KC` block of length `p_len`.
#[inline]
fn gram_ata_panels_chunk(
    panels: &[f64],
    p_len: usize,
    n: usize,
    n_blk: usize,
    r_start: usize,
    chunk_rows: usize,
    g_chunk: &mut [f64],
) {
    let bi_b_start = r_start / 4;
    let bi_b_end = (r_start + chunk_rows).div_ceil(4);
    let stride = p_len * 4;
    for bi_b in bi_b_start..bi_b_end {
        let bi = bi_b * 4;
        let local_i = bi - r_start;
        let pa = &panels[bi_b * stride..(bi_b + 1) * stride];
        for bj_b in bi_b..n_blk {
            let bj = bj_b * 4;
            let pb = &panels[bj_b * stride..(bj_b + 1) * stride];
            let tile = kernel_panel_4x4(pa, pb);
            store_panel_tile_upper(g_chunk, local_i, bi, bj, chunk_rows, n, &tile);
        }
    }
}

/// Pack 4-row tiles of `a_data[row_start..row_start+row_count, p0..p0+p_len]` into
/// `pa_dst[bi_b * p_len * 4 + t * 4 + r]` (zero-padded for tail rows).
#[inline]
fn pack_rows_4(
    a_data: &[f64],
    row_start: usize,
    row_count: usize,
    k: usize,
    p0: usize,
    p_len: usize,
    pa_dst: &mut [f64],
) {
    let m_blk = row_count.div_ceil(4);
    let m_full = row_count / 4;
    for b in 0..m_full {
        let i = row_start + b * 4;
        let panel = &mut pa_dst[b * p_len * 4..(b + 1) * p_len * 4];
        let r0 = &a_data[i * k + p0..i * k + p0 + p_len];
        let r1 = &a_data[(i + 1) * k + p0..(i + 1) * k + p0 + p_len];
        let r2 = &a_data[(i + 2) * k + p0..(i + 2) * k + p0 + p_len];
        let r3 = &a_data[(i + 3) * k + p0..(i + 3) * k + p0 + p_len];
        for t in 0..p_len {
            let off = t * 4;
            panel[off] = r0[t];
            panel[off + 1] = r1[t];
            panel[off + 2] = r2[t];
            panel[off + 3] = r3[t];
        }
    }
    if m_full < m_blk {
        let i = row_start + m_full * 4;
        let rem = row_count - m_full * 4;
        let panel = &mut pa_dst[m_full * p_len * 4..m_blk * p_len * 4];
        for t in 0..p_len {
            let off = t * 4;
            for r in 0..rem {
                panel[off + r] = a_data[(i + r) * k + p0 + t];
            }
            panel[off + rem..off + 4].fill(0.0);
        }
    }
}

/// Cache-blocked 4x4 packed-panel GEMM kernel accumulating
/// `c_chunk[0..row_count, 0..n] = a_data[row_start..row_start+row_count, 0..k] * b_data[0..k, 0..n]`.
#[inline]
fn gemm_tiled_rows(
    a_data: &[f64],
    b_data: &[f64],
    c_chunk: &mut [f64],
    row_start: usize,
    row_count: usize,
    k: usize,
    n: usize,
) {
    // Fast direct path for skinny matrices (e.g. R @ U_k, Lambda @ F with k <= 12 or n <= 12).
    if k <= 12 || n <= 12 {
        for local_i in 0..row_count {
            let i = row_start + local_i;
            let a_row = &a_data[i * k..(i + 1) * k];
            let c_row = &mut c_chunk[local_i * n..(local_i + 1) * n];
            for (p, &a_ip) in a_row.iter().enumerate() {
                if a_ip != 0.0 {
                    axpy_unrolled4(c_row, a_ip, &b_data[p * n..(p + 1) * n]);
                }
            }
        }
        return;
    }

    const KC: usize = 128;
    let m_blk = row_count.div_ceil(4);
    let n_blk = n.div_ceil(4);
    let mut pa_buf = vec![0.0_f64; m_blk * KC.min(k) * 4];
    let mut pb_buf = vec![0.0_f64; n_blk * KC.min(k) * 4];

    let mut p0 = 0usize;
    while p0 < k {
        let p_len = (k - p0).min(KC);
        let stride = p_len * 4;
        pack_rows_4(
            a_data,
            row_start,
            row_count,
            k,
            p0,
            p_len,
            &mut pa_buf[..m_blk * stride],
        );
        pack_cols_4(b_data, p0, p_len, n, &mut pb_buf[..n_blk * stride]);
        for bi_b in 0..m_blk {
            let local_i = bi_b * 4;
            let r_lim = 4.min(row_count - local_i);
            let pa = &pa_buf[bi_b * stride..(bi_b + 1) * stride];
            for bj_b in 0..n_blk {
                let bj = bj_b * 4;
                let c_lim = 4.min(n - bj);
                let pb = &pb_buf[bj_b * stride..(bj_b + 1) * stride];
                let tile = kernel_panel_4x4(pa, pb);
                if r_lim == 4 && c_lim == 4 {
                    for (r, cr) in tile.iter().enumerate() {
                        let off = (local_i + r) * n + bj;
                        c_chunk[off] += cr[0];
                        c_chunk[off + 1] += cr[1];
                        c_chunk[off + 2] += cr[2];
                        c_chunk[off + 3] += cr[3];
                    }
                } else {
                    for (r, cr) in tile.iter().enumerate().take(r_lim) {
                        let off = (local_i + r) * n + bj;
                        for (s, &val) in cr.iter().enumerate().take(c_lim) {
                            c_chunk[off + s] += val;
                        }
                    }
                }
            }
        }
        p0 += p_len;
    }
}

/// Dense matrix multiplication $C = A B$ (optionally parallelized via `std::thread::scope`)
/// using a cache-blocked 4x4 packed-panel micro-kernel with zero `B.transpose()` allocation.
pub fn matmul(a: &Matrix, b: &Matrix, parallel: bool) -> Result<Matrix> {
    if a.ncols() != b.nrows() {
        return Err(FactorError::dimension_mismatch(
            "matmul",
            format!("({} x k) * (k x {})", a.nrows(), b.ncols()),
            format!(
                "({} x {}) * ({} x {})",
                a.nrows(),
                a.ncols(),
                b.nrows(),
                b.ncols()
            ),
        ));
    }
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if m == 0 || n == 0 || k == 0 {
        return Ok(Matrix::zeros(m, n));
    }

    let a_data = a.as_slice();
    let b_data = b.as_slice();
    let mut c_data = vec![0.0_f64; m * n];

    let flops = m.saturating_mul(k).saturating_mul(n);
    let n_threads = if parallel && flops >= PARALLEL_FLOP_THRESHOLD && m >= 16 {
        worker_count().min(m.div_ceil(4)).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        gemm_tiled_rows(a_data, b_data, &mut c_data, 0, m, k, n);
    } else {
        let rows_per_chunk = m.div_ceil(n_threads).div_ceil(4) * 4;
        if k > 12 && n > 12 {
            // Pack B panels once in shared L3 cache across all worker threads.
            const KC: usize = 128;
            let n_blk = n.div_ceil(4);
            let mut pb_buf = vec![0.0_f64; n_blk * KC.min(k) * 4];
            let mut p0 = 0usize;
            while p0 < k {
                let p_len = (k - p0).min(KC);
                let stride = p_len * 4;
                let pb_slice = &mut pb_buf[..n_blk * stride];
                pack_cols_4(b_data, p0, p_len, n, pb_slice);
                let pb_ro: &[f64] = pb_slice;
                thread::scope(|scope| {
                    for (chunk_idx, c_chunk) in c_data.chunks_mut(rows_per_chunk * n).enumerate() {
                        let row_start = chunk_idx * rows_per_chunk;
                        let chunk_rows = c_chunk.len() / n;
                        scope.spawn(move || {
                            let m_blk = chunk_rows.div_ceil(4);
                            let mut pa_buf = vec![0.0_f64; m_blk * stride];
                            pack_rows_4(a_data, row_start, chunk_rows, k, p0, p_len, &mut pa_buf);
                            for bi_b in 0..m_blk {
                                let local_i = bi_b * 4;
                                let r_lim = 4.min(chunk_rows - local_i);
                                let pa = &pa_buf[bi_b * stride..(bi_b + 1) * stride];
                                for bj_b in 0..n_blk {
                                    let bj = bj_b * 4;
                                    let c_lim = 4.min(n - bj);
                                    let pb = &pb_ro[bj_b * stride..(bj_b + 1) * stride];
                                    let tile = kernel_panel_4x4(pa, pb);
                                    if r_lim == 4 && c_lim == 4 {
                                        for (r, cr) in tile.iter().enumerate() {
                                            let off = (local_i + r) * n + bj;
                                            c_chunk[off] += cr[0];
                                            c_chunk[off + 1] += cr[1];
                                            c_chunk[off + 2] += cr[2];
                                            c_chunk[off + 3] += cr[3];
                                        }
                                    } else {
                                        for (r, cr) in tile.iter().enumerate().take(r_lim) {
                                            let off = (local_i + r) * n + bj;
                                            for (s, &val) in cr.iter().enumerate().take(c_lim) {
                                                c_chunk[off + s] += val;
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
                p0 += p_len;
            }
        } else {
            thread::scope(|scope| {
                for (chunk_idx, c_chunk) in c_data.chunks_mut(rows_per_chunk * n).enumerate() {
                    let row_start = chunk_idx * rows_per_chunk;
                    let chunk_rows = c_chunk.len() / n;
                    scope.spawn(move || {
                        gemm_tiled_rows(a_data, b_data, c_chunk, row_start, chunk_rows, k, n);
                    });
                }
            });
        }
    }

    Matrix::from_vec(m, n, c_data)
}

/// Compute symmetric Gram matrix $G = \text{scale} \cdot A' A \in \mathbb{R}^{n \times n}$
/// exploiting symmetry with cache-blocked 4x4 packed panels (single thread spawn across
/// all `KC` blocks, zero matrix transpose, shared read-only panels in L2/L3 cache).
pub(crate) fn gram_ata_scaled(a: &Matrix, scale: f64, parallel: bool) -> Result<Matrix> {
    const KC: usize = 128;
    let m = a.nrows();
    let n = a.ncols();
    if n == 0 {
        return Ok(Matrix::zeros(0, 0));
    }
    let a_data = a.as_slice();
    let mut g_data = vec![0.0_f64; n * n];
    let n_blk = n.div_ceil(4);

    let flops = m.saturating_mul(n).saturating_mul(n);
    let n_threads = if parallel && flops >= PARALLEL_FLOP_THRESHOLD && n >= 32 {
        worker_count().min(n_blk).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        let mut panels = vec![0.0_f64; n_blk * KC.min(m) * 4];
        let mut p0 = 0usize;
        while p0 < m {
            let p_len = (m - p0).min(KC);
            let p_slice = &mut panels[..n_blk * p_len * 4];
            pack_cols_4(a_data, p0, p_len, n, p_slice);
            gram_ata_panels_chunk(p_slice, p_len, n, n_blk, 0, n, &mut g_data);
            p0 += p_len;
        }
    } else {
        // Pack all KC blocks once (contiguous L3-resident layout) so a single std::thread::scope
        // executes every upper-triangle worker chunk with zero repeated thread spawns.
        let n_kblocks = m.div_ceil(KC);
        let mut all_panels = Vec::with_capacity(n_kblocks * n_blk * KC.min(m) * 4);
        let mut block_meta = Vec::with_capacity(n_kblocks);
        let mut p0 = 0usize;
        while p0 < m {
            let p_len = (m - p0).min(KC);
            let block_len = n_blk * p_len * 4;
            let start_off = all_panels.len();
            all_panels.resize(start_off + block_len, 0.0);
            pack_cols_4(
                a_data,
                p0,
                p_len,
                n,
                &mut all_panels[start_off..start_off + block_len],
            );
            block_meta.push((start_off, block_len, p_len));
            p0 += p_len;
        }
        let panels_ro: &[f64] = &all_panels;
        let meta_ro: &[(usize, usize, usize)] = &block_meta;

        let splits = balanced_upper_triangle_splits_aligned(n, n_threads, 4);
        thread::scope(|scope| {
            let mut rem_slice = g_data.as_mut_slice();
            let mut consumed_rows = 0usize;
            for w in 0..(splits.len() - 1) {
                let r_start = splits[w];
                let r_end = splits[w + 1];
                let chunk_rows = r_end - r_start;
                if chunk_rows == 0 {
                    continue;
                }
                debug_assert_eq!(r_start, consumed_rows);
                let (g_chunk, rest) = rem_slice.split_at_mut(chunk_rows * n);
                rem_slice = rest;
                consumed_rows = r_end;

                scope.spawn(move || {
                    for &(start_off, block_len, p_len) in meta_ro {
                        let p_slice = &panels_ro[start_off..start_off + block_len];
                        gram_ata_panels_chunk(
                            p_slice, p_len, n, n_blk, r_start, chunk_rows, g_chunk,
                        );
                    }
                });
            }
        });
    }

    // Scale upper triangle once and mirror identically to lower triangle.
    for i in 0..n {
        g_data[i * n + i] *= scale;
        for j in (i + 1)..n {
            let val = g_data[i * n + j] * scale;
            g_data[i * n + j] = val;
            g_data[j * n + i] = val;
        }
    }

    Matrix::from_vec(n, n, g_data)
}

/// Cache-blocked 4x4 register-tiled upper-triangle kernel for $G = A A'$ directly
/// on row-major `a_data` ($m \times n$).
#[inline]
fn gram_aat_upper_chunk(
    a_data: &[f64],
    m: usize,
    n: usize,
    r_start: usize,
    chunk_rows: usize,
    g_chunk: &mut [f64],
) {
    let mut local_i = 0usize;
    let n4 = (n / 4) * 4;

    while local_i + 4 <= chunk_rows {
        let bi = r_start + local_i;
        let ri0 = &a_data[bi * n..(bi + 1) * n];
        let ri1 = &a_data[(bi + 1) * n..(bi + 2) * n];
        let ri2 = &a_data[(bi + 2) * n..(bi + 3) * n];
        let ri3 = &a_data[(bi + 3) * n..(bi + 4) * n];
        let g0_off = local_i * m;
        let g1_off = (local_i + 1) * m;
        let g2_off = (local_i + 2) * m;
        let g3_off = (local_i + 3) * m;

        let mut bj = bi;
        while bj + 4 <= m {
            let rj0 = &a_data[bj * n..(bj + 1) * n];
            let rj1 = &a_data[(bj + 1) * n..(bj + 2) * n];
            let rj2 = &a_data[(bj + 2) * n..(bj + 3) * n];
            let rj3 = &a_data[(bj + 3) * n..(bj + 4) * n];

            let mut c00 = 0.0_f64;
            let mut c01 = 0.0_f64;
            let mut c02 = 0.0_f64;
            let mut c03 = 0.0_f64;
            let mut c10 = 0.0_f64;
            let mut c11 = 0.0_f64;
            let mut c12 = 0.0_f64;
            let mut c13 = 0.0_f64;
            let mut c20 = 0.0_f64;
            let mut c21 = 0.0_f64;
            let mut c22 = 0.0_f64;
            let mut c23 = 0.0_f64;
            let mut c30 = 0.0_f64;
            let mut c31 = 0.0_f64;
            let mut c32 = 0.0_f64;
            let mut c33 = 0.0_f64;

            for p in 0..n {
                let a0 = ri0[p];
                let a1 = ri1[p];
                let a2 = ri2[p];
                let a3 = ri3[p];
                let b0 = rj0[p];
                let b1 = rj1[p];
                let b2 = rj2[p];
                let b3 = rj3[p];
                c00 += a0 * b0;
                c01 += a0 * b1;
                c02 += a0 * b2;
                c03 += a0 * b3;
                c10 += a1 * b0;
                c11 += a1 * b1;
                c12 += a1 * b2;
                c13 += a1 * b3;
                c20 += a2 * b0;
                c21 += a2 * b1;
                c22 += a2 * b2;
                c23 += a2 * b3;
                c30 += a3 * b0;
                c31 += a3 * b1;
                c32 += a3 * b2;
                c33 += a3 * b3;
            }
            if bj == bi {
                g_chunk[g0_off + bj] = c00;
                g_chunk[g0_off + bj + 1] = c01;
                g_chunk[g0_off + bj + 2] = c02;
                g_chunk[g0_off + bj + 3] = c03;
                g_chunk[g1_off + bj + 1] = c11;
                g_chunk[g1_off + bj + 2] = c12;
                g_chunk[g1_off + bj + 3] = c13;
                g_chunk[g2_off + bj + 2] = c22;
                g_chunk[g2_off + bj + 3] = c23;
                g_chunk[g3_off + bj + 3] = c33;
            } else {
                g_chunk[g0_off + bj] = c00;
                g_chunk[g0_off + bj + 1] = c01;
                g_chunk[g0_off + bj + 2] = c02;
                g_chunk[g0_off + bj + 3] = c03;
                g_chunk[g1_off + bj] = c10;
                g_chunk[g1_off + bj + 1] = c11;
                g_chunk[g1_off + bj + 2] = c12;
                g_chunk[g1_off + bj + 3] = c13;
                g_chunk[g2_off + bj] = c20;
                g_chunk[g2_off + bj + 1] = c21;
                g_chunk[g2_off + bj + 2] = c22;
                g_chunk[g2_off + bj + 3] = c23;
                g_chunk[g3_off + bj] = c30;
                g_chunk[g3_off + bj + 1] = c31;
                g_chunk[g3_off + bj + 2] = c32;
                g_chunk[g3_off + bj + 3] = c33;
            }
            bj += 4;
        }
        for j_tail in bj..m {
            let rj = &a_data[j_tail * n..(j_tail + 1) * n];
            let mut c0 = 0.0_f64;
            let mut c1 = 0.0_f64;
            let mut c2 = 0.0_f64;
            let mut c3 = 0.0_f64;
            for p in 0..n {
                let bv = rj[p];
                c0 += ri0[p] * bv;
                c1 += ri1[p] * bv;
                c2 += ri2[p] * bv;
                c3 += ri3[p] * bv;
            }
            g_chunk[g0_off + j_tail] = c0;
            g_chunk[g1_off + j_tail] = c1;
            g_chunk[g2_off + j_tail] = c2;
            g_chunk[g3_off + j_tail] = c3;
        }
        local_i += 4;
    }

    let _ = n4;
    while local_i < chunk_rows {
        let i = r_start + local_i;
        let row_i = &a_data[i * n..(i + 1) * n];
        let out_row = &mut g_chunk[local_i * m..(local_i + 1) * m];
        for (j, slot) in out_row.iter_mut().enumerate().skip(i) {
            let row_j = &a_data[j * n..(j + 1) * n];
            *slot = dot_unrolled4(row_i, row_j);
        }
        local_i += 1;
    }
}

/// Compute symmetric Gram matrix $G = \text{scale} \cdot A A' \in \mathbb{R}^{m \times m}$
/// exploiting symmetry with 4x4 register tiling.
pub(crate) fn gram_aat_scaled(a: &Matrix, scale: f64, parallel: bool) -> Result<Matrix> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 {
        return Ok(Matrix::zeros(0, 0));
    }
    let a_data = a.as_slice();
    let mut g_data = vec![0.0_f64; m * m];

    let flops = m.saturating_mul(m).saturating_mul(n);
    let n_threads = if parallel && flops >= PARALLEL_FLOP_THRESHOLD && m >= 32 {
        worker_count().min(m.div_ceil(4)).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        gram_aat_upper_chunk(a_data, m, n, 0, m, &mut g_data);
    } else {
        let splits = balanced_upper_triangle_splits_aligned(m, n_threads, 4);
        thread::scope(|scope| {
            let mut rem_slice = g_data.as_mut_slice();
            let mut consumed_rows = 0usize;
            for w in 0..(splits.len() - 1) {
                let r_start = splits[w];
                let r_end = splits[w + 1];
                let chunk_rows = r_end - r_start;
                if chunk_rows == 0 {
                    continue;
                }
                debug_assert_eq!(r_start, consumed_rows);
                let (g_chunk, rest) = rem_slice.split_at_mut(chunk_rows * m);
                rem_slice = rest;
                consumed_rows = r_end;

                scope.spawn(move || {
                    gram_aat_upper_chunk(a_data, m, n, r_start, chunk_rows, g_chunk);
                });
            }
        });
    }

    for i in 0..m {
        g_data[i * m + i] *= scale;
        for j in (i + 1)..m {
            let val = g_data[i * m + j] * scale;
            g_data[i * m + j] = val;
            g_data[j * m + i] = val;
        }
    }

    Matrix::from_vec(m, m, g_data)
}

/// Symmetric Cholesky factorization $A = L L'$.
pub fn cholesky(a: &Matrix) -> Result<CholeskyFactor> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "cholesky",
            "non-empty square matrix",
            format!("{}x{}", a.nrows(), a.ncols()),
        ));
    }
    a.validate_finite("cholesky")?;

    let a_data = a.as_slice();
    let scale = a.inf_norm();
    if scale == 0.0 {
        return Err(FactorError::not_positive_definite("cholesky", 0.0));
    }
    let tol = 1e-14 * scale;

    // Verify approximate symmetry.
    let sym_tol = 1e-8 * scale;
    for i in 0..n {
        for j in (i + 1)..n {
            if (a_data[i * n + j] - a_data[j * n + i]).abs() > sym_tol {
                return Err(FactorError::invalid_parameter(
                    "a",
                    format!("asymmetry at ({i}, {j})"),
                    "Cholesky factorization requires a symmetric matrix",
                ));
            }
        }
    }

    let mut l_data = vec![0.0_f64; n * n];
    for j in 0..n {
        let diag_sum = sum_sq_unrolled4(&l_data[j * n..j * n + j]);
        let diag = a_data[j * n + j] - diag_sum;
        if !diag.is_finite() || diag <= tol {
            return Err(FactorError::not_positive_definite("cholesky", diag));
        }
        let l_jj = diag.sqrt();
        l_data[j * n + j] = l_jj;

        for i in (j + 1)..n {
            let dot = dot_unrolled4(&l_data[i * n..i * n + j], &l_data[j * n..j * n + j]);
            let a_ij = 0.5 * (a_data[i * n + j] + a_data[j * n + i]);
            l_data[i * n + j] = (a_ij - dot) / l_jj;
        }
    }

    Ok(CholeskyFactor {
        lower: Matrix::from_vec(n, n, l_data)?,
    })
}

/// Solve SPD linear system $A X = B$ via Cholesky factorization $A = L L'$.
pub fn cholesky_solve(chol: &CholeskyFactor, rhs: &Matrix) -> Result<Matrix> {
    let n = chol.lower.nrows();
    if n != chol.lower.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "cholesky_solve",
            "non-empty square Cholesky factor",
            format!("{}x{}", chol.lower.nrows(), chol.lower.ncols()),
        ));
    }
    if n != rhs.nrows() {
        return Err(FactorError::dimension_mismatch(
            "cholesky_solve",
            format!("{n} rows"),
            format!("{} rows", rhs.nrows()),
        ));
    }
    rhs.validate_finite("cholesky_solve")?;

    let m = rhs.ncols();
    let l = chol.lower.as_slice();
    let mut max_l_diag = 0.0_f64;
    for i in 0..n {
        let d = l[i * n + i];
        if !d.is_finite() || d <= 0.0 {
            return Err(FactorError::not_positive_definite("cholesky_solve", d));
        }
        if d > max_l_diag {
            max_l_diag = d;
        }
    }
    let diag_floor = 1e-15 * max_l_diag;
    let mut x = rhs.as_slice().to_vec();

    // Forward substitution: L Y = B.
    for i in 0..n {
        let l_ii = l[i * n + i];
        if l_ii <= diag_floor {
            return Err(FactorError::not_positive_definite("cholesky_solve", l_ii));
        }
        for col in 0..m {
            let mut sum = 0.0;
            let mut comp = 0.0;
            for k in 0..i {
                let p = l[i * n + k] * x[k * m + col];
                let t = sum + p;
                if sum.abs() >= p.abs() {
                    comp += (sum - t) + p;
                } else {
                    comp += (p - t) + sum;
                }
                sum = t;
            }
            x[i * m + col] = (x[i * m + col] - (sum + comp)) / l_ii;
        }
    }

    // Backward substitution: L' X = Y.
    for i in (0..n).rev() {
        let l_ii = l[i * n + i];
        for col in 0..m {
            let mut sum = 0.0;
            let mut comp = 0.0;
            for k in (i + 1)..n {
                let p = l[k * n + i] * x[k * m + col];
                let t = sum + p;
                if sum.abs() >= p.abs() {
                    comp += (sum - t) + p;
                } else {
                    comp += (p - t) + sum;
                }
                sum = t;
            }
            x[i * m + col] = (x[i * m + col] - (sum + comp)) / l_ii;
        }
    }

    Matrix::from_vec(n, m, x)
}

/// Solve an SPD vector system $A x = b$ via Cholesky with automatic LU fallback
/// if $A$ is borderline positive semi-definite.
pub(crate) fn solve_spd_vec(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let rhs = Matrix::from_col_vec(b.to_vec())?;
    let sol = match cholesky(a) {
        Ok(chol) => cholesky_solve(&chol, &rhs)?,
        Err(FactorError::NotPositiveDefinite { .. }) => lu_solve(a, &rhs)?,
        Err(e) => return Err(e),
    };
    Ok(sol.as_slice().to_vec())
}

/// Zero-allocation in-place SPD vector solve $A x = b$ for symmetric $n \times n$ flat
/// slice `a` (`a.len() == n * n`) using caller-supplied workspace `l_buf` (`n * n`),
/// writing solution into `x_out` (`n`). Falls back to `solve_spd_vec` only if near-singular.
pub(crate) fn solve_spd_slice_in_place(
    a: &[f64],
    b: &[f64],
    n: usize,
    l_buf: &mut [f64],
    x_out: &mut [f64],
) -> Result<()> {
    let mut max_row_sum = 0.0_f64;
    for i in 0..n {
        let mut s = 0.0;
        let off = i * n;
        for j in 0..n {
            let v = a[off + j];
            if !v.is_finite() {
                return Err(FactorError::non_finite("solve_spd_slice_in_place", i, j, v));
            }
            s += v.abs();
        }
        if s > max_row_sum {
            max_row_sum = s;
        }
    }
    for (idx, &bv) in b[..n].iter().enumerate() {
        if !bv.is_finite() {
            return Err(FactorError::non_finite(
                "solve_spd_slice_in_place::b",
                idx,
                0,
                bv,
            ));
        }
    }

    if max_row_sum == 0.0 {
        return Err(FactorError::not_positive_definite(
            "solve_spd_slice_in_place",
            0.0,
        ));
    }
    let tol = 1e-14 * max_row_sum;
    l_buf[..n * n].fill(0.0);

    for j in 0..n {
        let row_j = j * n;
        let mut diag_sum = 0.0_f64;
        for k in 0..j {
            let v = l_buf[row_j + k];
            diag_sum += v * v;
        }
        let diag = a[row_j + j] - diag_sum;
        if !diag.is_finite() || diag <= tol {
            // Fallback to partial-pivoting LU if borderline PSD.
            let a_mat = Matrix::from_vec(n, n, a[..n * n].to_vec())?;
            let rhs = Matrix::from_col_vec(b[..n].to_vec())?;
            let sol = lu_solve(&a_mat, &rhs)?;
            x_out[..n].copy_from_slice(sol.as_slice());
            return Ok(());
        }
        let l_jj = diag.sqrt();
        l_buf[row_j + j] = l_jj;
        for i in (j + 1)..n {
            let row_i = i * n;
            let dot = if n <= 12 {
                let mut s = 0.0_f64;
                for k in 0..j {
                    s += l_buf[row_i + k] * l_buf[row_j + k];
                }
                s
            } else {
                dot_unrolled4(&l_buf[row_i..row_i + j], &l_buf[row_j..row_j + j])
            };
            let a_ij = 0.5 * (a[row_i + j] + a[row_j + i]);
            l_buf[row_i + j] = (a_ij - dot) / l_jj;
        }
    }

    // Forward substitution L y = b (stored in x_out).
    for i in 0..n {
        let row_i = i * n;
        let dot = if n <= 12 {
            let mut s = 0.0_f64;
            for k in 0..i {
                s += l_buf[row_i + k] * x_out[k];
            }
            s
        } else {
            dot_unrolled4(&l_buf[row_i..row_i + i], &x_out[..i])
        };
        x_out[i] = (b[i] - dot) / l_buf[row_i + i];
    }

    // Backward substitution L' x = y.
    for i in (0..n).rev() {
        let mut sum = 0.0;
        for k in (i + 1)..n {
            sum += l_buf[k * n + i] * x_out[k];
        }
        x_out[i] = (x_out[i] - sum) / l_buf[i * n + i];
    }

    Ok(())
}

/// LU factorization with partial pivoting $P A = L U$.
pub fn lu_decompose(a: &Matrix) -> Result<LuFactor> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "lu_decompose",
            "non-empty square matrix",
            format!("{}x{}", a.nrows(), a.ncols()),
        ));
    }
    a.validate_finite("lu_decompose")?;

    let mut lu = a.as_slice().to_vec();
    let mut pivots: Vec<usize> = (0..n).collect();
    let mut parity: i8 = 1;
    let norm_a = a.inf_norm();
    if norm_a == 0.0 {
        return Err(FactorError::singular_matrix("lu_decompose", 0.0));
    }
    let tol = 1e-14 * norm_a;

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if !max_val.is_finite() || max_val <= tol {
            return Err(FactorError::singular_matrix("lu_decompose", max_val));
        }

        if pivot_row != k {
            pivots.swap(k, pivot_row);
            parity = -parity;
            for j in 0..n {
                lu.swap(k * n + j, pivot_row * n + j);
            }
        }

        let pivot_val = lu[k * n + k];
        let (top_rows, tail_rows) = lu.split_at_mut((k + 1) * n);
        let pivot_tail = &top_rows[k * n + (k + 1)..(k + 1) * n];
        for row_i in tail_rows.chunks_exact_mut(n) {
            let factor = row_i[k] / pivot_val;
            row_i[k] = factor;
            axpy_unrolled4(&mut row_i[(k + 1)..n], -factor, pivot_tail);
        }
    }

    Ok(LuFactor {
        lu: Matrix::from_vec(n, n, lu)?,
        pivots,
        parity,
    })
}

/// Solve general square linear system $A X = B$ using a precomputed [`LuFactor`].
pub fn lu_solve_factored(factor: &LuFactor, rhs: &Matrix) -> Result<Matrix> {
    let n = factor.lu.nrows();
    if n != factor.lu.ncols() || n != factor.pivots.len() {
        return Err(FactorError::dimension_mismatch(
            "lu_solve_factored",
            "consistent square LuFactor",
            format!(
                "{}x{}, pivots={}",
                factor.lu.nrows(),
                factor.lu.ncols(),
                factor.pivots.len()
            ),
        ));
    }
    if n != rhs.nrows() {
        return Err(FactorError::dimension_mismatch(
            "lu_solve_factored",
            format!("{n} rows"),
            format!("{} rows", rhs.nrows()),
        ));
    }
    rhs.validate_finite("lu_solve_factored")?;

    let m = rhs.ncols();
    let lu = factor.lu.as_slice();
    let rhs_data = rhs.as_slice();
    let mut x = vec![0.0_f64; n * m];

    // Apply row permutation P B.
    for i in 0..n {
        let src = factor.pivots[i];
        x[i * m..(i + 1) * m].copy_from_slice(&rhs_data[src * m..(src + 1) * m]);
    }

    // Forward substitution: L Y = P B (unit diagonal on L).
    for i in 0..n {
        for col in 0..m {
            let mut sum = 0.0;
            let mut comp = 0.0;
            for k in 0..i {
                let p = lu[i * n + k] * x[k * m + col];
                let t = sum + p;
                if sum.abs() >= p.abs() {
                    comp += (sum - t) + p;
                } else {
                    comp += (p - t) + sum;
                }
                sum = t;
            }
            x[i * m + col] -= sum + comp;
        }
    }

    // Backward substitution: U X = Y.
    let mut max_u_diag = 0.0_f64;
    for i in 0..n {
        let d = lu[i * n + i].abs();
        if !d.is_finite() {
            return Err(FactorError::singular_matrix(
                "lu_solve_factored",
                lu[i * n + i],
            ));
        }
        if d > max_u_diag {
            max_u_diag = d;
        }
    }
    if max_u_diag == 0.0 {
        return Err(FactorError::singular_matrix("lu_solve_factored", 0.0));
    }
    let u_floor = 1e-15 * max_u_diag;
    for i in (0..n).rev() {
        let u_ii = lu[i * n + i];
        if !u_ii.is_finite() || u_ii.abs() <= u_floor {
            return Err(FactorError::singular_matrix("lu_solve_factored", u_ii));
        }
        for col in 0..m {
            let mut sum = 0.0;
            let mut comp = 0.0;
            for k in (i + 1)..n {
                let p = lu[i * n + k] * x[k * m + col];
                let t = sum + p;
                if sum.abs() >= p.abs() {
                    comp += (sum - t) + p;
                } else {
                    comp += (p - t) + sum;
                }
                sum = t;
            }
            x[i * m + col] = (x[i * m + col] - (sum + comp)) / u_ii;
        }
    }

    Matrix::from_vec(n, m, x)
}

/// Solve general square linear system $A X = B$ using LU with partial pivoting.
pub fn lu_solve(a: &Matrix, rhs: &Matrix) -> Result<Matrix> {
    if a.nrows() != a.ncols() || a.nrows() != rhs.nrows() {
        return Err(FactorError::dimension_mismatch(
            "lu_solve",
            format!("square A matching {} RHS rows", rhs.nrows()),
            format!(
                "A: {}x{}, B: {}x{}",
                a.nrows(),
                a.ncols(),
                rhs.nrows(),
                rhs.ncols()
            ),
        ));
    }
    let factor = lu_decompose(a)?;
    lu_solve_factored(&factor, rhs)
}

/// Thin Householder QR decomposition $A = Q R$ ($m \ge n$) writing directly into
/// caller-supplied reusable workspace slices (zero internal allocations).
#[allow(clippy::too_many_arguments)]
pub(crate) fn qr_decompose_into(
    a: &[f64],
    m: usize,
    n: usize,
    r_work: &mut [f64],
    reflectors_flat: &mut [f64],
    reflector_lens: &mut [usize],
    col_dots: &mut [f64],
    q_out: &mut [f64],
    r_out: &mut [f64],
) -> Result<()> {
    if m == 0 || n == 0 || m < n {
        return Err(FactorError::dimension_mismatch(
            "qr_decompose_into",
            "m >= n >= 1",
            format!("{m}x{n}"),
        ));
    }
    for (idx, &v) in a[..m * n].iter().enumerate() {
        if !v.is_finite() {
            return Err(FactorError::non_finite(
                "qr_decompose_into",
                idx / n,
                idx % n,
                v,
            ));
        }
    }

    r_work[..m * n].copy_from_slice(&a[..m * n]);
    reflector_lens[..n].fill(0);

    for j in 0..n {
        let len = m - j;
        let v_slice = &mut reflectors_flat[j * m..j * m + len];
        for (k, slot) in v_slice.iter_mut().enumerate() {
            *slot = r_work[(j + k) * n + j];
        }
        let norm_x = vec_norm_scaled(v_slice);
        if norm_x == 0.0 {
            continue;
        }
        let sigma = if v_slice[0] >= 0.0 { norm_x } else { -norm_x };
        v_slice[0] += sigma;
        let v_norm = vec_norm_scaled(v_slice);
        if v_norm == 0.0 {
            continue;
        }
        let inv_v_norm = 1.0 / v_norm;
        for val in v_slice.iter_mut() {
            *val *= inv_v_norm;
        }
        reflector_lens[j] = len;

        // Apply H_j = I - 2 v v' to columns j..n of r_work using contiguous row sweeps.
        r_work[j * n + j] = -sigma;
        for i in (j + 1)..m {
            r_work[i * n + j] = 0.0;
        }
        if j + 1 < n {
            let rem_cols = &mut col_dots[(j + 1)..n];
            rem_cols.fill(0.0);
            for (k, &vk) in v_slice.iter().enumerate() {
                let r_row = &r_work[(j + k) * n + (j + 1)..(j + k + 1) * n];
                axpy_unrolled4(rem_cols, 2.0 * vk, r_row);
            }
            for (k, &vk) in v_slice.iter().enumerate() {
                let r_row = &mut r_work[(j + k) * n + (j + 1)..(j + k + 1) * n];
                axpy_unrolled4(r_row, -vk, rem_cols);
            }
        }
    }

    // Extract upper triangular R (n x n).
    r_out[..n * n].fill(0.0);
    for i in 0..n {
        r_out[i * n + i..i * n + n].copy_from_slice(&r_work[i * n + i..i * n + n]);
    }

    // Accumulate thin Q (m x n) backwards from H_0 ... H_{n-1} I_{m x n}.
    q_out[..m * n].fill(0.0);
    for j in 0..n {
        q_out[j * n + j] = 1.0;
    }
    for j in (0..n).rev() {
        let len = reflector_lens[j];
        if len == 0 {
            continue;
        }
        let v_slice = &reflectors_flat[j * m..j * m + len];
        let rem_cols = &mut col_dots[j..n];
        rem_cols.fill(0.0);
        for (k, &vk) in v_slice.iter().enumerate() {
            let q_row = &q_out[(j + k) * n + j..(j + k + 1) * n];
            axpy_unrolled4(rem_cols, 2.0 * vk, q_row);
        }
        for (k, &vk) in v_slice.iter().enumerate() {
            let q_row = &mut q_out[(j + k) * n + j..(j + k + 1) * n];
            axpy_unrolled4(q_row, -vk, rem_cols);
        }
    }

    Ok(())
}

/// Thin Householder QR decomposition $A = Q R$ ($m \ge n$).
pub fn qr_decompose(a: &Matrix) -> Result<QrDecomposition> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 || m < n {
        return Err(FactorError::dimension_mismatch(
            "qr_decompose",
            "m >= n >= 1",
            format!("{m}x{n}"),
        ));
    }
    let mut r_work = vec![0.0_f64; m * n];
    let mut reflectors_flat = vec![0.0_f64; n * m];
    let mut reflector_lens = vec![0usize; n];
    let mut col_dots = vec![0.0_f64; n];
    let mut q_data = vec![0.0_f64; m * n];
    let mut r_data = vec![0.0_f64; n * n];
    qr_decompose_into(
        a.as_slice(),
        m,
        n,
        &mut r_work,
        &mut reflectors_flat,
        &mut reflector_lens,
        &mut col_dots,
        &mut q_data,
        &mut r_data,
    )?;

    Ok(QrDecomposition {
        q: Matrix::from_vec(m, n, q_data)?,
        r: Matrix::from_vec(n, n, r_data)?,
    })
}

/// Solve multivariate OLS $\min_B \|Y - X B\|_F^2$ via Householder QR,
/// automatically falling back to thin SVD minimum-norm pseudoinverse if $X$ is
/// numerically rank-deficient.
pub fn ols_solve(x: &Matrix, y: &Matrix) -> Result<OlsResult> {
    if x.nrows() != y.nrows() {
        return Err(FactorError::dimension_mismatch(
            "ols_solve",
            format!("X and Y with matching rows (X has {})", x.nrows()),
            format!("Y has {} rows", y.nrows()),
        ));
    }
    let n = x.nrows();
    let p = x.ncols();
    let m = y.ncols();
    if p == 0 || m == 0 {
        return Err(FactorError::dimension_mismatch(
            "ols_solve",
            "non-empty X and Y",
            format!("X: {n}x{p}, Y: {n}x{m}"),
        ));
    }
    if n < p {
        return Err(FactorError::insufficient_observations(p, n, "ols_solve"));
    }
    x.validate_finite("ols_solve::x")?;
    y.validate_finite("ols_solve::y")?;

    let qr = qr_decompose(x)?;
    let r_data = qr.r.as_slice();
    let mut max_diag = 0.0_f64;
    for i in 0..p {
        let d = r_data[i * p + i].abs();
        if d > max_diag {
            max_diag = d;
        }
    }
    let rank_tol = 1e-12 * (n.max(p) as f64) * max_diag;
    let mut rank = 0usize;
    for i in 0..p {
        if max_diag > 0.0 && r_data[i * p + i].abs() > rank_tol {
            rank += 1;
        }
    }

    let coefficients = if rank == p && max_diag > 0.0 {
        let qt = qr.q.transpose();
        let qty = matmul(&qt, y, false)?;
        let qty_data = qty.as_slice();
        let mut b_data = vec![0.0_f64; p * m];
        for i in (0..p).rev() {
            let r_ii = r_data[i * p + i];
            for col in 0..m {
                let mut sum = 0.0;
                let mut comp = 0.0;
                for k in (i + 1)..p {
                    let prod = r_data[i * p + k] * b_data[k * m + col];
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                b_data[i * m + col] = (qty_data[i * m + col] - (sum + comp)) / r_ii;
            }
        }
        Matrix::from_vec(p, m, b_data)?
    } else {
        // Rank-deficient minimum-norm solution via thin SVD.
        let svd = thin_svd(x, &EigenConfig::default())?;
        let s_max = svd.singular_values.first().copied().unwrap_or(0.0);
        let svd_tol = 1e-12 * (n.max(p) as f64) * s_max;
        let eff_rank = if s_max > 0.0 {
            svd.singular_values.iter().filter(|&&s| s > svd_tol).count()
        } else {
            0
        };
        rank = eff_rank;

        let ut = svd.u.transpose();
        let mut uty = matmul(&ut, y, false)?;
        let uty_data = uty.as_mut_slice();
        for (i, &s) in svd.singular_values.iter().enumerate() {
            let inv_s = if s_max > 0.0 && s > svd_tol {
                1.0 / s
            } else {
                0.0
            };
            for col in 0..m {
                uty_data[i * m + col] *= inv_s;
            }
        }
        matmul(&svd.v, &uty, false)?
    };

    let fitted = matmul(x, &coefficients, false)?;
    let residuals = y.sub(&fitted)?;
    Ok(OlsResult {
        coefficients,
        residuals,
        rank,
    })
}

/// Apply deterministic sign normalization to each column of row-major `data` ($n \times k$).
fn normalize_eigenvector_signs_slice(data: &mut [f64], n: usize, k: usize) {
    for c in 0..k {
        let mut best_idx = 0usize;
        let mut best_abs = -1.0_f64;
        for i in 0..n {
            let v = data[i * k + c].abs();
            if v > best_abs + 1e-12 {
                best_abs = v;
                best_idx = i;
            }
        }
        if data[best_idx * k + c] < 0.0 {
            for i in 0..n {
                data[i * k + c] = -data[i * k + c];
            }
        }
    }
}

/// Apply deterministic sign normalization to each column of `eigvecs` ($n \times k$):
/// locate $i^* = \arg\max_i |q_{i,c}|$ (breaking ties within $10^{-12}$ by smallest
/// index $i$) and negate column $c$ whenever $q_{i^*, c} < 0$.
fn normalize_eigenvector_signs(eigvecs: &mut Matrix) {
    let n = eigvecs.nrows();
    let k = eigvecs.ncols();
    normalize_eigenvector_signs_slice(eigvecs.as_mut_slice(), n, k);
}

/// Top-$k$ symmetric eigendecomposition dispatching to Jacobi or Lanczos.
pub fn symmetric_eigen(
    a: &Matrix,
    k: usize,
    method: EigenSolverMethod,
    config: &EigenConfig,
) -> Result<EigenDecomposition> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "symmetric_eigen",
            "non-empty square symmetric matrix",
            format!("{}x{}", a.nrows(), a.ncols()),
        ));
    }
    if k == 0 || k > n {
        return Err(FactorError::invalid_parameter(
            "k",
            format!("{k}"),
            format!("must satisfy 1 <= k <= {n}"),
        ));
    }

    let use_jacobi = match method {
        EigenSolverMethod::CyclicJacobi => true,
        EigenSolverMethod::SymmetricLanczos => false,
        EigenSolverMethod::Auto => n <= 48 || k * 3 > n,
    };

    if use_jacobi {
        let full = symmetric_eigen_jacobi(a, config)?;
        if k == n {
            return Ok(full);
        }
        let eigenvalues = full.eigenvalues[..k].to_vec();
        let full_q = full.eigenvectors.as_slice();
        let mut q_data = Vec::with_capacity(n * k);
        for i in 0..n {
            for j in 0..k {
                q_data.push(full_q[i * n + j]);
            }
        }
        let eigenvectors = Matrix::from_vec(n, k, q_data)?;
        Ok(EigenDecomposition {
            eigenvalues,
            eigenvectors,
            iterations: full.iterations,
            residual: full.residual,
        })
    } else {
        symmetric_eigen_lanczos(a, k, config)
    }
}

/// Zero-allocation exact full-spectrum Cyclic Jacobi symmetric eigensolver
/// writing sorted descending eigenvalues to `evals_out` (`n`) and eigenvectors to
/// `q_out` (`n * n`). Returns `(sweeps, final_off_norm)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn symmetric_eigen_jacobi_into(
    a_src: &[f64],
    n: usize,
    config: &EigenConfig,
    w: &mut [f64],
    qt: &mut [f64],
    order: &mut [usize],
    evals_out: &mut [f64],
    q_out: &mut [f64],
) -> Result<(usize, f64)> {
    if n == 0 {
        return Err(FactorError::dimension_mismatch(
            "symmetric_eigen_jacobi_into",
            "non-empty square symmetric matrix",
            "0x0",
        ));
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "tol",
            format!("{}", config.tol),
            "must be finite and strictly positive",
        ));
    }
    if config.max_iter == 0 {
        return Err(FactorError::invalid_parameter(
            "max_iter",
            "0",
            "must be at least 1",
        ));
    }
    for (idx, &v) in a_src[..n * n].iter().enumerate() {
        if !v.is_finite() {
            return Err(FactorError::non_finite(
                "symmetric_eigen_jacobi_into",
                idx / n,
                idx % n,
                v,
            ));
        }
    }

    if n == 1 {
        evals_out[0] = a_src[0];
        q_out[0] = 1.0;
        return Ok((0, 0.0));
    }

    let norm_a = vec_norm_scaled(&a_src[..n * n]);
    if norm_a == 0.0 {
        evals_out[..n].fill(0.0);
        q_out[..n * n].fill(0.0);
        for i in 0..n {
            q_out[i * n + i] = 1.0;
        }
        return Ok((0, 0.0));
    }
    let sym_tol = 1e-6 * norm_a;
    for i in 0..n {
        w[i * n + i] = a_src[i * n + i];
        for j in (i + 1)..n {
            let diff = (a_src[i * n + j] - a_src[j * n + i]).abs();
            if diff > sym_tol {
                return Err(FactorError::invalid_parameter(
                    "a",
                    format!("asymmetry {diff:.3e} at ({i}, {j})"),
                    "symmetric_eigen_jacobi requires a symmetric matrix",
                ));
            }
            let sym = 0.5 * (a_src[i * n + j] + a_src[j * n + i]);
            w[i * n + j] = sym;
            w[j * n + i] = sym;
        }
    }

    // Store Q transposed so each eigenvector column is a contiguous row in `qt`.
    qt[..n * n].fill(0.0);
    for i in 0..n {
        qt[i * n + i] = 1.0;
    }

    let target = config.tol * norm_a;
    let mut sweeps = 0usize;
    let mut off_norm = compute_off_norm(&w[..n * n], n);

    while off_norm > target && sweeps < config.max_iter {
        let thresh = if sweeps < 3 {
            0.2 * off_norm / ((n * n) as f64)
        } else {
            (1e-16 * norm_a).min(0.1 * target / (n as f64))
        };

        for p in 0..(n - 1) {
            for q in (p + 1)..n {
                let a_pq = w[p * n + q];
                let abs_pq = a_pq.abs();
                if abs_pq <= thresh {
                    continue;
                }
                let a_pp = w[p * n + p];
                let a_qq = w[q * n + q];
                let tau = (a_qq - a_pp) / (2.0 * a_pq);
                let hypot_tau = hypot_one(tau);
                let t = if tau >= 0.0 {
                    1.0 / (tau + hypot_tau)
                } else {
                    -1.0 / (-tau + hypot_tau)
                };
                let c = 1.0 / hypot_one(t);
                let s = t * c;
                let rho = s / (1.0 + c);

                w[p * n + p] = a_pp - t * a_pq;
                w[q * n + q] = a_qq + t * a_pq;
                w[p * n + q] = 0.0;
                w[q * n + p] = 0.0;

                // Maintain upper triangle (row <= col) of `w` during sweeps.
                for k in 0..p {
                    let idx_kp = k * n + p;
                    let idx_kq = k * n + q;
                    let akp = w[idx_kp];
                    let akq = w[idx_kq];
                    w[idx_kp] = akp - s * (akq + rho * akp);
                    w[idx_kq] = akq + s * (akp - rho * akq);
                }
                for k in (p + 1)..q {
                    let idx_pk = p * n + k;
                    let idx_kq = k * n + q;
                    let akp = w[idx_pk];
                    let akq = w[idx_kq];
                    w[idx_pk] = akp - s * (akq + rho * akp);
                    w[idx_kq] = akq + s * (akp - rho * akq);
                }
                if q + 1 < n {
                    let (top, bottom) = w.split_at_mut(q * n);
                    let row_p = &mut top[p * n + q + 1..p * n + n];
                    let row_q = &mut bottom[q + 1..n];
                    givens_rot_unrolled4(row_p, row_q, s, rho);
                }

                // Update eigenvectors (contiguous rows p and q of qt) via 4x unrolled SIMD rotation.
                let (qt_top, qt_bottom) = qt.split_at_mut(q * n);
                let qt_p = &mut qt_top[p * n..(p + 1) * n];
                let qt_q = &mut qt_bottom[..n];
                givens_rot_unrolled4(qt_p, qt_q, s, rho);
            }
        }
        sweeps += 1;
        off_norm = compute_off_norm(&w[..n * n], n);
    }

    if off_norm > target {
        return Err(FactorError::ConvergenceFailure {
            algorithm: "Cyclic Jacobi".to_string(),
            max_iter: config.max_iter,
            residual: off_norm,
            tolerance: target,
        });
    }

    // Sort eigenpairs descending by eigenvalue.
    for (i, slot) in order[..n].iter_mut().enumerate() {
        *slot = i;
    }
    order[..n].sort_by(|&i, &j| {
        let li = w[i * n + i];
        let lj = w[j * n + j];
        lj.total_cmp(&li)
    });

    for (col_out, &src) in order[..n].iter().enumerate() {
        evals_out[col_out] = w[src * n + src];
        let src_off = src * n;
        for row in 0..n {
            q_out[row * n + col_out] = qt[src_off + row];
        }
    }
    normalize_eigenvector_signs_slice(&mut q_out[..n * n], n, n);

    Ok((sweeps, off_norm))
}

/// Exact full-spectrum Cyclic Jacobi symmetric eigensolver.
pub fn symmetric_eigen_jacobi(a: &Matrix, config: &EigenConfig) -> Result<EigenDecomposition> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "symmetric_eigen_jacobi",
            "non-empty square symmetric matrix",
            format!("{}x{}", a.nrows(), a.ncols()),
        ));
    }
    let mut w = vec![0.0_f64; n * n];
    let mut qt = vec![0.0_f64; n * n];
    let mut order = vec![0usize; n];
    let mut eigenvalues = vec![0.0_f64; n];
    let mut q_data = vec![0.0_f64; n * n];
    let (iterations, residual) = symmetric_eigen_jacobi_into(
        a.as_slice(),
        n,
        config,
        &mut w,
        &mut qt,
        &mut order,
        &mut eigenvalues,
        &mut q_data,
    )?;

    Ok(EigenDecomposition {
        eigenvalues,
        eigenvectors: Matrix::from_vec(n, n, q_data)?,
        iterations,
        residual,
    })
}

fn compute_off_norm(w: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..(n - 1) {
        let row_off = i * n;
        sum += sum_sq_unrolled4(&w[row_off + i + 1..row_off + n]);
    }
    if sum.is_finite() && sum >= 1e-280 {
        return (2.0 * sum).sqrt();
    }
    let mut max_abs = 0.0_f64;
    for i in 0..(n - 1) {
        let row_off = i * n;
        for j in (i + 1)..n {
            let a = w[row_off + j].abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv = 1.0 / max_abs;
    let mut scaled_sum = 0.0_f64;
    for i in 0..(n - 1) {
        let row_off = i * n;
        for j in (i + 1)..n {
            let s = w[row_off + j] * inv;
            scaled_sum += s * s;
        }
    }
    max_abs * (2.0 * scaled_sum).sqrt()
}

/// 4-row register-tiled symmetric matrix-vector multiply $y = A x$ writing into `y`.
fn sym_matvec_rows(a_data: &[f64], n: usize, x: &[f64], row_start: usize, y_chunk: &mut [f64]) {
    let chunk_rows = y_chunk.len();
    let mut local_i = 0usize;
    while local_i + 4 <= chunk_rows {
        let i = row_start + local_i;
        let r0 = &a_data[i * n..(i + 1) * n];
        let r1 = &a_data[(i + 1) * n..(i + 2) * n];
        let r2 = &a_data[(i + 2) * n..(i + 3) * n];
        let r3 = &a_data[(i + 3) * n..(i + 4) * n];
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        for (p, &xp) in x[..n].iter().enumerate() {
            s0 += r0[p] * xp;
            s1 += r1[p] * xp;
            s2 += r2[p] * xp;
            s3 += r3[p] * xp;
        }
        y_chunk[local_i] = s0;
        y_chunk[local_i + 1] = s1;
        y_chunk[local_i + 2] = s2;
        y_chunk[local_i + 3] = s3;
        local_i += 4;
    }
    while local_i < chunk_rows {
        let i = row_start + local_i;
        y_chunk[local_i] = dot_unrolled4(&a_data[i * n..(i + 1) * n], x);
        local_i += 1;
    }
}

/// Parallel or serial symmetric matrix-vector multiply $y = A x$ writing into caller-supplied `y`.
fn sym_matvec_into(a: &Matrix, x: &[f64], y: &mut [f64], parallel: bool) {
    let n = a.nrows();
    let a_data = a.as_slice();
    // Only spawn worker threads when n*n >= ~4M mul-adds so small matrices avoid spawn overhead.
    let n_threads = if parallel && n >= 2048 {
        worker_count().min(n.div_ceil(128)).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        sym_matvec_rows(a_data, n, x, 0, &mut y[..n]);
    } else {
        let rows_per_chunk = n.div_ceil(n_threads).div_ceil(4) * 4;
        thread::scope(|scope| {
            for (chunk_idx, y_chunk) in y[..n].chunks_mut(rows_per_chunk).enumerate() {
                let row_start = chunk_idx * rows_per_chunk;
                scope.spawn(move || {
                    sym_matvec_rows(a_data, n, x, row_start, y_chunk);
                });
            }
        });
    }
}

/// Kahan-Parlett double Classical Gram-Schmidt (CGS2) orthogonalization of `w` (length `n`)
/// against flat row-major `basis_flat[0..count * n]`, using 4-row tiled dot products
/// for cache locality and returning `||w||_2`.
fn double_mgs_flat(w: &mut [f64], basis_flat: &[f64], n: usize, count: usize) -> f64 {
    if count == 0 {
        return vec_norm_scaled(w);
    }
    let mut h_stack = [0.0_f64; 128];
    let mut h_heap = Vec::new();
    let h: &mut [f64] = if count <= h_stack.len() {
        &mut h_stack[..count]
    } else {
        h_heap.resize(count, 0.0);
        &mut h_heap
    };

    for _pass in 0..2 {
        let mut j = 0usize;
        while j + 4 <= count {
            let q0 = &basis_flat[j * n..(j + 1) * n];
            let q1 = &basis_flat[(j + 1) * n..(j + 2) * n];
            let q2 = &basis_flat[(j + 2) * n..(j + 3) * n];
            let q3 = &basis_flat[(j + 3) * n..(j + 4) * n];
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            for (p, &wp) in w[..n].iter().enumerate() {
                s0 += q0[p] * wp;
                s1 += q1[p] * wp;
                s2 += q2[p] * wp;
                s3 += q3[p] * wp;
            }
            h[j] = s0;
            h[j + 1] = s1;
            h[j + 2] = s2;
            h[j + 3] = s3;
            j += 4;
        }
        while j < count {
            h[j] = dot_unrolled4(&basis_flat[j * n..(j + 1) * n], w);
            j += 1;
        }

        let mut j = 0usize;
        while j + 4 <= count {
            let q0 = &basis_flat[j * n..(j + 1) * n];
            let q1 = &basis_flat[(j + 1) * n..(j + 2) * n];
            let q2 = &basis_flat[(j + 2) * n..(j + 3) * n];
            let q3 = &basis_flat[(j + 3) * n..(j + 4) * n];
            let h0 = h[j];
            let h1 = h[j + 1];
            let h2 = h[j + 2];
            let h3 = h[j + 3];
            for (p, wp) in w[..n].iter_mut().enumerate() {
                *wp -= h0 * q0[p] + h1 * q1[p] + h2 * q2[p] + h3 * q3[p];
            }
            j += 4;
        }
        while j < count {
            axpy_unrolled4(w, -h[j], &basis_flat[j * n..(j + 1) * n]);
            j += 1;
        }
    }
    vec_norm_scaled(w)
}

/// Draw a deterministic unit vector into `out` (length `n`) orthogonal to `basis_flat[0..count * n]`.
fn random_orthogonal_unit_into(
    out: &mut [f64],
    basis_flat: &[f64],
    n: usize,
    count: usize,
    rng: &mut Rng,
) {
    for _attempt in 0..8 {
        for v in out[..n].iter_mut() {
            *v = rng.next_normal();
        }
        let norm = double_mgs_flat(&mut out[..n], basis_flat, n, count);
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for x in out[..n].iter_mut() {
                *x *= inv;
            }
            return;
        }
    }
    for e_idx in 0..n {
        out[..n].fill(0.0);
        out[e_idx] = 1.0;
        let norm = double_mgs_flat(&mut out[..n], basis_flat, n, count);
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for x in out[..n].iter_mut() {
                *x *= inv;
            }
            return;
        }
    }
    out[..n].fill(0.0);
}

/// Top-$k$ Thick-Restart Symmetric Lanczos eigensolver with Kahan-Parlett
/// double reorthogonalization (Wu & Simon 2000).
pub fn symmetric_eigen_lanczos(
    a: &Matrix,
    k: usize,
    config: &EigenConfig,
) -> Result<EigenDecomposition> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "symmetric_eigen_lanczos",
            "non-empty square symmetric matrix",
            format!("{}x{}", a.nrows(), a.ncols()),
        ));
    }
    if k == 0 || k > n {
        return Err(FactorError::invalid_parameter(
            "k",
            format!("{k}"),
            format!("must satisfy 1 <= k <= {n}"),
        ));
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "tol",
            format!("{}", config.tol),
            "must be finite and strictly positive",
        ));
    }
    if config.max_iter == 0 {
        return Err(FactorError::invalid_parameter(
            "max_iter",
            "0",
            "must be at least 1",
        ));
    }
    a.validate_finite("symmetric_eigen_lanczos")?;

    // For tiny matrices or full-spectrum requests, Jacobi is exact and faster.
    if n <= 3 || k >= n {
        let full = symmetric_eigen_jacobi(a, config)?;
        let eigenvalues = full.eigenvalues[..k].to_vec();
        let full_q = full.eigenvectors.as_slice();
        let mut q_data = Vec::with_capacity(n * k);
        for i in 0..n {
            for j in 0..k {
                q_data.push(full_q[i * n + j]);
            }
        }
        return Ok(EigenDecomposition {
            eigenvalues,
            eigenvectors: Matrix::from_vec(n, k, q_data)?,
            iterations: full.iterations,
            residual: full.residual,
        });
    }

    let norm_a = a.frobenius_norm();
    if norm_a == 0.0 {
        let mut q_data = vec![0.0_f64; n * k];
        for j in 0..k {
            q_data[j * k + j] = 1.0;
        }
        return Ok(EigenDecomposition {
            eigenvalues: vec![0.0; k],
            eigenvectors: Matrix::from_vec(n, k, q_data)?,
            iterations: 0,
            residual: 0.0,
        });
    }

    // Verify approximate symmetry (consistent with Cyclic Jacobi).
    let a_slice = a.as_slice();
    let sym_tol = 1e-6 * norm_a;
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (a_slice[i * n + j] - a_slice[j * n + i]).abs();
            if diff > sym_tol {
                return Err(FactorError::invalid_parameter(
                    "a",
                    format!("asymmetry {diff:.3e} at ({i}, {j})"),
                    "symmetric_eigen_lanczos requires a symmetric matrix",
                ));
            }
        }
    }

    // Choose Krylov subspace size m with k < m <= n.
    let default_m = (2 * k + 16).max(40);
    let m = config
        .lanczos_subspace
        .unwrap_or(default_m)
        .max(k + 2)
        .min(n);

    let mut rng = Rng::seed_from_u64(config.seed);
    // Flat Krylov basis buffers (m vectors of length n) and reusable workspaces — zero inner-loop allocations.
    let mut basis_flat = vec![0.0_f64; m * n];
    let mut new_basis_flat = vec![0.0_f64; m * n];
    let mut w_buf = vec![0.0_f64; n];
    let mut q_next = vec![0.0_f64; n];
    random_orthogonal_unit_into(&mut w_buf, &basis_flat, n, 0, &mut rng);
    basis_flat[..n].copy_from_slice(&w_buf);

    let mut h_mat = vec![0.0_f64; m * m];
    let mut h_jac_w = vec![0.0_f64; m * m];
    let mut h_jac_qt = vec![0.0_f64; m * m];
    let mut h_jac_order = vec![0usize; m];
    let mut h_evals = vec![0.0_f64; m];
    let mut s_data = vec![0.0_f64; m * m];
    let mut start_j = 0usize;
    let mut restart_couplings: Vec<f64> = Vec::with_capacity(m);
    let jacobi_cfg = EigenConfig {
        tol: 1e-14,
        max_iter: 120,
        lanczos_subspace: None,
        seed: config.seed,
        parallel: false,
    };

    let inv_tol = 1e-13 * norm_a;
    let mut last_residual = f64::INFINITY;

    for cycle in 1..=config.max_iter {
        let mut beta_last = 0.0_f64;
        q_next.fill(0.0);

        for j in start_j..m {
            sym_matvec_into(
                a,
                &basis_flat[j * n..(j + 1) * n],
                &mut w_buf,
                config.parallel,
            );

            if j == start_j && start_j > 0 {
                // Subtract restart couplings from the thick-restarted Ritz vectors.
                for (i, &gamma_i) in restart_couplings.iter().enumerate() {
                    axpy_unrolled4(&mut w_buf, -gamma_i, &basis_flat[i * n..(i + 1) * n]);
                }
            } else if j > start_j {
                let beta_prev = h_mat[(j - 1) * m + j];
                if beta_prev != 0.0 {
                    axpy_unrolled4(&mut w_buf, -beta_prev, &basis_flat[(j - 1) * n..j * n]);
                }
            }

            let alpha_j = dot_unrolled4(&basis_flat[j * n..(j + 1) * n], &w_buf);
            h_mat[j * m + j] = alpha_j;
            axpy_unrolled4(&mut w_buf, -alpha_j, &basis_flat[j * n..(j + 1) * n]);

            // Full Kahan-Parlett double Modified Gram-Schmidt reorthogonalization.
            let beta_j = double_mgs_flat(&mut w_buf, &basis_flat, n, j + 1);

            if j + 1 < m {
                if beta_j <= inv_tol {
                    h_mat[j * m + (j + 1)] = 0.0;
                    h_mat[(j + 1) * m + j] = 0.0;
                    random_orthogonal_unit_into(&mut w_buf, &basis_flat, n, j + 1, &mut rng);
                    basis_flat[(j + 1) * n..(j + 2) * n].copy_from_slice(&w_buf);
                } else {
                    h_mat[j * m + (j + 1)] = beta_j;
                    h_mat[(j + 1) * m + j] = beta_j;
                    let inv_b = 1.0 / beta_j;
                    for (dst, &wv) in basis_flat[(j + 1) * n..(j + 2) * n]
                        .iter_mut()
                        .zip(w_buf.iter())
                    {
                        *dst = wv * inv_b;
                    }
                }
            } else {
                beta_last = beta_j;
                if beta_j > inv_tol {
                    let inv_b = 1.0 / beta_j;
                    for (dst, &wv) in q_next.iter_mut().zip(w_buf.iter()) {
                        *dst = wv * inv_b;
                    }
                } else {
                    beta_last = 0.0;
                    random_orthogonal_unit_into(&mut q_next, &basis_flat, n, m, &mut rng);
                }
            }
        }

        // Diagonalize projected m x m matrix H_m in-place (zero allocations per cycle).
        let h_norm = vec_norm_scaled(&h_mat);
        let _ = symmetric_eigen_jacobi_into(
            &h_mat,
            m,
            &jacobi_cfg,
            &mut h_jac_w,
            &mut h_jac_qt,
            &mut h_jac_order,
            &mut h_evals,
            &mut s_data,
        )?;

        // Exact Ritz residual norm for top-k pairs: |beta_m| * |s_{m-1, i}|.
        let mut max_res = 0.0_f64;
        for i in 0..k {
            let res_i = (beta_last * s_data[(m - 1) * m + i]).abs();
            if res_i > max_res {
                max_res = res_i;
            }
        }
        last_residual = max_res;

        let target = config.tol * h_norm.max(norm_a);
        if max_res <= target || m == n {
            let eigenvalues = h_evals[..k].to_vec();
            // Accumulate columns first into w_buf via sequential 4x-unrolled AXPY, then scatter to n x k.
            let mut q_data = vec![0.0_f64; n * k];
            for col in 0..k {
                w_buf.fill(0.0);
                for j in 0..m {
                    axpy_unrolled4(
                        &mut w_buf,
                        s_data[j * m + col],
                        &basis_flat[j * n..(j + 1) * n],
                    );
                }
                for row in 0..n {
                    q_data[row * k + col] = w_buf[row];
                }
            }
            let mut eigenvectors = Matrix::from_vec(n, k, q_data)?;
            normalize_eigenvector_signs(&mut eigenvectors);
            return Ok(EigenDecomposition {
                eigenvalues,
                eigenvectors,
                iterations: cycle,
                residual: max_res,
            });
        }

        // Thick restart: retain top r Ritz pairs in flat new_basis_flat (Wu & Simon 2000).
        let r = (k + 6).max(2 * k).min(m.saturating_sub(2)).max(k);
        new_basis_flat[..(r + 1) * n].fill(0.0);
        for col in 0..r {
            w_buf.fill(0.0);
            for j in 0..m {
                axpy_unrolled4(
                    &mut w_buf,
                    s_data[j * m + col],
                    &basis_flat[j * n..(j + 1) * n],
                );
            }
            let norm_u = double_mgs_flat(&mut w_buf, &new_basis_flat, n, col);
            if norm_u > 0.0 {
                let inv_u = 1.0 / norm_u;
                for x in &mut w_buf {
                    *x *= inv_u;
                }
            }
            new_basis_flat[col * n..(col + 1) * n].copy_from_slice(&w_buf);
        }

        // Ensure q_next is strictly orthogonal to retained Ritz vectors.
        let norm_qn = double_mgs_flat(&mut q_next, &new_basis_flat, n, r);
        if norm_qn > 1e-12 {
            let inv_qn = 1.0 / norm_qn;
            for x in &mut q_next {
                *x *= inv_qn;
            }
        } else {
            random_orthogonal_unit_into(&mut q_next, &new_basis_flat, n, r, &mut rng);
            beta_last = 0.0;
        }
        new_basis_flat[r * n..(r + 1) * n].copy_from_slice(&q_next);

        // Assemble restarted arrowhead prefix in H_m.
        h_mat.fill(0.0);
        restart_couplings.clear();
        for i in 0..r {
            h_mat[i * m + i] = h_evals[i];
            let gamma_i = beta_last * s_data[(m - 1) * m + i];
            h_mat[i * m + r] = gamma_i;
            h_mat[r * m + i] = gamma_i;
            restart_couplings.push(gamma_i);
        }

        std::mem::swap(&mut basis_flat, &mut new_basis_flat);
        start_j = r;
    }

    Err(FactorError::ConvergenceFailure {
        algorithm: "Thick-Restart Symmetric Lanczos".to_string(),
        max_iter: config.max_iter,
        residual: last_residual,
        tolerance: config.tol * norm_a,
    })
}

/// Thin SVD $A = U \operatorname{diag}(\sigma) V'$ via dual symmetric eigendecomposition.
pub fn thin_svd(a: &Matrix, config: &EigenConfig) -> Result<SvdDecomposition> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "thin_svd",
            "non-empty matrix",
            format!("{m}x{n}"),
        ));
    }
    a.validate_finite("thin_svd")?;

    let mut rng = Rng::seed_from_u64(config.seed ^ 0xA5A5_5A5A);

    if m >= n {
        let g = gram_ata_scaled(a, 1.0, config.parallel)?;
        let eig = symmetric_eigen_jacobi(&g, config)?;
        let v = eig.eigenvectors;
        let singular_values: Vec<f64> = eig
            .eigenvalues
            .iter()
            .map(|&lam| if lam > 0.0 { lam.sqrt() } else { 0.0 })
            .collect();
        let s_max = singular_values.first().copied().unwrap_or(0.0);
        let tol = 1e-13 * s_max;

        let av = matmul(a, &v, config.parallel)?;
        let av_data = av.as_slice();
        let mut u_cols_flat = vec![0.0_f64; n * m];
        let mut col_buf = vec![0.0_f64; m];

        for (j, &s) in singular_values.iter().enumerate() {
            if s_max > 0.0 && s > tol {
                let inv_s = 1.0 / s;
                for i in 0..m {
                    col_buf[i] = av_data[i * n + j] * inv_s;
                }
                let norm = double_mgs_flat(&mut col_buf, &u_cols_flat, m, j);
                if norm > 1e-12 {
                    let inv_n = 1.0 / norm;
                    for x in &mut col_buf {
                        *x *= inv_n;
                    }
                } else {
                    random_orthogonal_unit_into(&mut col_buf, &u_cols_flat, m, j, &mut rng);
                }
            } else {
                random_orthogonal_unit_into(&mut col_buf, &u_cols_flat, m, j, &mut rng);
            }
            let norm = sum_sq_unrolled4(&col_buf).sqrt();
            if norm > 0.0 {
                let inv_n = 1.0 / norm;
                for x in &mut col_buf {
                    *x *= inv_n;
                }
            }
            u_cols_flat[j * m..(j + 1) * m].copy_from_slice(&col_buf);
        }

        let mut u_data = vec![0.0_f64; m * n];
        for j in 0..n {
            let col_slice = &u_cols_flat[j * m..(j + 1) * m];
            for i in 0..m {
                u_data[i * n + j] = col_slice[i];
            }
        }
        let u = Matrix::from_vec(m, n, u_data)?;
        Ok(SvdDecomposition {
            u,
            singular_values,
            v,
        })
    } else {
        let g = gram_aat_scaled(a, 1.0, config.parallel)?;
        let eig = symmetric_eigen_jacobi(&g, config)?;
        let u = eig.eigenvectors;
        let singular_values: Vec<f64> = eig
            .eigenvalues
            .iter()
            .map(|&lam| if lam > 0.0 { lam.sqrt() } else { 0.0 })
            .collect();
        let s_max = singular_values.first().copied().unwrap_or(0.0);
        let tol = 1e-13 * s_max;

        let at = a.transpose();
        let atu = matmul(&at, &u, config.parallel)?;
        let atu_data = atu.as_slice();
        let mut v_cols_flat = vec![0.0_f64; m * n];
        let mut col_buf = vec![0.0_f64; n];

        for (j, &s) in singular_values.iter().enumerate() {
            if s_max > 0.0 && s > tol {
                let inv_s = 1.0 / s;
                for i in 0..n {
                    col_buf[i] = atu_data[i * m + j] * inv_s;
                }
                let norm = double_mgs_flat(&mut col_buf, &v_cols_flat, n, j);
                if norm > 1e-12 {
                    let inv_n = 1.0 / norm;
                    for x in &mut col_buf {
                        *x *= inv_n;
                    }
                } else {
                    random_orthogonal_unit_into(&mut col_buf, &v_cols_flat, n, j, &mut rng);
                }
            } else {
                random_orthogonal_unit_into(&mut col_buf, &v_cols_flat, n, j, &mut rng);
            }
            let norm = sum_sq_unrolled4(&col_buf).sqrt();
            if norm > 0.0 {
                let inv_n = 1.0 / norm;
                for x in &mut col_buf {
                    *x *= inv_n;
                }
            }
            v_cols_flat[j * n..(j + 1) * n].copy_from_slice(&col_buf);
        }

        let mut v_data = vec![0.0_f64; n * m];
        for j in 0..m {
            let col_slice = &v_cols_flat[j * n..(j + 1) * n];
            for i in 0..n {
                v_data[i * m + j] = col_slice[i];
            }
        }
        let v = Matrix::from_vec(n, m, v_data)?;
        Ok(SvdDecomposition {
            u,
            singular_values,
            v,
        })
    }
}

/// Compute the inverse $A^{-1}$ of an SPD matrix from its [`CholeskyFactor`].
pub fn cholesky_inverse(chol: &CholeskyFactor) -> Result<Matrix> {
    let n = chol.lower.nrows();
    cholesky_solve(chol, &Matrix::identity(n))
}

/// Compute the log-determinant $\ln \det(A) = 2 \sum_{i=1}^n \ln L_{i,i}$ of an SPD matrix.
pub fn cholesky_log_det(chol: &CholeskyFactor) -> Result<f64> {
    let n = chol.lower.nrows();
    if n != chol.lower.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "cholesky_log_det",
            "non-empty square Cholesky factor",
            format!("{}x{}", chol.lower.nrows(), chol.lower.ncols()),
        ));
    }
    let l = chol.lower.as_slice();
    let mut terms = Vec::with_capacity(n);
    for i in 0..n {
        let diag = l[i * n + i];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(FactorError::not_positive_definite("cholesky_log_det", diag));
        }
        terms.push(diag.ln());
    }
    Ok(2.0 * neumaier_sum(&terms))
}

/// Compute the inverse $A^{-1}$ of a general nonsingular square matrix via partial-pivoting LU.
pub fn matrix_inverse(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 {
        return Err(FactorError::dimension_mismatch(
            "matrix_inverse",
            "non-empty square matrix",
            format!("{}x{}", a.nrows(), a.ncols()),
        ));
    }
    let factor = lu_decompose(a)?;
    lu_solve_factored(&factor, &Matrix::identity(n))
}

/// Solve Tikhonov-regularized (ridge) least squares
/// $\min_B \|Y - X B\|_F^2 + \lambda \|D B\|_F^2$,
/// where $D = I_p$ (or $D = \operatorname{diag}(0, 1, \dots, 1)$ when `unpenalized_first_col = true`).
pub fn ridge_solve(
    x: &Matrix,
    y: &Matrix,
    penalty: f64,
    unpenalized_first_col: bool,
) -> Result<Matrix> {
    if x.nrows() != y.nrows() {
        return Err(FactorError::dimension_mismatch(
            "ridge_solve",
            format!("X and Y with matching rows (X has {})", x.nrows()),
            format!("Y has {} rows", y.nrows()),
        ));
    }
    if !penalty.is_finite() || penalty < 0.0 {
        return Err(FactorError::invalid_parameter(
            "penalty",
            format!("{penalty}"),
            "ridge penalty must be finite and non-negative",
        ));
    }
    if penalty == 0.0 {
        return Ok(ols_solve(x, y)?.coefficients);
    }
    let p = x.ncols();
    let m = y.ncols();
    if p == 0 || m == 0 || x.nrows() == 0 {
        return Err(FactorError::dimension_mismatch(
            "ridge_solve",
            "non-empty X and Y",
            format!("X: {}x{p}, Y: {}x{m}", x.nrows(), y.nrows()),
        ));
    }
    let mut xtx = gram_ata_scaled(x, 1.0, false)?;
    let start_col = usize::from(unpenalized_first_col);
    let xtx_s = xtx.as_mut_slice();
    for j in start_col..p {
        xtx_s[j * p + j] += penalty;
    }
    let xt = x.transpose();
    let xty = matmul(&xt, y, false)?;
    match cholesky(&xtx) {
        Ok(chol) => cholesky_solve(&chol, &xty),
        Err(FactorError::NotPositiveDefinite { .. }) => lu_solve(&xtx, &xty),
        Err(e) => Err(e),
    }
}

/// Warm-started Rayleigh-Ritz Simultaneous Subspace Iteration for extracting the
/// top-$k$ eigenpairs of a symmetric matrix $A \in \mathbb{R}^{n \times n}$.
///
/// Converges in 1–3 iterations when initialized near the target invariant subspace
/// (e.g., across consecutive Stock-Watson EM steps).
pub(crate) fn top_k_symmetric_subspace(
    a: &Matrix,
    k: usize,
    warm_basis: Option<&Matrix>,
    tol: f64,
    max_iter: usize,
    parallel: bool,
) -> Result<(Vec<f64>, Matrix)> {
    let n = a.nrows();
    if k >= n || n <= 16 {
        let cfg = EigenConfig {
            tol: tol.min(1e-13),
            max_iter: 120,
            lanczos_subspace: None,
            seed: 0x51B5_9ACE,
            parallel,
        };
        let eig = symmetric_eigen_jacobi(a, &cfg)?;
        let evals = eig.eigenvalues[..k].to_vec();
        let src = eig.eigenvectors.as_slice();
        let mut q_data = Vec::with_capacity(n * k);
        for i in 0..n {
            for j in 0..k {
                q_data.push(src[i * n + j]);
            }
        }
        return Ok((evals, Matrix::from_vec(n, k, q_data)?));
    }

    let q_dim = (k + 6).max(2 * k).min(n);
    let mut rng = Rng::seed_from_u64(0x51B5_9ACE_2026);
    let mut q_mat = {
        let mut init_data = vec![0.0_f64; n * q_dim];
        let warm_cols = match warm_basis {
            Some(wb) if wb.nrows() == n => wb.ncols().min(q_dim),
            _ => 0,
        };
        if let Some(wb) = warm_basis {
            if warm_cols > 0 {
                let wb_s = wb.as_slice();
                let wb_c = wb.ncols();
                for i in 0..n {
                    for j in 0..warm_cols {
                        init_data[i * q_dim + j] = wb_s[i * wb_c + j];
                    }
                }
            }
        }
        for i in 0..n {
            for j in warm_cols..q_dim {
                init_data[i * q_dim + j] = rng.next_normal();
            }
        }
        qr_decompose(&Matrix::from_vec(n, q_dim, init_data)?)?.q
    };

    let norm_a = a.frobenius_norm();
    if norm_a == 0.0 {
        let mut q_data = vec![0.0_f64; n * k];
        for j in 0..k {
            q_data[j * k + j] = 1.0;
        }
        return Ok((vec![0.0; k], Matrix::from_vec(n, k, q_data)?));
    }
    let target = tol * norm_a;
    let jac_cfg = EigenConfig {
        tol: 1e-14,
        max_iter: 120,
        lanczos_subspace: None,
        seed: 0x51B5,
        parallel: false,
    };

    let mut evals_out = vec![0.0_f64; k];
    for _iter in 0..max_iter.max(1) {
        let y = matmul(a, &q_mat, parallel)?;
        let q_orth = qr_decompose(&y)?.q;
        let aq = matmul(a, &q_orth, parallel)?;
        let qt = q_orth.transpose();
        let mut h = matmul(&qt, &aq, false)?;
        // Enforce exact symmetry on small q_dim x q_dim Rayleigh quotient.
        let h_s = h.as_mut_slice();
        for i in 0..q_dim {
            for j in (i + 1)..q_dim {
                let sym = 0.5 * (h_s[i * q_dim + j] + h_s[j * q_dim + i]);
                h_s[i * q_dim + j] = sym;
                h_s[j * q_dim + i] = sym;
            }
        }
        let eig_h = symmetric_eigen_jacobi(&h, &jac_cfg)?;
        q_mat = matmul(&q_orth, &eig_h.eigenvectors, parallel)?;
        let av = matmul(&aq, &eig_h.eigenvectors, parallel)?;

        // Check residual on top-k Ritz pairs: max_{j < k} ||A v_j - theta_j v_j||_2.
        let q_s = q_mat.as_slice();
        let av_s = av.as_slice();
        let mut max_res = 0.0_f64;
        for j in 0..k {
            let theta = eig_h.eigenvalues[j];
            evals_out[j] = theta;
            let mut res_sq = 0.0;
            for i in 0..n {
                let d = av_s[i * q_dim + j] - theta * q_s[i * q_dim + j];
                res_sq += d * d;
            }
            let res = res_sq.sqrt();
            if res > max_res {
                max_res = res;
            }
        }
        if max_res <= target {
            let mut out_q = Vec::with_capacity(n * k);
            for i in 0..n {
                for j in 0..k {
                    out_q.push(q_s[i * q_dim + j]);
                }
            }
            let mut q_k = Matrix::from_vec(n, k, out_q)?;
            normalize_eigenvector_signs(&mut q_k);
            return Ok((evals_out, q_k));
        }
    }

    // Fallback to exact symmetric_eigen if subspace iteration did not hit tolerance.
    let fallback = symmetric_eigen(
        a,
        k,
        EigenSolverMethod::Auto,
        &EigenConfig {
            tol: tol.min(1e-13),
            parallel,
            ..EigenConfig::default()
        },
    )?;
    Ok((fallback.eigenvalues, fallback.eigenvectors))
}

/// Compressed Sparse Row (CSR) matrix for sparse characteristic / dummy designs.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_ind: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Construct a validated [`CsrMatrix`] from CSR triplets `(row_ptr, col_ind, values)`.
    pub fn new(
        rows: usize,
        cols: usize,
        row_ptr: Vec<usize>,
        col_ind: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        if row_ptr.len() != rows + 1 {
            return Err(FactorError::dimension_mismatch(
                "CsrMatrix::new",
                format!("row_ptr length {}", rows + 1),
                format!("length {}", row_ptr.len()),
            ));
        }
        if col_ind.len() != values.len() {
            return Err(FactorError::dimension_mismatch(
                "CsrMatrix::new",
                format!("col_ind length {}", values.len()),
                format!("length {}", col_ind.len()),
            ));
        }
        if row_ptr[0] != 0 || row_ptr[rows] != values.len() {
            return Err(FactorError::invalid_parameter(
                "row_ptr",
                format!("first={}, last={}", row_ptr[0], row_ptr[rows]),
                format!("must start at 0 and end at nnz ({})", values.len()),
            ));
        }
        for r in 0..rows {
            if row_ptr[r] > row_ptr[r + 1] {
                return Err(FactorError::invalid_parameter(
                    "row_ptr",
                    format!("row_ptr[{r}] > row_ptr[{}]", r + 1),
                    "row_ptr must be non-decreasing",
                ));
            }
            for idx in row_ptr[r]..row_ptr[r + 1] {
                if col_ind[idx] >= cols {
                    return Err(FactorError::dimension_mismatch(
                        "CsrMatrix::new",
                        format!("column index < {cols}"),
                        format!("column {}", col_ind[idx]),
                    ));
                }
                if !values[idx].is_finite() {
                    return Err(FactorError::non_finite(
                        "CsrMatrix::new",
                        r,
                        col_ind[idx],
                        values[idx],
                    ));
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_ind,
            values,
        })
    }

    /// Convert a dense [`Matrix`] into CSR format, dropping entries with $|A_{ij}| \le \text{drop\_tol}$.
    pub fn from_dense(dense: &Matrix, drop_tol: f64) -> Result<Self> {
        let rows = dense.nrows();
        let cols = dense.ncols();
        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        let s = dense.as_slice();
        for i in 0..rows {
            for j in 0..cols {
                let v = s[i * cols + j];
                if v.abs() > drop_tol {
                    col_ind.push(j);
                    values.push(v);
                }
            }
            row_ptr.push(values.len());
        }
        Self::new(rows, cols, row_ptr, col_ind, values)
    }

    /// Matrix dimensions `(nrows, ncols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Number of stored non-zero entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product $y = A x$ using Neumaier compensated row accumulation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(FactorError::dimension_mismatch(
                "CsrMatrix::matvec",
                format!("vector length {}", self.cols),
                format!("length {}", x.len()),
            ));
        }
        for (idx, &v) in x.iter().enumerate() {
            if !v.is_finite() {
                return Err(FactorError::non_finite("CsrMatrix::matvec", 0, idx, v));
            }
        }
        let mut y = vec![0.0_f64; self.rows];
        for (r, y_r) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            let mut comp = 0.0;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                let p = self.values[idx] * x[self.col_ind[idx]];
                let t = sum + p;
                if sum.abs() >= p.abs() {
                    comp += (sum - t) + p;
                } else {
                    comp += (p - t) + sum;
                }
                sum = t;
            }
            *y_r = sum + comp;
        }
        Ok(y)
    }

    /// Sparse transpose matrix-vector product $y = A' x$.
    pub fn transpose_matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.rows {
            return Err(FactorError::dimension_mismatch(
                "CsrMatrix::transpose_matvec",
                format!("vector length {}", self.rows),
                format!("length {}", x.len()),
            ));
        }
        for (idx, &v) in x.iter().enumerate() {
            if !v.is_finite() {
                return Err(FactorError::non_finite(
                    "CsrMatrix::transpose_matvec",
                    0,
                    idx,
                    v,
                ));
            }
        }
        let mut y = vec![0.0_f64; self.cols];
        for (r, &x_r) in x.iter().enumerate() {
            if x_r == 0.0 {
                continue;
            }
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                y[self.col_ind[idx]] += self.values[idx] * x_r;
            }
        }
        Ok(y)
    }
}

/// Configuration for BFGS quasi-Newton unconstrained minimization.
#[derive(Debug, Clone, Copy)]
pub struct BfgsConfig {
    /// Infinity-norm gradient tolerance $\|\nabla f(x)\|_\infty \le \text{grad\_tol}$.
    pub grad_tol: f64,
    /// Maximum BFGS outer iterations.
    pub max_iter: usize,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            grad_tol: 1e-10,
            max_iter: 500,
        }
    }
}

/// Result of BFGS unconstrained minimization.
#[derive(Debug, Clone)]
pub struct BfgsResult {
    /// Minimizer $x^* \in \mathbb{R}^d$.
    pub minimizer: Vec<f64>,
    /// Minimum objective value $f(x^*)$.
    pub objective: f64,
    /// Infinity norm of gradient at termination $\|\nabla f(x^*)\|_\infty$.
    pub grad_inf_norm: f64,
    /// Iterations executed.
    pub iterations: usize,
    /// Whether `grad_inf_norm <= grad_tol` was achieved.
    pub converged: bool,
}

/// Minimize a differentiable scalar function $f: \mathbb{R}^d \to \mathbb{R}$ via
/// BFGS quasi-Newton updates with Armijo backtracking line search.
///
/// `eval_fg(x)` must return `Ok((f(x), grad_f(x)))`.
pub fn bfgs_minimize<F>(
    initial_x: &[f64],
    config: &BfgsConfig,
    mut eval_fg: F,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let d = initial_x.len();
    if d == 0 {
        return Err(FactorError::insufficient_observations(
            1,
            0,
            "bfgs_minimize",
        ));
    }
    if !config.grad_tol.is_finite() || config.grad_tol <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "grad_tol",
            format!("{}", config.grad_tol),
            "must be finite and strictly positive",
        ));
    }
    for (i, &v) in initial_x.iter().enumerate() {
        if !v.is_finite() {
            return Err(FactorError::non_finite("bfgs_minimize", 0, i, v));
        }
    }

    let mut x = initial_x.to_vec();
    let (mut fx, mut gx) = eval_fg(&x)?;
    if !fx.is_finite() {
        return Err(FactorError::non_finite("bfgs_minimize::f", 0, 0, fx));
    }
    if gx.len() != d {
        return Err(FactorError::dimension_mismatch(
            "bfgs_minimize::grad",
            format!("length {d}"),
            format!("length {}", gx.len()),
        ));
    }
    for (i, &g) in gx.iter().enumerate() {
        if !g.is_finite() {
            return Err(FactorError::non_finite("bfgs_minimize::grad", 0, i, g));
        }
    }

    // Inverse Hessian approximation H_0 = I_d.
    let mut h_inv = vec![0.0_f64; d * d];
    for i in 0..d {
        h_inv[i * d + i] = 1.0;
    }

    let checked_inf_norm = |v: &[f64], ctx: &str| -> Result<f64> {
        let mut m = 0.0_f64;
        for (i, &val) in v.iter().enumerate() {
            if !val.is_finite() {
                return Err(FactorError::non_finite(ctx, 0, i, val));
            }
            let a = val.abs();
            if a > m {
                m = a;
            }
        }
        Ok(m)
    };
    let mut g_norm = checked_inf_norm(&gx, "bfgs_minimize::grad")?;
    if g_norm <= config.grad_tol {
        return Ok(BfgsResult {
            minimizer: x,
            objective: fx,
            grad_inf_norm: g_norm,
            iterations: 0,
            converged: true,
        });
    }

    // Preallocate workspace buffers outside the quasi-Newton loop.
    let mut x_cand = vec![0.0_f64; d];
    let mut p = vec![0.0_f64; d];
    let mut s = vec![0.0_f64; d];
    let mut y = vec![0.0_f64; d];
    let mut hy = vec![0.0_f64; d];
    let mut iters_done = 0usize;

    for iter in 1..=config.max_iter {
        iters_done = iter;
        // Search direction p = -H_inv * g.
        for i in 0..d {
            p[i] = -dot_unrolled4(&h_inv[i * d..(i + 1) * d], &gx);
        }
        let mut dir_deriv = dot_unrolled4(&gx, &p);
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            // Reset inverse Hessian to identity if numerical drift broke descent.
            h_inv.fill(0.0);
            for i in 0..d {
                h_inv[i * d + i] = 1.0;
                p[i] = -gx[i];
            }
            dir_deriv = -sum_sq_unrolled4(&gx);
        }

        // Armijo backtracking line search (BFGS curvature condition enforced before H_inv update).
        let c1 = 1e-4;
        let mut step = 1.0_f64;
        let mut accepted: Option<(f64, Vec<f64>)> = None;
        for _ls in 0..48 {
            for i in 0..d {
                x_cand[i] = x[i] + step * p[i];
            }
            if let Ok((f_new, g_new)) = eval_fg(&x_cand) {
                let g_ok = g_new.len() == d && g_new.iter().all(|v| v.is_finite());
                if f_new.is_finite() && g_ok && f_new <= fx + c1 * step * dir_deriv {
                    accepted = Some((f_new, g_new));
                    break;
                }
            }
            step *= 0.5;
        }

        let Some((f_next, g_next)) = accepted else {
            break;
        };

        for i in 0..d {
            s[i] = x_cand[i] - x[i];
            y[i] = g_next[i] - gx[i];
        }
        x.copy_from_slice(&x_cand);
        fx = f_next;
        gx = g_next;
        g_norm = checked_inf_norm(&gx, "bfgs_minimize::grad")?;
        if g_norm <= config.grad_tol {
            return Ok(BfgsResult {
                minimizer: x,
                objective: fx,
                grad_inf_norm: g_norm,
                iterations: iter,
                converged: true,
            });
        }

        // BFGS inverse Hessian update: H <- (I - rho s y') H (I - rho y s') + rho s s'.
        let sy = dot_unrolled4(&s, &y);
        let s_norm = sum_sq_unrolled4(&s).sqrt();
        let y_norm = sum_sq_unrolled4(&y).sqrt();
        if sy > 1e-14 * s_norm * y_norm {
            let rho = 1.0 / sy;
            for i in 0..d {
                hy[i] = dot_unrolled4(&h_inv[i * d..(i + 1) * d], &y);
            }
            let yhy = dot_unrolled4(&y, &hy);
            let scale_ss = rho * (1.0 + rho * yhy);
            for i in 0..d {
                for j in i..d {
                    let delta = scale_ss * s[i] * s[j] - rho * (s[i] * hy[j] + hy[i] * s[j]);
                    let val = h_inv[i * d + j] + delta;
                    h_inv[i * d + j] = val;
                    h_inv[j * d + i] = val;
                }
            }
        }
    }

    Ok(BfgsResult {
        minimizer: x,
        objective: fx,
        grad_inf_norm: g_norm,
        iterations: iters_done,
        converged: g_norm <= config.grad_tol,
    })
}
