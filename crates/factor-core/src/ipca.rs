//! Kelly, Pruitt & Su (2019, JFE) Instrumented Principal Components Analysis
//! (IPCA) via Alternating Least Squares (ALS) and wild residual bootstrap tests.

use std::thread;

use crate::error::{FactorError, Result};
use crate::linalg::{
    axpy_unrolled4, dot_unrolled4, neumaier_dot, neumaier_sum, qr_decompose_into,
    solve_spd_slice_in_place, sum_sq_unrolled4, symmetric_eigen_jacobi_into, worker_count,
    EigenConfig, Matrix, WelfordStats,
};
use crate::panel::EquityPanel;
use crate::rng::Rng;
use crate::stats::normal_two_sided_pvalue;

type PeriodManagedStats = (Vec<f64>, Matrix, usize, f64);

/// Reusable scratch buffers for `build_period_managed` (zero allocations across periods).
struct ManagedBuildScratch {
    active_rows: Vec<usize>,
    r_act: Vec<f64>,
    z_act: Vec<f64>,
    zt: Vec<f64>,
    rank_idx: Vec<usize>,
}

impl ManagedBuildScratch {
    fn new(n_assets: usize, l: usize) -> Self {
        Self {
            active_rows: Vec::with_capacity(n_assets),
            r_act: Vec::with_capacity(n_assets),
            z_act: vec![0.0_f64; n_assets * l],
            zt: vec![0.0_f64; l * n_assets],
            rank_idx: Vec::with_capacity(n_assets),
        }
    }
}

/// Reusable scratch buffers for updating one period's factor vector $f_t \in \mathbb{R}^K$.
struct FactorPeriodScratch {
    w_gb: Vec<f64>,
    h_k: Vec<f64>,
    chol_k: Vec<f64>,
    rhs_l: Vec<f64>,
    b_k: Vec<f64>,
}

impl FactorPeriodScratch {
    fn new(l: usize, k: usize) -> Self {
        Self {
            w_gb: vec![0.0_f64; l * k],
            h_k: vec![0.0_f64; k * k],
            chol_k: vec![0.0_f64; k * k],
            rhs_l: vec![0.0_f64; l],
            b_k: vec![0.0_f64; k],
        }
    }
}

/// Contiguous flat representation of [`ManagedPortfolios`] avoiding `Vec<Matrix>` indirection
/// and cloning during ALS iterations and parallel bootstrap draws.
struct ManagedFlat {
    /// Period-major managed returns: period `t` occupies `x_flat[t * l .. (t + 1) * l]`.
    x_flat: Vec<f64>,
    /// Contiguous weight moments: period `t` occupies `w_flat[t * l * l .. (t + 1) * l * l]`.
    w_flat: Vec<f64>,
    /// Period-major upper-triangular packed weight moments (`t x sym_l`, `sym_l = l*(l+1)/2`)
    /// so Kronecker normal equations stream sequentially through L2 cache.
    w_sym: Vec<f64>,
    /// Active asset counts cast to `f64` (length `t`).
    active_counts_f64: Vec<f64>,
    total_return_ss: f64,
    l: usize,
    t: usize,
}

impl ManagedFlat {
    fn from_managed(managed: &ManagedPortfolios) -> Result<Self> {
        let l = managed.returns.nrows();
        let t = managed.returns.ncols();
        if managed.weight_moments.len() != t || managed.active_counts.len() != t {
            return Err(FactorError::dimension_mismatch(
                "ManagedFlat::from_managed",
                format!("{t} periods in weight_moments and active_counts"),
                format!(
                    "weight_moments={}, active_counts={}",
                    managed.weight_moments.len(),
                    managed.active_counts.len()
                ),
            ));
        }
        let x_slice = managed.returns.as_slice();
        let mut x_flat = vec![0.0_f64; t * l];
        for period in 0..t {
            let dst = &mut x_flat[period * l..(period + 1) * l];
            for (row, slot) in dst.iter_mut().enumerate() {
                *slot = x_slice[row * t + period];
            }
        }
        let ll = l * l;
        let sym_l = l * (l + 1) / 2;
        let mut w_flat = vec![0.0_f64; t * ll];
        let mut w_sym = vec![0.0_f64; t * sym_l];
        for (period, w_mat) in managed.weight_moments.iter().enumerate() {
            if w_mat.nrows() != l || w_mat.ncols() != l {
                return Err(FactorError::dimension_mismatch(
                    "ManagedFlat::from_managed",
                    format!("{l}x{l} weight_moments[{period}]"),
                    format!("{}x{}", w_mat.nrows(), w_mat.ncols()),
                ));
            }
            let src = w_mat.as_slice();
            w_flat[period * ll..(period + 1) * ll].copy_from_slice(src);
            let sym_dst = &mut w_sym[period * sym_l..(period + 1) * sym_l];
            let mut idx = 0usize;
            for r in 0..l {
                for c in r..l {
                    sym_dst[idx] = src[r * l + c];
                    idx += 1;
                }
            }
        }
        let active_counts_f64: Vec<f64> = managed.active_counts.iter().map(|&c| c as f64).collect();
        Ok(Self {
            x_flat,
            w_flat,
            w_sym,
            active_counts_f64,
            total_return_ss: managed.total_return_ss,
            l,
            t,
        })
    }
}

/// Preallocated flat workspace reused across all ALS iterations and across all
/// bootstrap replications within a worker thread (zero inner-loop heap allocations).
struct IpcaWorkspace {
    gamma_beta: Vec<f64>,
    prev_gb: Vec<f64>,
    gb_tmp: Vec<f64>,
    gamma_alpha: Vec<f64>,
    prev_ga: Vec<f64>,
    factors: Vec<f64>,
    prev_f: Vec<f64>,
    f_tmp: Vec<f64>,
    g_x: Vec<f64>,
    gx_w: Vec<f64>,
    gx_qt: Vec<f64>,
    gx_order: Vec<usize>,
    gx_evals: Vec<f64>,
    gx_q: Vec<f64>,
    fp_scratch: FactorPeriodScratch,
    f_t_buf: Vec<f64>,
    a_full: Vec<f64>,
    b_full: Vec<f64>,
    ff_sym: Vec<f64>,
    a_sym_buf: Vec<f64>,
    f_tilde: Vec<f64>,
    chol_dim: Vec<f64>,
    gamma_vec: Vec<f64>,
    active_idx: Vec<usize>,
    a_sub: Vec<f64>,
    b_sub: Vec<f64>,
    chol_sub: Vec<f64>,
    sol_sub: Vec<f64>,
    qr_work: Vec<f64>,
    qr_refl: Vec<f64>,
    qr_refl_len: Vec<usize>,
    qr_col_dots: Vec<f64>,
    qr_q: Vec<f64>,
    qr_r: Vec<f64>,
    delta_k: Vec<f64>,
    mf: Vec<f64>,
    jac_w: Vec<f64>,
    jac_qt: Vec<f64>,
    jac_order: Vec<usize>,
    jac_evals: Vec<f64>,
    jac_u: Vec<f64>,
    theta: Vec<f64>,
    align_used: Vec<bool>,
}

impl IpcaWorkspace {
    fn new(l: usize, t: usize, k: usize, include_alpha: bool, zero_beta_row: bool) -> Self {
        let p = if include_alpha { k + 1 } else { k };
        let p_sym = p * (p + 1) / 2;
        let sym_l = l * (l + 1) / 2;
        let dim = l * p;
        let sub_dim = if zero_beta_row {
            dim.saturating_sub(k)
        } else {
            0
        };
        let ll = l * l;
        let kk = k * k;
        let lk = l * k;
        let kt = k * t;
        Self {
            gamma_beta: vec![0.0_f64; lk],
            prev_gb: vec![0.0_f64; lk],
            gb_tmp: vec![0.0_f64; lk],
            gamma_alpha: vec![0.0_f64; l],
            prev_ga: vec![0.0_f64; l],
            factors: vec![0.0_f64; kt],
            prev_f: vec![0.0_f64; kt],
            f_tmp: vec![0.0_f64; kt],
            g_x: vec![0.0_f64; ll],
            gx_w: vec![0.0_f64; ll],
            gx_qt: vec![0.0_f64; ll],
            gx_order: vec![0usize; l],
            gx_evals: vec![0.0_f64; l],
            gx_q: vec![0.0_f64; ll],
            fp_scratch: FactorPeriodScratch::new(l, k),
            f_t_buf: vec![0.0_f64; k],
            a_full: vec![0.0_f64; dim * dim],
            b_full: vec![0.0_f64; dim],
            ff_sym: vec![0.0_f64; p_sym * t],
            a_sym_buf: vec![0.0_f64; p_sym * sym_l],
            f_tilde: vec![0.0_f64; p],
            chol_dim: vec![0.0_f64; dim * dim],
            gamma_vec: vec![0.0_f64; dim],
            active_idx: vec![0usize; sub_dim],
            a_sub: vec![0.0_f64; sub_dim * sub_dim],
            b_sub: vec![0.0_f64; sub_dim],
            chol_sub: vec![0.0_f64; sub_dim * sub_dim],
            sol_sub: vec![0.0_f64; sub_dim],
            qr_work: vec![0.0_f64; lk],
            qr_refl: vec![0.0_f64; k * l],
            qr_refl_len: vec![0usize; k],
            qr_col_dots: vec![0.0_f64; k],
            qr_q: vec![0.0_f64; lk],
            qr_r: vec![0.0_f64; kk],
            delta_k: vec![0.0_f64; k],
            mf: vec![0.0_f64; kk],
            jac_w: vec![0.0_f64; kk],
            jac_qt: vec![0.0_f64; kk],
            jac_order: vec![0usize; k],
            jac_evals: vec![0.0_f64; k],
            jac_u: vec![0.0_f64; kk],
            theta: vec![0.0_f64; l],
            align_used: vec![false; k],
        }
    }
}

/// Cross-sectional characteristic transformation applied per period prior to IPCA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharacteristicTransform {
    /// Use raw supplied characteristics $Z_t$ unchanged.
    None,
    /// Cross-sectional rank mapped uniformly onto $[-0.5, 0.5]$ (KPS 2019 empirical convention;
    /// constant intercept columns are left untouched).
    CrossSectionalRank,
    /// Cross-sectional standardization to zero mean and unit variance per period.
    CrossSectionalZScore,
}

/// Wild bootstrap multiplier distribution (all centered at mean 0, variance 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WildBootstrapDist {
    /// Student-$t_5$ scaled by $\sqrt{3/5}$ to unit variance (KPS 2019 baseline).
    StudentT5,
    /// Rademacher $\{-1, +1\}$ with probability $1/2$ each.
    Rademacher,
    /// Mammen (1993) two-point distribution matching third moment.
    Mammen,
    /// Standard normal $\mathcal{N}(0, 1)$.
    StandardNormal,
}

/// Configuration for Kelly-Pruitt-Su (2019) IPCA estimation.
#[derive(Debug, Clone, Copy)]
pub struct IpcaConfig {
    /// Number of latent instrumented factors $K$.
    pub n_factors: usize,
    /// If `true`, estimate unrestricted IPCA with mispricing vector $\Gamma_\alpha \in \mathbb{R}^L$;
    /// if `false`, impose restricted zero-alpha pricing ($\Gamma_\alpha \equiv 0$).
    pub include_alpha: bool,
    /// Maximum ALS iterations (default `2000`).
    pub max_iter: usize,
    /// Convergence tolerance on $\max(\|\Delta \Gamma_\beta\|_\infty, \|\Delta \Gamma_\alpha\|_\infty, \|\Delta F\|_\infty)$ (default `1e-10`).
    pub tol: f64,
    /// Optional Tikhonov ridge penalty $\rho \ge 0$ on $\|\Gamma\|_F^2$ (default `0.0`).
    pub ridge_penalty: f64,
    /// Pre-estimation cross-sectional characteristic transform (default `None`).
    pub transform: CharacteristicTransform,
    /// Enable multi-core `std::thread::scope` across periods in managed-portfolio construction and ALS.
    pub parallel: bool,
}

impl IpcaConfig {
    /// Create a default restricted ($\Gamma_\alpha = 0$) IPCA configuration for $K$ factors.
    pub fn restricted(n_factors: usize) -> Self {
        Self {
            n_factors,
            include_alpha: false,
            max_iter: 2000,
            tol: 1e-10,
            ridge_penalty: 0.0,
            transform: CharacteristicTransform::None,
            parallel: true,
        }
    }

    /// Create a default unrestricted ($\Gamma_\alpha$ free) IPCA configuration for $K$ factors.
    pub fn unrestricted(n_factors: usize) -> Self {
        let mut cfg = Self::restricted(n_factors);
        cfg.include_alpha = true;
        cfg
    }

    /// Validate IPCA configuration against characteristic dimension $L$ and periods $T$.
    pub fn validate(&self, n_chars: usize, n_periods: usize) -> Result<()> {
        if self.n_factors == 0 || self.n_factors > n_chars {
            return Err(FactorError::invalid_parameter(
                "n_factors",
                format!("{}", self.n_factors),
                format!("must satisfy 1 <= K <= L ({n_chars})"),
            ));
        }
        if n_periods < 2 {
            return Err(FactorError::insufficient_observations(
                2,
                n_periods,
                "IpcaConfig::validate",
            ));
        }
        if self.max_iter == 0 {
            return Err(FactorError::invalid_parameter(
                "max_iter",
                "0",
                "must be at least 1",
            ));
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(FactorError::invalid_parameter(
                "tol",
                format!("{}", self.tol),
                "must be finite and strictly positive",
            ));
        }
        if !self.ridge_penalty.is_finite() || self.ridge_penalty < 0.0 {
            return Err(FactorError::invalid_parameter(
                "ridge_penalty",
                format!("{}", self.ridge_penalty),
                "must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Configuration for KPS (2019) wild residual bootstrap hypothesis tests.
#[derive(Debug, Clone, Copy)]
pub struct IpcaBootstrapConfig {
    /// Number of bootstrap replications $B$ (e.g., `1000`).
    pub n_bootstraps: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Wild multiplier distribution (default `StudentT5`).
    pub wild_dist: WildBootstrapDist,
    /// Parallelize bootstrap draws via `std::thread::scope` with jumped RNG streams.
    pub parallel: bool,
}

impl Default for IpcaBootstrapConfig {
    fn default() -> Self {
        Self {
            n_bootstraps: 1000,
            seed: 2026_1919,
            wild_dist: WildBootstrapDist::StudentT5,
            parallel: true,
        }
    }
}

/// Precomputed characteristic-managed portfolio sufficient statistics
/// $\{(x_t, W_t, N_t)\}_{t=0}^{T-1}$ where $x_t = \frac{1}{N_t} Z_t' r_t \in \mathbb{R}^L$
/// and $W_t = \frac{1}{N_t} Z_t' Z_t \in \mathbb{R}^{L \times L}$.
#[derive(Debug, Clone)]
pub struct ManagedPortfolios {
    /// Matrix of managed-portfolio returns $X \in \mathbb{R}^{L \times T}$.
    pub returns: Matrix,
    /// Per-period characteristic second-moment matrices $W_t \in \mathbb{R}^{L \times L}$ (length $T$).
    pub weight_moments: Vec<Matrix>,
    /// Number of active assets $N_t$ in each period $t$ (length $T$).
    pub active_counts: Vec<usize>,
    /// Total sum of squared asset returns $\sum_{i,t} r_{i,t}^2$ for panel $R^2$ computation.
    pub total_return_ss: f64,
}

/// Estimation output for Kelly, Pruitt & Su (2019) IPCA.
#[derive(Debug, Clone)]
pub struct IpcaResult {
    /// Orthonormal characteristic-to-loading map $\hat{\Gamma}_\beta \in \mathbb{R}^{L \times K}$ ($\hat{\Gamma}_\beta'\hat{\Gamma}_\beta = I_K$).
    pub gamma_beta: Matrix,
    /// Optional mispricing vector $\hat{\Gamma}_\alpha \in \mathbb{R}^L$ satisfying $\hat{\Gamma}_\beta'\hat{\Gamma}_\alpha = 0$.
    pub gamma_alpha: Option<Vec<f64>>,
    /// Estimated latent factor realizations $\hat{F} \in \mathbb{R}^{K \times T}$ with diagonal $\frac{1}{T}\hat{F}\hat{F}'$ and $\bar{f}_k \ge 0$.
    pub factors: Matrix,
    /// Individual-stock panel total $R^2$ (KPS 2019 eq. 8).
    pub total_r2: f64,
    /// Individual-stock panel predictive $R^2$ using mean factor premia $\bar{f}$ (KPS 2019 eq. 9).
    pub predictive_r2: f64,
    /// Managed-portfolio total $R^2_x$.
    pub managed_total_r2: f64,
    /// Managed-portfolio predictive $R^2_x$.
    pub managed_predictive_r2: f64,
    /// Number of ALS iterations executed.
    pub iterations: usize,
    /// Whether convergence tolerance was satisfied.
    pub converged: bool,
    /// Final infinity-norm parameter change $\Delta^{(m)}$.
    pub final_diff: f64,
    /// Objective value $\mathcal{L}^{(m)}$ recorded per iteration.
    pub objective_history: Vec<f64>,
    /// Sample mean of estimated factors $\bar{f} \in \mathbb{R}^K$.
    pub factor_means: Vec<f64>,
    /// Sample covariance matrix of estimated factors $\hat{\Sigma}_f \in \mathbb{R}^{K \times K}$.
    pub factor_cov: Matrix,
}

/// Result of KPS (2019) wild bootstrap test $H_0: \Gamma_\alpha = 0$.
#[derive(Debug, Clone)]
pub struct IpcaAlphaTestResult {
    /// Observed Wald statistic $W_\alpha = \hat{\Gamma}_\alpha' \hat{\Gamma}_\alpha$.
    pub wald_stat: f64,
    /// Finite-sample bootstrap $p$-value $(1 + \sum \mathbf{1}(W_\alpha^{(b)} \ge W_\alpha)) / (B + 1)$.
    pub p_value: f64,
    /// Bootstrap null distribution draws $\{W_\alpha^{(b)}\}_{b=1}^B$.
    pub bootstrap_stats: Vec<f64>,
}

/// Result of KPS (2019) wild bootstrap test $H_0: \gamma_{\beta,\ell} = 0$ for characteristic $\ell$.
#[derive(Debug, Clone)]
pub struct IpcaCharacteristicTestResult {
    /// Tested characteristic index $\ell \in \{0, \dots, L-1\}$.
    pub characteristic_index: usize,
    /// Observed Wald statistic $W_{\beta,\ell} = \|\hat{\gamma}_{\beta,\ell}\|_2^2$.
    pub wald_stat: f64,
    /// Finite-sample bootstrap $p$-value.
    pub p_value: f64,
    /// Bootstrap null distribution draws $\{W_{\beta,\ell}^{(b)}\}_{b=1}^B$.
    pub bootstrap_stats: Vec<f64>,
}

/// 4x4 register-tiled computation of `x_t = (1/N_t) Z_t' r_t` and symmetric
/// `W_t = (1/N_t) Z_t' Z_t` using a reusable `zt` (`L x N_t`) transpose buffer
/// (4.8x faster than separate dot products, ~9x faster than triangular outer-product slicing).
#[inline]
fn accumulate_managed_moments(
    z_src: &[f64],
    r_act: &[f64],
    n_t: usize,
    l: usize,
    zt: &mut [f64],
) -> Result<(Vec<f64>, Matrix, usize, f64)> {
    let inv_nt = 1.0 / (n_t as f64);
    let ss_t = sum_sq_unrolled4(r_act);

    // Transpose z_src (n_t x l) -> zt (l x n_t) once into reusable L1/L2 buffer.
    let zt_s = &mut zt[..l * n_t];
    for i in 0..n_t {
        let z_off = i * l;
        for col in 0..l {
            zt_s[col * n_t + i] = z_src[z_off + col];
        }
    }

    let mut x_t = vec![0.0_f64; l];
    let mut w_data = vec![0.0_f64; l * l];
    let r_s = &r_act[..n_t];

    for (a, x_slot) in x_t.iter_mut().enumerate() {
        let ra = &zt_s[a * n_t..(a + 1) * n_t];
        *x_slot = dot_unrolled4(ra, r_s) * inv_nt;
    }

    let mut bi = 0usize;
    while bi + 4 <= l {
        let ri0 = &zt_s[bi * n_t..(bi + 1) * n_t];
        let ri1 = &zt_s[(bi + 1) * n_t..(bi + 2) * n_t];
        let ri2 = &zt_s[(bi + 2) * n_t..(bi + 3) * n_t];
        let ri3 = &zt_s[(bi + 3) * n_t..(bi + 4) * n_t];

        let mut bj = bi;
        while bj + 4 <= l {
            let rj0 = &zt_s[bj * n_t..(bj + 1) * n_t];
            let rj1 = &zt_s[(bj + 1) * n_t..(bj + 2) * n_t];
            let rj2 = &zt_s[(bj + 2) * n_t..(bj + 3) * n_t];
            let rj3 = &zt_s[(bj + 3) * n_t..(bj + 4) * n_t];

            let (mut c00, mut c01, mut c02, mut c03) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut c10, mut c11, mut c12, mut c13) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut c20, mut c21, mut c22, mut c23) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut c30, mut c31, mut c32, mut c33) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for p in 0..n_t {
                let (a0, a1, a2, a3) = (ri0[p], ri1[p], ri2[p], ri3[p]);
                let (b0, b1, b2, b3) = (rj0[p], rj1[p], rj2[p], rj3[p]);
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
            let vals = [
                [c00, c01, c02, c03],
                [c10, c11, c12, c13],
                [c20, c21, c22, c23],
                [c30, c31, c32, c33],
            ];
            for (r, vr) in vals.iter().enumerate() {
                for (s, &v) in vr.iter().enumerate() {
                    let row = bi + r;
                    let col = bj + s;
                    if col >= row {
                        let sv = v * inv_nt;
                        w_data[row * l + col] = sv;
                        w_data[col * l + row] = sv;
                    }
                }
            }
            bj += 4;
        }
        for jt in bj..l {
            let rj = &zt_s[jt * n_t..(jt + 1) * n_t];
            let (mut c0, mut c1, mut c2, mut c3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for p in 0..n_t {
                let b = rj[p];
                c0 += ri0[p] * b;
                c1 += ri1[p] * b;
                c2 += ri2[p] * b;
                c3 += ri3[p] * b;
            }
            for (r, &v) in [c0, c1, c2, c3].iter().enumerate() {
                let sv = v * inv_nt;
                w_data[(bi + r) * l + jt] = sv;
                w_data[jt * l + (bi + r)] = sv;
            }
        }
        bi += 4;
    }
    for i in bi..l {
        let ri = &zt_s[i * n_t..(i + 1) * n_t];
        for j in i..l {
            let rj = &zt_s[j * n_t..(j + 1) * n_t];
            let sv = dot_unrolled4(ri, rj) * inv_nt;
            w_data[i * l + j] = sv;
            w_data[j * l + i] = sv;
        }
    }

    let w_t = Matrix::from_vec(l, l, w_data)?;
    Ok((x_t, w_t, n_t, ss_t))
}

/// Compute one period's managed-portfolio sufficient statistics `(x_t, W_t, N_t, ss_t)`
/// reusing caller-supplied `scratch` buffers across periods. When `mask` is `None` and
/// `transform` is `None`, reads `z_t` directly with zero copy.
#[allow(clippy::too_many_arguments)]
fn build_period_managed(
    returns_slice: &[f64],
    n_assets: usize,
    n_periods: usize,
    period: usize,
    z_t: &Matrix,
    mask: Option<&[bool]>,
    transform: CharacteristicTransform,
    scratch: &mut ManagedBuildScratch,
) -> Result<(Vec<f64>, Matrix, usize, f64)> {
    let l = z_t.ncols();
    let z_slice = z_t.as_slice();

    // Zero-copy fast path for balanced raw characteristics.
    if mask.is_none() && transform == CharacteristicTransform::None {
        if n_assets == 0 {
            return Err(FactorError::insufficient_observations(
                1,
                0,
                format!("build_managed_portfolios (period {period})"),
            ));
        }
        return accumulate_managed_moments(
            z_slice,
            &scratch.r_act[..n_assets],
            n_assets,
            l,
            &mut scratch.zt,
        );
    }

    scratch.active_rows.clear();
    scratch.r_act.clear();
    let n_t = match mask {
        None => {
            for i in 0..n_assets {
                scratch.r_act.push(returns_slice[i * n_periods + period]);
            }
            scratch.z_act[..n_assets * l].copy_from_slice(&z_slice[..n_assets * l]);
            n_assets
        }
        Some(m) => {
            for i in 0..n_assets {
                if m[i * n_periods + period] {
                    scratch.active_rows.push(i);
                }
            }
            let count = scratch.active_rows.len();
            if count == 0 {
                return Err(FactorError::insufficient_observations(
                    1,
                    0,
                    format!("build_managed_portfolios (period {period})"),
                ));
            }
            for (local_i, &asset_i) in scratch.active_rows.iter().enumerate() {
                scratch
                    .r_act
                    .push(returns_slice[asset_i * n_periods + period]);
                scratch.z_act[local_i * l..(local_i + 1) * l]
                    .copy_from_slice(&z_slice[asset_i * l..(asset_i + 1) * l]);
            }
            count
        }
    };
    if n_t == 0 {
        return Err(FactorError::insufficient_observations(
            1,
            0,
            format!("build_managed_portfolios (period {period})"),
        ));
    }

    let z_act = &mut scratch.z_act[..n_t * l];
    match transform {
        CharacteristicTransform::None => {}
        CharacteristicTransform::CrossSectionalRank => {
            for col in 0..l {
                let mut min_v = f64::INFINITY;
                let mut max_v = f64::NEG_INFINITY;
                for i in 0..n_t {
                    let v = z_act[i * l + col];
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
                if max_v - min_v <= 1e-14 {
                    continue;
                }
                scratch.rank_idx.clear();
                scratch.rank_idx.extend(0..n_t);
                let idx = &mut scratch.rank_idx[..n_t];
                idx.sort_by(|&a, &b| z_act[a * l + col].total_cmp(&z_act[b * l + col]));
                let denom = (n_t + 1) as f64;
                let mut start = 0usize;
                while start < n_t {
                    let mut end = start + 1;
                    let v0 = z_act[idx[start] * l + col];
                    while end < n_t && z_act[idx[end] * l + col] == v0 {
                        end += 1;
                    }
                    // 1-based midrank in [1, N_t] mapped to (-0.5, 0.5).
                    let avg_rank = 0.5 * ((start + 1) as f64 + (end as f64));
                    let mapped = avg_rank / denom - 0.5;
                    for &row_i in &idx[start..end] {
                        z_act[row_i * l + col] = mapped;
                    }
                    start = end;
                }
            }
        }
        CharacteristicTransform::CrossSectionalZScore => {
            for col in 0..l {
                let mut w = WelfordStats::new();
                for i in 0..n_t {
                    w.update(z_act[i * l + col])?;
                }
                let mean = w.mean()?;
                let sd = w.variance_mle()?.sqrt();
                if sd <= 1e-14 {
                    continue;
                }
                let inv_sd = 1.0 / sd;
                for i in 0..n_t {
                    z_act[i * l + col] = (z_act[i * l + col] - mean) * inv_sd;
                }
            }
        }
    }

    accumulate_managed_moments(z_act, &scratch.r_act[..n_t], n_t, l, &mut scratch.zt)
}

/// Process a contiguous block of balanced raw periods `[start, start + count)` by
/// gathering `returns` sequentially in cache-line-friendly tiles of up to 32 periods.
fn build_balanced_raw_chunk(
    returns_slice: &[f64],
    n_assets: usize,
    n_periods: usize,
    start: usize,
    chars_chunk: &[Matrix],
    out_chunk: &mut [Option<Result<PeriodManagedStats>>],
) {
    const P_TILE: usize = 32;
    let count = chars_chunk.len();
    let l = chars_chunk[0].ncols();
    let mut r_tile = vec![0.0_f64; P_TILE * n_assets];
    let mut zt = vec![0.0_f64; l * n_assets];

    let mut off = 0usize;
    while off < count {
        let len = (count - off).min(P_TILE);
        let p_start = start + off;
        // Single sequential pass per asset over `len` consecutive periods (8x cache-line reuse).
        for i in 0..n_assets {
            let src_row = &returns_slice[i * n_periods + p_start..i * n_periods + p_start + len];
            for (lp, &rv) in src_row.iter().enumerate() {
                r_tile[lp * n_assets + i] = rv;
            }
        }
        for lp in 0..len {
            let r_col = &r_tile[lp * n_assets..(lp + 1) * n_assets];
            let z_slice = chars_chunk[off + lp].as_slice();
            out_chunk[off + lp] = Some(accumulate_managed_moments(
                z_slice, r_col, n_assets, l, &mut zt,
            ));
        }
        off += len;
    }
}

/// Precompute KPS (2019) managed-portfolio sufficient statistics $(x_t, W_t, N_t)$ from an [`EquityPanel`].
pub fn build_managed_portfolios(
    panel: &EquityPanel,
    transform: CharacteristicTransform,
    parallel: bool,
) -> Result<ManagedPortfolios> {
    let chars = panel.characteristics.as_deref().ok_or_else(|| {
        FactorError::invalid_parameter(
            "characteristics",
            "None",
            "IPCA requires panel characteristic matrices Z_t",
        )
    })?;
    let n = panel.n_assets();
    let t = panel.n_periods();
    let l = chars
        .first()
        .ok_or_else(|| FactorError::insufficient_observations(1, 0, "build_managed_portfolios"))?
        .ncols();
    let returns_slice = panel.returns.as_slice();
    let mask = panel.observed_mask.as_deref();
    let work_est = n.saturating_mul(t).saturating_mul(l).saturating_mul(l);

    let n_threads = if parallel && t >= 32 && work_est >= 4_000_000 {
        worker_count().min(t / 16).max(1)
    } else {
        1
    };

    let period_results: Vec<Result<PeriodManagedStats>> = if mask.is_none()
        && transform == CharacteristicTransform::None
    {
        let mut out: Vec<Option<Result<PeriodManagedStats>>> = (0..t).map(|_| None).collect();
        if n_threads <= 1 {
            build_balanced_raw_chunk(returns_slice, n, t, 0, chars, &mut out);
        } else {
            let chunk_size = t.div_ceil(n_threads);
            thread::scope(|scope| {
                for (chunk_idx, (c_chunk, out_chunk)) in chars
                    .chunks(chunk_size)
                    .zip(out.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let start = chunk_idx * chunk_size;
                    scope.spawn(move || {
                        build_balanced_raw_chunk(returns_slice, n, t, start, c_chunk, out_chunk);
                    });
                }
            });
        }
        out.into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(FactorError::numerical_instability(
                        "build_managed_portfolios",
                        "missing worker output",
                    ))
                })
            })
            .collect()
    } else if n_threads <= 1 {
        let mut scratch = ManagedBuildScratch::new(n, l);
        (0..t)
            .map(|p| {
                build_period_managed(
                    returns_slice,
                    n,
                    t,
                    p,
                    &chars[p],
                    mask,
                    transform,
                    &mut scratch,
                )
            })
            .collect()
    } else {
        let chunk_size = t.div_ceil(n_threads);
        let mut out: Vec<Option<Result<PeriodManagedStats>>> = (0..t).map(|_| None).collect();
        thread::scope(|scope| {
            for (chunk_idx, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
                let start = chunk_idx * chunk_size;
                scope.spawn(move || {
                    let mut scratch = ManagedBuildScratch::new(n, l);
                    for (offset, slot) in out_chunk.iter_mut().enumerate() {
                        let p = start + offset;
                        *slot = Some(build_period_managed(
                            returns_slice,
                            n,
                            t,
                            p,
                            &chars[p],
                            mask,
                            transform,
                            &mut scratch,
                        ));
                    }
                });
            }
        });
        out.into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(FactorError::numerical_instability(
                        "build_managed_portfolios",
                        "missing parallel worker output",
                    ))
                })
            })
            .collect()
    };

    let mut x_data = vec![0.0_f64; l * t];
    let mut weight_moments = Vec::with_capacity(t);
    let mut active_counts = Vec::with_capacity(t);
    let mut ss_vec = Vec::with_capacity(t);

    for (period, item) in period_results.into_iter().enumerate() {
        let (x_t, w_t, n_t, ss_t) = item?;
        for row in 0..l {
            x_data[row * t + period] = x_t[row];
        }
        weight_moments.push(w_t);
        active_counts.push(n_t);
        ss_vec.push(ss_t);
    }

    Ok(ManagedPortfolios {
        returns: Matrix::from_vec(l, t, x_data)?,
        weight_moments,
        active_counts,
        total_return_ss: neumaier_sum(&ss_vec),
    })
}

/// Zero-allocation Step A kernel: update factor vector $f_t \in \mathbb{R}^K$ for one period $t$.
#[allow(clippy::too_many_arguments)]
fn update_factor_period_in_place(
    w_slice: &[f64],
    x_t: &[f64],
    gb_slice: &[f64],
    gamma_alpha: Option<&[f64]>,
    l: usize,
    k: usize,
    scratch: &mut FactorPeriodScratch,
    f_out: &mut [f64],
) -> Result<()> {
    // Compute W_t * Gamma_beta (L x K) with inline register-friendly inner sweeps.
    scratch.w_gb.fill(0.0);
    for i in 0..l {
        let w_row = &w_slice[i * l..(i + 1) * l];
        let out_row = &mut scratch.w_gb[i * k..(i + 1) * k];
        for (r, &w_ir) in w_row.iter().enumerate() {
            let gb_row = &gb_slice[r * k..(r + 1) * k];
            for (dst, &g) in out_row.iter_mut().zip(gb_row.iter()) {
                *dst += w_ir * g;
            }
        }
    }

    // H_t = Gamma_beta' * (W_t * Gamma_beta) (K x K symmetric).
    scratch.h_k.fill(0.0);
    for r in 0..l {
        let gb_row = &gb_slice[r * k..(r + 1) * k];
        let wgb_row = &scratch.w_gb[r * k..(r + 1) * k];
        for (a, &gba) in gb_row.iter().enumerate().take(k) {
            let h_row = &mut scratch.h_k[a * k..(a + 1) * k];
            for b in a..k {
                h_row[b] += gba * wgb_row[b];
            }
        }
    }
    for a in 0..k {
        for b in (a + 1)..k {
            scratch.h_k[b * k + a] = scratch.h_k[a * k + b];
        }
    }

    // rhs_l = x_t - W_t * Gamma_alpha (length L).
    scratch.rhs_l.copy_from_slice(&x_t[..l]);
    if let Some(ga) = gamma_alpha {
        for i in 0..l {
            let w_row = &w_slice[i * l..(i + 1) * l];
            let mut acc = 0.0_f64;
            for (&w_ij, &g_j) in w_row.iter().zip(ga.iter()) {
                acc += w_ij * g_j;
            }
            scratch.rhs_l[i] -= acc;
        }
    }

    // b_k = Gamma_beta' * rhs_l (length K).
    scratch.b_k.fill(0.0);
    for r in 0..l {
        let rhs_r = scratch.rhs_l[r];
        let gb_row = &gb_slice[r * k..(r + 1) * k];
        for (dst, &g) in scratch.b_k.iter_mut().zip(gb_row.iter()) {
            *dst += rhs_r * g;
        }
    }

    solve_spd_slice_in_place(
        &scratch.h_k,
        &scratch.b_k,
        k,
        &mut scratch.chol_k,
        &mut f_out[..k],
    )
}

/// Step A (zero inner allocations): update all $T$ periods of `ws.factors` ($K \times T$).
fn update_factors_all_in_place(
    x_flat: &[f64],
    w_flat: &[f64],
    l: usize,
    t: usize,
    include_alpha: bool,
    parallel: bool,
    ws: &mut IpcaWorkspace,
) -> Result<()> {
    let k = ws.f_t_buf.len();
    let ll = l * l;
    let gb_slice = &ws.gamma_beta;
    let ga_opt = if include_alpha {
        Some(ws.gamma_alpha.as_slice())
    } else {
        None
    };

    let work_est = t.saturating_mul(l).saturating_mul(l).saturating_mul(k);
    let n_threads = if parallel && t >= 64 && work_est >= 4_000_000 {
        worker_count().min(t / 32).max(1)
    } else {
        1
    };

    if n_threads <= 1 {
        for period in 0..t {
            let w_t = &w_flat[period * ll..(period + 1) * ll];
            let x_t = &x_flat[period * l..(period + 1) * l];
            update_factor_period_in_place(
                w_t,
                x_t,
                gb_slice,
                ga_opt,
                l,
                k,
                &mut ws.fp_scratch,
                &mut ws.f_t_buf,
            )?;
            for j in 0..k {
                ws.factors[j * t + period] = ws.f_t_buf[j];
            }
        }
        return Ok(());
    }

    // Parallel chunked update writing into ws.f_tmp (period-major T x K) then transposing to K x T.
    let chunk_size = t.div_ceil(n_threads);
    let mut err_flags: Vec<Result<()>> = (0..n_threads).map(|_| Ok(())).collect();
    let f_tmp = &mut ws.f_tmp;
    thread::scope(|scope| {
        for ((chunk_idx, out_chunk), err_slot) in f_tmp
            .chunks_mut(chunk_size * k)
            .enumerate()
            .zip(err_flags.iter_mut())
        {
            let start = chunk_idx * chunk_size;
            let n_periods_chunk = out_chunk.len() / k;
            scope.spawn(move || {
                let mut scratch = FactorPeriodScratch::new(l, k);
                for local_p in 0..n_periods_chunk {
                    let period = start + local_p;
                    let w_t = &w_flat[period * ll..(period + 1) * ll];
                    let x_t = &x_flat[period * l..(period + 1) * l];
                    let dst = &mut out_chunk[local_p * k..(local_p + 1) * k];
                    if let Err(e) = update_factor_period_in_place(
                        w_t,
                        x_t,
                        gb_slice,
                        ga_opt,
                        l,
                        k,
                        &mut scratch,
                        dst,
                    ) {
                        *err_slot = Err(e);
                        return;
                    }
                }
            });
        }
    });
    for r in err_flags {
        r?;
    }
    for period in 0..t {
        let src = &ws.f_tmp[period * k..(period + 1) * k];
        for (j, &val) in src.iter().enumerate().take(k) {
            ws.factors[j * t + period] = val;
        }
    }
    Ok(())
}

/// Zero-allocation Step B: update `ws.gamma_beta` (and `ws.gamma_alpha`) given `ws.factors`.
/// Exploits symmetry of both Kronecker factors (`p_sym = p*(p+1)/2` and `sym_l = l*(l+1)/2`)
/// via a single sequential cache-blocked 4x4 matrix multiply `ff_sym * w_sym`.
#[allow(clippy::too_many_arguments)]
fn update_gamma_in_place(
    x_flat: &[f64],
    w_sym: &[f64],
    active_counts_f64: &[f64],
    l: usize,
    t: usize,
    k: usize,
    include_alpha: bool,
    ridge_penalty: f64,
    zero_beta_row: Option<usize>,
    ws: &mut IpcaWorkspace,
) -> Result<()> {
    let p = if include_alpha { k + 1 } else { k };
    let p_sym = p * (p + 1) / 2;
    let sym_l = l * (l + 1) / 2;
    let dim = l * p;

    ws.b_full.fill(0.0);

    // Build ff_sym (p_sym x T) and accumulate RHS b_full (p x L).
    for period in 0..t {
        let n_t = active_counts_f64[period];
        for j in 0..k {
            ws.f_tilde[j] = ws.factors[j * t + period];
        }
        if include_alpha {
            ws.f_tilde[k] = 1.0;
        }
        let x_t = &x_flat[period * l..(period + 1) * l];

        let mut pair_idx = 0usize;
        for a in 0..p {
            let n_fa = n_t * ws.f_tilde[a];
            let row_block = a * l;
            for (dst, &xv) in ws.b_full[row_block..row_block + l]
                .iter_mut()
                .zip(x_t.iter())
            {
                *dst += n_fa * xv;
            }
            for b in a..p {
                ws.ff_sym[pair_idx * t + period] = n_fa * ws.f_tilde[b];
                pair_idx += 1;
            }
        }
    }

    // Compute a_sym_buf (p_sym x sym_l) = ff_sym (p_sym x T) * w_sym (T x sym_l)
    // using a cache-friendly 4x4 register-tiled streaming loop.
    ws.a_sym_buf.fill(0.0);
    let sym_l4 = (sym_l / 4) * 4;
    let mut r0 = 0usize;
    while r0 + 4 <= p_sym {
        let f0 = &ws.ff_sym[r0 * t..(r0 + 1) * t];
        let f1 = &ws.ff_sym[(r0 + 1) * t..(r0 + 2) * t];
        let f2 = &ws.ff_sym[(r0 + 2) * t..(r0 + 3) * t];
        let f3 = &ws.ff_sym[(r0 + 3) * t..(r0 + 4) * t];
        let out0 = r0 * sym_l;
        let out1 = (r0 + 1) * sym_l;
        let out2 = (r0 + 2) * sym_l;
        let out3 = (r0 + 3) * sym_l;

        let mut p_start = 0usize;
        while p_start < t {
            let p_end = (p_start + 64).min(t);
            let mut j = 0usize;
            while j < sym_l4 {
                let mut c00 = ws.a_sym_buf[out0 + j];
                let mut c01 = ws.a_sym_buf[out0 + j + 1];
                let mut c02 = ws.a_sym_buf[out0 + j + 2];
                let mut c03 = ws.a_sym_buf[out0 + j + 3];
                let mut c10 = ws.a_sym_buf[out1 + j];
                let mut c11 = ws.a_sym_buf[out1 + j + 1];
                let mut c12 = ws.a_sym_buf[out1 + j + 2];
                let mut c13 = ws.a_sym_buf[out1 + j + 3];
                let mut c20 = ws.a_sym_buf[out2 + j];
                let mut c21 = ws.a_sym_buf[out2 + j + 1];
                let mut c22 = ws.a_sym_buf[out2 + j + 2];
                let mut c23 = ws.a_sym_buf[out2 + j + 3];
                let mut c30 = ws.a_sym_buf[out3 + j];
                let mut c31 = ws.a_sym_buf[out3 + j + 1];
                let mut c32 = ws.a_sym_buf[out3 + j + 2];
                let mut c33 = ws.a_sym_buf[out3 + j + 3];

                for period in p_start..p_end {
                    let a0 = f0[period];
                    let a1 = f1[period];
                    let a2 = f2[period];
                    let a3 = f3[period];
                    let wr = &w_sym[period * sym_l + j..period * sym_l + j + 4];
                    let b0 = wr[0];
                    let b1 = wr[1];
                    let b2 = wr[2];
                    let b3 = wr[3];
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
                ws.a_sym_buf[out0 + j] = c00;
                ws.a_sym_buf[out0 + j + 1] = c01;
                ws.a_sym_buf[out0 + j + 2] = c02;
                ws.a_sym_buf[out0 + j + 3] = c03;
                ws.a_sym_buf[out1 + j] = c10;
                ws.a_sym_buf[out1 + j + 1] = c11;
                ws.a_sym_buf[out1 + j + 2] = c12;
                ws.a_sym_buf[out1 + j + 3] = c13;
                ws.a_sym_buf[out2 + j] = c20;
                ws.a_sym_buf[out2 + j + 1] = c21;
                ws.a_sym_buf[out2 + j + 2] = c22;
                ws.a_sym_buf[out2 + j + 3] = c23;
                ws.a_sym_buf[out3 + j] = c30;
                ws.a_sym_buf[out3 + j + 1] = c31;
                ws.a_sym_buf[out3 + j + 2] = c32;
                ws.a_sym_buf[out3 + j + 3] = c33;
                j += 4;
            }
            for jt in sym_l4..sym_l {
                let mut c0 = ws.a_sym_buf[out0 + jt];
                let mut c1 = ws.a_sym_buf[out1 + jt];
                let mut c2 = ws.a_sym_buf[out2 + jt];
                let mut c3 = ws.a_sym_buf[out3 + jt];
                for period in p_start..p_end {
                    let bv = w_sym[period * sym_l + jt];
                    c0 += f0[period] * bv;
                    c1 += f1[period] * bv;
                    c2 += f2[period] * bv;
                    c3 += f3[period] * bv;
                }
                ws.a_sym_buf[out0 + jt] = c0;
                ws.a_sym_buf[out1 + jt] = c1;
                ws.a_sym_buf[out2 + jt] = c2;
                ws.a_sym_buf[out3 + jt] = c3;
            }
            p_start = p_end;
        }
        r0 += 4;
    }
    while r0 < p_sym {
        let f_row = &ws.ff_sym[r0 * t..(r0 + 1) * t];
        let out_row = &mut ws.a_sym_buf[r0 * sym_l..(r0 + 1) * sym_l];
        for (period, &coeff) in f_row.iter().enumerate() {
            if coeff != 0.0 {
                axpy_unrolled4(out_row, coeff, &w_sym[period * sym_l..(period + 1) * sym_l]);
            }
        }
        r0 += 1;
    }

    // Unpack packed symmetric blocks into full symmetric normal matrix ws.a_full.
    let mut pair_idx = 0usize;
    for a in 0..p {
        let rb = a * l;
        for b in a..p {
            let cb = b * l;
            let block = &ws.a_sym_buf[pair_idx * sym_l..(pair_idx + 1) * sym_l];
            pair_idx += 1;
            let mut s_idx = 0usize;
            for r in 0..l {
                for c in r..l {
                    let val = block[s_idx];
                    s_idx += 1;
                    ws.a_full[(rb + r) * dim + (cb + c)] = val;
                    if r != c {
                        ws.a_full[(rb + c) * dim + (cb + r)] = val;
                    }
                    if a != b {
                        ws.a_full[(cb + r) * dim + (rb + c)] = val;
                        if r != c {
                            ws.a_full[(cb + c) * dim + (rb + r)] = val;
                        }
                    }
                }
            }
        }
    }
    if ridge_penalty > 0.0 {
        for idx in 0..dim {
            ws.a_full[idx * dim + idx] += ridge_penalty;
        }
    }

    if let Some(z_row) = zero_beta_row {
        ws.active_idx.clear();
        for idx in 0..dim {
            let block = idx / l;
            let row = idx % l;
            if !(block < k && row == z_row) {
                ws.active_idx.push(idx);
            }
        }
        let sub_dim = ws.active_idx.len();
        for (ii, &orig_i) in ws.active_idx.iter().enumerate() {
            ws.b_sub[ii] = ws.b_full[orig_i];
            for (jj, &orig_j) in ws.active_idx.iter().enumerate() {
                ws.a_sub[ii * sub_dim + jj] = ws.a_full[orig_i * dim + orig_j];
            }
        }
        solve_spd_slice_in_place(
            &ws.a_sub[..sub_dim * sub_dim],
            &ws.b_sub[..sub_dim],
            sub_dim,
            &mut ws.chol_sub[..sub_dim * sub_dim],
            &mut ws.sol_sub[..sub_dim],
        )?;
        ws.gamma_vec.fill(0.0);
        for (ii, &orig_i) in ws.active_idx.iter().enumerate() {
            ws.gamma_vec[orig_i] = ws.sol_sub[ii];
        }
    } else {
        solve_spd_slice_in_place(
            &ws.a_full,
            &ws.b_full,
            dim,
            &mut ws.chol_dim,
            &mut ws.gamma_vec,
        )?;
    }

    // Unpack column-major blocks into Gamma_beta (L x K) and optional Gamma_alpha (L).
    for col in 0..k {
        let base = col * l;
        for row in 0..l {
            ws.gamma_beta[row * k + col] = ws.gamma_vec[base + row];
        }
    }
    if include_alpha {
        ws.gamma_alpha.copy_from_slice(&ws.gamma_vec[k * l..dim]);
    }
    Ok(())
}

/// Apply exact KPS (2019, §2.1 & Appendix A) canonical normalization in-place (zero allocations).
fn canonical_normalize_in_place(
    l: usize,
    t: usize,
    k: usize,
    include_alpha: bool,
    zero_beta_row: Option<usize>,
    use_prev_gb: bool,
    ws: &mut IpcaWorkspace,
) -> Result<()> {
    // 1. Thin QR: Gamma_beta = Q R1 => Gamma_beta <- Q, F <- R1 F.
    qr_decompose_into(
        &ws.gamma_beta,
        l,
        k,
        &mut ws.qr_work,
        &mut ws.qr_refl,
        &mut ws.qr_refl_len,
        &mut ws.qr_col_dots,
        &mut ws.qr_q,
        &mut ws.qr_r,
    )?;
    ws.gamma_beta.copy_from_slice(&ws.qr_q);

    // f_tmp = qr_r (K x K) * factors (K x T) using contiguous AXPY sweeps over T.
    ws.f_tmp.fill(0.0);
    for a in 0..k {
        let out_row = &mut ws.f_tmp[a * t..(a + 1) * t];
        for b in a..k {
            let r_ab = ws.qr_r[a * k + b];
            let f_row = &ws.factors[b * t..(b + 1) * t];
            axpy_unrolled4(out_row, r_ab, f_row);
        }
    }
    std::mem::swap(&mut ws.factors, &mut ws.f_tmp);

    // 2. If include_alpha: delta = Gamma_beta' Gamma_alpha; Gamma_alpha -= Gamma_beta delta; f_t += delta.
    if include_alpha {
        ws.delta_k.fill(0.0);
        for r in 0..l {
            axpy_unrolled4(
                &mut ws.delta_k,
                ws.gamma_alpha[r],
                &ws.gamma_beta[r * k..(r + 1) * k],
            );
        }
        for r in 0..l {
            let proj = dot_unrolled4(&ws.gamma_beta[r * k..(r + 1) * k], &ws.delta_k);
            ws.gamma_alpha[r] -= proj;
        }
        for j in 0..k {
            let dj = ws.delta_k[j];
            for v in &mut ws.factors[j * t..(j + 1) * t] {
                *v += dj;
            }
        }
    }

    // 3. Diagonalize M_F = (1/T) F F' = U D U' (descending).
    let inv_t = 1.0 / (t as f64);
    for a in 0..k {
        let row_a = &ws.factors[a * t..(a + 1) * t];
        for b in a..k {
            let row_b = &ws.factors[b * t..(b + 1) * t];
            let val = dot_unrolled4(row_a, row_b) * inv_t;
            ws.mf[a * k + b] = val;
            ws.mf[b * k + a] = val;
        }
    }
    let eig_cfg = EigenConfig {
        tol: 1e-14,
        max_iter: 120,
        lanczos_subspace: None,
        seed: 0x19CA_2019,
        parallel: false,
    };
    let _ = symmetric_eigen_jacobi_into(
        &ws.mf,
        k,
        &eig_cfg,
        &mut ws.jac_w,
        &mut ws.jac_qt,
        &mut ws.jac_order,
        &mut ws.jac_evals,
        &mut ws.jac_u,
    )?;

    // gb_tmp = gamma_beta (L x K) * jac_u (K x K).
    ws.gb_tmp.fill(0.0);
    for r in 0..l {
        let gb_row = &ws.gamma_beta[r * k..(r + 1) * k];
        let out_row = &mut ws.gb_tmp[r * k..(r + 1) * k];
        for (j, &gb_j) in gb_row.iter().enumerate().take(k) {
            axpy_unrolled4(out_row, gb_j, &ws.jac_u[j * k..(j + 1) * k]);
        }
    }
    std::mem::swap(&mut ws.gamma_beta, &mut ws.gb_tmp);

    // f_tmp = jac_u' (K x K) * factors (K x T) using contiguous AXPY sweeps over T.
    ws.f_tmp.fill(0.0);
    for a in 0..k {
        let out_row = &mut ws.f_tmp[a * t..(a + 1) * t];
        for b in 0..k {
            let u_ba = ws.jac_u[b * k + a];
            let f_row = &ws.factors[b * t..(b + 1) * t];
            axpy_unrolled4(out_row, u_ba, f_row);
        }
    }
    std::mem::swap(&mut ws.factors, &mut ws.f_tmp);

    // Preserve exact zero constraint on row `z_row` if requested.
    if let Some(z_row) = zero_beta_row {
        for j in 0..k {
            ws.gamma_beta[z_row * k + j] = 0.0;
        }
    }

    // 4. Canonical sign orientation: mean(f_k) >= 0 (tie-break on Gamma_beta max abs).
    for j in 0..k {
        let f_row = &ws.factors[j * t..(j + 1) * t];
        let mean_fk = neumaier_sum(f_row) * inv_t;
        let flip = if use_prev_gb {
            if mean_fk.abs() <= 1e-6 {
                let mut dot = 0.0;
                for r in 0..l {
                    dot += ws.gamma_beta[r * k + j] * ws.prev_gb[r * k + j];
                }
                dot < 0.0
            } else {
                mean_fk < 0.0
            }
        } else if mean_fk < -1e-14 {
            true
        } else if mean_fk.abs() <= 1e-14 {
            let mut best_r = 0usize;
            let mut best_abs = -1.0_f64;
            for r in 0..l {
                let v = ws.gamma_beta[r * k + j].abs();
                if v > best_abs + 1e-12 {
                    best_abs = v;
                    best_r = r;
                }
            }
            ws.gamma_beta[best_r * k + j] < 0.0
        } else {
            false
        };
        if flip {
            for r in 0..l {
                ws.gamma_beta[r * k + j] = -ws.gamma_beta[r * k + j];
            }
            for v in &mut ws.factors[j * t..(j + 1) * t] {
                *v = -*v;
            }
        }
    }

    Ok(())
}

/// Evaluate exact IPCA objective $\mathcal{L}(\Gamma, F)$ with zero allocations.
#[allow(clippy::too_many_arguments)]
fn evaluate_objective_in_place(
    x_flat: &[f64],
    w_flat: &[f64],
    active_counts_f64: &[f64],
    total_return_ss: f64,
    l: usize,
    t: usize,
    k: usize,
    include_alpha: bool,
    ridge_penalty: f64,
    ws: &mut IpcaWorkspace,
) -> f64 {
    let ll = l * l;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;

    for period in 0..t {
        let n_t = active_counts_f64[period];
        let x_t = &x_flat[period * l..(period + 1) * l];
        let w_slice = &w_flat[period * ll..(period + 1) * ll];

        for r in 0..l {
            let mut val = if include_alpha {
                ws.gamma_alpha[r]
            } else {
                0.0
            };
            let gb_row = &ws.gamma_beta[r * k..(r + 1) * k];
            for (j, &gb_j) in gb_row.iter().enumerate().take(k) {
                val += gb_j * ws.factors[j * t + period];
            }
            ws.theta[r] = val;
        }
        let lin = dot_unrolled4(&ws.theta, x_t);
        let mut quad = 0.0_f64;
        for r in 0..l {
            let w_row = &w_slice[r * l..(r + 1) * l];
            let mut acc = 0.0_f64;
            for (&w_ij, &th_j) in w_row.iter().zip(ws.theta.iter()) {
                acc += w_ij * th_j;
            }
            quad += ws.theta[r] * acc;
        }
        let term = n_t * (quad - 2.0 * lin);
        let s = sum + term;
        if sum.abs() >= term.abs() {
            comp += (sum - s) + term;
        } else {
            comp += (term - s) + sum;
        }
        sum = s;
    }

    let mut pen = 0.0;
    if ridge_penalty > 0.0 {
        let gb_sq = sum_sq_unrolled4(&ws.gamma_beta);
        let ga_sq = if include_alpha {
            sum_sq_unrolled4(&ws.gamma_alpha)
        } else {
            0.0
        };
        pen = ridge_penalty * (gb_sq + ga_sq);
    }

    (total_return_ss + (sum + comp) + pen).max(0.0)
}

/// Core zero-allocation IPCA ALS solver running directly on flat contiguous buffers.
/// Leaves converged `(gamma_beta, gamma_alpha, factors)` inside `ws` and returns
/// `(iterations, converged, final_diff, objective_history)`.
#[allow(clippy::too_many_arguments)]
fn fit_ipca_flat_in_place(
    x_flat: &[f64],
    w_flat: &[f64],
    w_sym: &[f64],
    active_counts_f64: &[f64],
    total_return_ss: f64,
    l: usize,
    t: usize,
    config: &IpcaConfig,
    zero_beta_row: Option<usize>,
    ws: &mut IpcaWorkspace,
    record_history: bool,
) -> Result<(usize, bool, f64, Vec<f64>)> {
    let k = config.n_factors;
    let inv_t = 1.0 / (t as f64);

    // Initialization: top-K eigenvectors of (1/T) X X'.
    ws.g_x.fill(0.0);
    for period in 0..t {
        let x_t = &x_flat[period * l..(period + 1) * l];
        for a in 0..l {
            if zero_beta_row == Some(a) {
                continue;
            }
            let xa = x_t[a];
            if xa == 0.0 {
                continue;
            }
            let row_off = a * l;
            for (b, &xb) in x_t.iter().enumerate().take(l).skip(a) {
                if zero_beta_row == Some(b) {
                    continue;
                }
                ws.g_x[row_off + b] += xa * xb;
            }
        }
    }
    for a in 0..l {
        for b in a..l {
            let v = ws.g_x[a * l + b] * inv_t;
            ws.g_x[a * l + b] = v;
            ws.g_x[b * l + a] = v;
        }
    }

    let init_eig_cfg = EigenConfig {
        tol: 1e-14,
        max_iter: 120,
        lanczos_subspace: None,
        seed: 0x19CA_0001,
        parallel: false,
    };
    if let Some(z_row) = zero_beta_row {
        // Eigendecompose the (L-1)x(L-1) active submatrix so row `z_row` cannot
        // introduce a degenerate zero-eigenvalue basis vector into the top-K start.
        let l_sub = l - 1;
        let mut sub_rows = Vec::with_capacity(l_sub);
        for r in 0..l {
            if r != z_row {
                sub_rows.push(r);
            }
        }
        let mut sub_gx = vec![0.0_f64; l_sub * l_sub];
        for (ii, &orig_i) in sub_rows.iter().enumerate() {
            for (jj, &orig_j) in sub_rows.iter().enumerate() {
                sub_gx[ii * l_sub + jj] = ws.g_x[orig_i * l + orig_j];
            }
        }
        let _ = symmetric_eigen_jacobi_into(
            &sub_gx,
            l_sub,
            &init_eig_cfg,
            &mut ws.gx_w[..l_sub * l_sub],
            &mut ws.gx_qt[..l_sub * l_sub],
            &mut ws.gx_order[..l_sub],
            &mut ws.gx_evals[..l_sub],
            &mut ws.gx_q[..l_sub * l_sub],
        )?;
        ws.gamma_beta.fill(0.0);
        for (ii, &orig_i) in sub_rows.iter().enumerate() {
            ws.gamma_beta[orig_i * k..(orig_i + 1) * k]
                .copy_from_slice(&ws.gx_q[ii * l_sub..ii * l_sub + k]);
        }
    } else {
        let _ = symmetric_eigen_jacobi_into(
            &ws.g_x,
            l,
            &init_eig_cfg,
            &mut ws.gx_w,
            &mut ws.gx_qt,
            &mut ws.gx_order,
            &mut ws.gx_evals,
            &mut ws.gx_q,
        )?;
        for r in 0..l {
            ws.gamma_beta[r * k..(r + 1) * k].copy_from_slice(&ws.gx_q[r * l..r * l + k]);
        }
    }
    if config.include_alpha {
        ws.gamma_alpha.fill(0.0);
    }

    update_factors_all_in_place(
        x_flat,
        w_flat,
        l,
        t,
        config.include_alpha,
        config.parallel,
        ws,
    )?;
    canonical_normalize_in_place(l, t, k, config.include_alpha, zero_beta_row, false, ws)?;

    let mut objective_history = if record_history {
        let mut h = Vec::with_capacity(config.max_iter.min(256) + 1);
        h.push(evaluate_objective_in_place(
            x_flat,
            w_flat,
            active_counts_f64,
            total_return_ss,
            l,
            t,
            k,
            config.include_alpha,
            config.ridge_penalty,
            ws,
        ));
        h
    } else {
        Vec::new()
    };

    let mut iterations = 0usize;
    let mut converged = false;
    let mut final_diff = f64::INFINITY;

    for iter in 1..=config.max_iter {
        ws.prev_gb.copy_from_slice(&ws.gamma_beta);
        if config.include_alpha {
            ws.prev_ga.copy_from_slice(&ws.gamma_alpha);
        }
        ws.prev_f.copy_from_slice(&ws.factors);

        // Step B: Update Gamma given F.
        update_gamma_in_place(
            x_flat,
            w_sym,
            active_counts_f64,
            l,
            t,
            k,
            config.include_alpha,
            config.ridge_penalty,
            zero_beta_row,
            ws,
        )?;

        // Step A: Update F given Gamma.
        update_factors_all_in_place(
            x_flat,
            w_flat,
            l,
            t,
            config.include_alpha,
            config.parallel,
            ws,
        )?;

        // Canonical identification normalization.
        canonical_normalize_in_place(l, t, k, config.include_alpha, zero_beta_row, true, ws)?;

        if record_history {
            objective_history.push(evaluate_objective_in_place(
                x_flat,
                w_flat,
                active_counts_f64,
                total_return_ss,
                l,
                t,
                k,
                config.include_alpha,
                config.ridge_penalty,
                ws,
            ));
        }

        let mut max_diff = 0.0_f64;
        for (idx, (&a, &b)) in ws.gamma_beta.iter().zip(ws.prev_gb.iter()).enumerate() {
            let d = (a - b).abs();
            if !d.is_finite() {
                return Err(FactorError::non_finite(
                    "fit_ipca_als::gamma_beta",
                    idx / k,
                    idx % k,
                    d,
                ));
            }
            if d > max_diff {
                max_diff = d;
            }
        }
        for (idx, (&a, &b)) in ws.factors.iter().zip(ws.prev_f.iter()).enumerate() {
            let d = (a - b).abs();
            if !d.is_finite() {
                return Err(FactorError::non_finite(
                    "fit_ipca_als::factors",
                    idx / t,
                    idx % t,
                    d,
                ));
            }
            if d > max_diff {
                max_diff = d;
            }
        }
        if config.include_alpha {
            for (idx, (&a, &b)) in ws.gamma_alpha.iter().zip(ws.prev_ga.iter()).enumerate() {
                let d = (a - b).abs();
                if !d.is_finite() {
                    return Err(FactorError::non_finite(
                        "fit_ipca_als::gamma_alpha",
                        idx,
                        0,
                        d,
                    ));
                }
                if d > max_diff {
                    max_diff = d;
                }
            }
        }

        final_diff = max_diff;
        iterations = iter;
        if final_diff < config.tol {
            converged = true;
            break;
        }
    }

    // Enforce strict final KPS canonical sign rule (f_bar_k >= 0).
    canonical_normalize_in_place(l, t, k, config.include_alpha, zero_beta_row, false, ws)?;
    Ok((iterations, converged, final_diff, objective_history))
}

/// Core IPCA ALS estimation on precomputed [`ManagedPortfolios`], optionally constraining
/// row `zero_beta_row` of $\Gamma_\beta$ to zero.
fn fit_ipca_managed_core(
    managed: &ManagedPortfolios,
    config: &IpcaConfig,
    zero_beta_row: Option<usize>,
) -> Result<IpcaResult> {
    let flat = ManagedFlat::from_managed(managed)?;
    let l = flat.l;
    let t = flat.t;
    let k = config.n_factors;
    config.validate(l, t)?;
    if let Some(z_row) = zero_beta_row {
        if z_row >= l {
            return Err(FactorError::invalid_parameter(
                "zero_beta_row",
                format!("{z_row}"),
                format!("must be < L ({l})"),
            ));
        }
        if l <= k {
            return Err(FactorError::invalid_parameter(
                "characteristic_index",
                format!("{z_row}"),
                format!("cannot test characteristic when L ({l}) <= K ({k})"),
            ));
        }
    }

    let mut ws = IpcaWorkspace::new(l, t, k, config.include_alpha, zero_beta_row.is_some());
    let (iterations, converged, final_diff, objective_history) = fit_ipca_flat_in_place(
        &flat.x_flat,
        &flat.w_flat,
        &flat.w_sym,
        &flat.active_counts_f64,
        flat.total_return_ss,
        l,
        t,
        config,
        zero_beta_row,
        &mut ws,
        true,
    )?;

    // Factor sample means and sample covariance (denominator T - 1).
    let f_slice = &ws.factors;
    let mut factor_means = Vec::with_capacity(k);
    for j in 0..k {
        let mut w = WelfordStats::new();
        for period in 0..t {
            w.update(f_slice[j * t + period])?;
        }
        factor_means.push(w.mean()?);
    }
    let mut cov_data = vec![0.0_f64; k * k];
    let inv_tm1 = 1.0 / ((t - 1) as f64);
    for a in 0..k {
        let ma = factor_means[a];
        for b in a..k {
            let mb = factor_means[b];
            let mut sum = 0.0;
            let mut comp = 0.0;
            for period in 0..t {
                let p = (f_slice[a * t + period] - ma) * (f_slice[b * t + period] - mb);
                let s = sum + p;
                if sum.abs() >= p.abs() {
                    comp += (sum - s) + p;
                } else {
                    comp += (p - s) + sum;
                }
                sum = s;
            }
            let val = (sum + comp) * inv_tm1;
            cov_data[a * k + b] = val;
            cov_data[b * k + a] = val;
        }
    }
    let factor_cov = Matrix::from_vec(k, k, cov_data)?;

    // Goodness-of-fit R^2 metrics (both individual-stock panel and managed portfolios).
    let gb_slice = &ws.gamma_beta;
    let ga_opt = if config.include_alpha {
        Some(ws.gamma_alpha.as_slice())
    } else {
        None
    };
    let mut theta_pred = vec![0.0_f64; l];
    for r in 0..l {
        let mut val = ga_opt.map_or(0.0, |ga| ga[r]);
        for j in 0..k {
            val += gb_slice[r * k + j] * factor_means[j];
        }
        theta_pred[r] = val;
    }

    let ll = l * l;
    let mut panel_rss_s = 0.0_f64;
    let mut panel_rss_c = 0.0_f64;
    let mut panel_pred_s = 0.0_f64;
    let mut panel_pred_c = 0.0_f64;
    let mut m_tss_s = 0.0_f64;
    let mut m_tss_c = 0.0_f64;
    let mut m_rss_s = 0.0_f64;
    let mut m_rss_c = 0.0_f64;
    let mut m_pred_s = 0.0_f64;
    let mut m_pred_c = 0.0_f64;
    let neumaier_add = |sum: &mut f64, comp: &mut f64, x: f64| {
        let s = *sum + x;
        if sum.abs() >= x.abs() {
            *comp += (*sum - s) + x;
        } else {
            *comp += (x - s) + *sum;
        }
        *sum = s;
    };
    let theta_t = &mut ws.theta;

    for period in 0..t {
        let n_t = flat.active_counts_f64[period];
        let x_t = &flat.x_flat[period * l..(period + 1) * l];
        let w_slice = &flat.w_flat[period * ll..(period + 1) * ll];
        for r in 0..l {
            let mut val = ga_opt.map_or(0.0, |ga| ga[r]);
            for j in 0..k {
                val += gb_slice[r * k + j] * f_slice[j * t + period];
            }
            theta_t[r] = val;
        }

        let mut lin_tot = 0.0;
        let mut quad_tot = 0.0;
        let mut lin_pred = 0.0;
        let mut quad_pred = 0.0;
        let mut x_sq = 0.0;
        let mut mx_rss = 0.0;
        let mut mx_pred_rss = 0.0;

        for r in 0..l {
            let x_r = x_t[r];
            let w_row = &w_slice[r * l..(r + 1) * l];
            let wx_tot = dot_unrolled4(w_row, theta_t);
            let wx_pred = dot_unrolled4(w_row, &theta_pred);

            lin_tot += theta_t[r] * x_r;
            quad_tot += theta_t[r] * wx_tot;
            lin_pred += theta_pred[r] * x_r;
            quad_pred += theta_pred[r] * wx_pred;

            x_sq += x_r * x_r;
            let e_tot = x_r - wx_tot;
            let e_pred = x_r - wx_pred;
            mx_rss += e_tot * e_tot;
            mx_pred_rss += e_pred * e_pred;
        }

        neumaier_add(
            &mut panel_rss_s,
            &mut panel_rss_c,
            n_t * (quad_tot - 2.0 * lin_tot),
        );
        neumaier_add(
            &mut panel_pred_s,
            &mut panel_pred_c,
            n_t * (quad_pred - 2.0 * lin_pred),
        );
        neumaier_add(&mut m_tss_s, &mut m_tss_c, x_sq);
        neumaier_add(&mut m_rss_s, &mut m_rss_c, mx_rss);
        neumaier_add(&mut m_pred_s, &mut m_pred_c, mx_pred_rss);
    }

    let total_r2 = if flat.total_return_ss > 0.0 {
        let rss = flat.total_return_ss + (panel_rss_s + panel_rss_c);
        1.0 - rss / flat.total_return_ss
    } else {
        0.0
    };
    let predictive_r2 = if flat.total_return_ss > 0.0 {
        let rss = flat.total_return_ss + (panel_pred_s + panel_pred_c);
        1.0 - rss / flat.total_return_ss
    } else {
        0.0
    };
    let m_tss = m_tss_s + m_tss_c;
    let managed_total_r2 = if m_tss > 0.0 {
        1.0 - (m_rss_s + m_rss_c) / m_tss
    } else {
        0.0
    };
    let managed_predictive_r2 = if m_tss > 0.0 {
        1.0 - (m_pred_s + m_pred_c) / m_tss
    } else {
        0.0
    };

    Ok(IpcaResult {
        gamma_beta: Matrix::from_vec(l, k, ws.gamma_beta)?,
        gamma_alpha: if config.include_alpha {
            Some(ws.gamma_alpha)
        } else {
            None
        },
        factors: Matrix::from_vec(k, t, ws.factors)?,
        total_r2,
        predictive_r2,
        managed_total_r2,
        managed_predictive_r2,
        iterations,
        converged,
        final_diff,
        objective_history,
        factor_means,
        factor_cov,
    })
}

/// Estimate Kelly, Pruitt & Su (2019) IPCA via Alternating Least Squares.
pub fn fit_ipca(panel: &EquityPanel, config: &IpcaConfig) -> Result<IpcaResult> {
    let n_chars = panel.n_characteristics().ok_or_else(|| {
        FactorError::invalid_parameter(
            "characteristics",
            "None",
            "IPCA requires panel characteristic matrices Z_t",
        )
    })?;
    config.validate(n_chars, panel.n_periods())?;
    let managed = build_managed_portfolios(panel, config.transform, config.parallel)?;
    fit_ipca_managed_core(&managed, config, None)
}

/// Estimate IPCA directly from precomputed [`ManagedPortfolios`].
pub fn fit_ipca_managed(managed: &ManagedPortfolios, config: &IpcaConfig) -> Result<IpcaResult> {
    fit_ipca_managed_core(managed, config, None)
}

/// Draw a unit-variance, zero-mean wild bootstrap multiplier.
fn draw_wild_multiplier(rng: &mut Rng, dist: WildBootstrapDist) -> Result<f64> {
    match dist {
        WildBootstrapDist::StudentT5 => {
            let scale = (3.0_f64 / 5.0_f64).sqrt();
            Ok(rng.next_student_t(5.0)? * scale)
        }
        WildBootstrapDist::Rademacher => Ok(rng.next_rademacher()),
        WildBootstrapDist::Mammen => Ok(rng.next_mammen()),
        WildBootstrapDist::StandardNormal => Ok(rng.next_normal()),
    }
}

/// Compute flat period-major managed-portfolio fitted values $\hat{x}_t$ and residuals
/// $\hat{d}_t = x_t - \hat{x}_t$ (each length `T * L`) under a null [`IpcaResult`].
fn managed_fitted_and_residuals_flat(
    flat: &ManagedFlat,
    null_fit: &IpcaResult,
) -> (Vec<f64>, Vec<f64>) {
    let l = flat.l;
    let t = flat.t;
    let ll = l * l;
    let k = null_fit.gamma_beta.ncols();
    let gb_slice = null_fit.gamma_beta.as_slice();
    let f_slice = null_fit.factors.as_slice();
    let ga = null_fit.gamma_alpha.as_deref();

    let mut fitted = vec![0.0_f64; t * l];
    let mut resids = vec![0.0_f64; t * l];
    let mut theta = vec![0.0_f64; l];

    for period in 0..t {
        for r in 0..l {
            let mut val = ga.map_or(0.0, |a| a[r]);
            for j in 0..k {
                val += gb_slice[r * k + j] * f_slice[j * t + period];
            }
            theta[r] = val;
        }
        let w_slice = &flat.w_flat[period * ll..(period + 1) * ll];
        let x_t = &flat.x_flat[period * l..(period + 1) * l];
        let f_out = &mut fitted[period * l..(period + 1) * l];
        let d_out = &mut resids[period * l..(period + 1) * l];
        for r in 0..l {
            let xh = dot_unrolled4(&w_slice[r * l..(r + 1) * l], &theta);
            f_out[r] = xh;
            d_out[r] = x_t[r] - xh;
        }
    }

    (fitted, resids)
}

/// Fill reusable flat period-major buffer `pseudo_x` (`T * L`) with
/// $\tilde{x}_t^{(b)} = \hat{x}_{0,t} + \xi_t^{(b)} \hat{d}_{q_t^{(b)}}$ (zero allocations).
fn fill_pseudo_x_flat(
    null_fitted: &[f64],
    null_resids: &[f64],
    l: usize,
    t: usize,
    rng: &mut Rng,
    wild_dist: WildBootstrapDist,
    pseudo_x: &mut [f64],
) -> Result<()> {
    for period in 0..t {
        let q_idx = rng.gen_range_usize(t)?;
        let xi = draw_wild_multiplier(rng, wild_dist)?;
        let xh = &null_fitted[period * l..(period + 1) * l];
        let d_q = &null_resids[q_idx * l..(q_idx + 1) * l];
        let dst = &mut pseudo_x[period * l..(period + 1) * l];
        for r in 0..l {
            dst[r] = xh[r] + xi * d_q[r];
        }
    }
    Ok(())
}

/// Pre-generate `n_bootstraps` deterministic jumped RNG streams so parallel
/// execution is bit-for-bit independent of thread scheduling and CPU core count.
fn build_bootstrap_streams(seed: u64, n_bootstraps: usize) -> Vec<Rng> {
    let mut base = Rng::seed_from_u64(seed);
    let mut streams = Vec::with_capacity(n_bootstraps);
    for _ in 0..n_bootstraps {
        streams.push(base.fork_jump());
    }
    streams
}

/// Run the KPS (2019) wild residual bootstrap test of $H_0: \Gamma_\alpha = 0$.
pub fn test_ipca_alpha(
    panel: &EquityPanel,
    config: &IpcaConfig,
    boot_config: &IpcaBootstrapConfig,
) -> Result<IpcaAlphaTestResult> {
    let n_chars = panel.n_characteristics().ok_or_else(|| {
        FactorError::invalid_parameter(
            "characteristics",
            "None",
            "IPCA alpha test requires panel characteristic matrices Z_t",
        )
    })?;
    config.validate(n_chars, panel.n_periods())?;
    if boot_config.n_bootstraps == 0 {
        return Err(FactorError::invalid_parameter(
            "n_bootstraps",
            "0",
            "must be at least 1",
        ));
    }

    let managed = build_managed_portfolios(panel, config.transform, config.parallel)?;
    let flat = ManagedFlat::from_managed(&managed)?;
    let l = flat.l;
    let t = flat.t;

    let mut unres_cfg = *config;
    unres_cfg.include_alpha = true;
    let unres_fit = fit_ipca_managed_core(&managed, &unres_cfg, None)?;
    let ga = unres_fit.gamma_alpha.as_deref().ok_or_else(|| {
        FactorError::numerical_instability(
            "test_ipca_alpha",
            "unrestricted IPCA fit did not return gamma_alpha",
        )
    })?;
    let wald_stat = neumaier_dot(ga, ga);

    let mut res_cfg = *config;
    res_cfg.include_alpha = false;
    let null_fit = fit_ipca_managed_core(&managed, &res_cfg, None)?;
    let (null_fitted, null_resids) = managed_fitted_and_residuals_flat(&flat, &null_fit);

    let b_count = boot_config.n_bootstraps;
    let mut streams = build_bootstrap_streams(boot_config.seed, b_count);
    let mut boot_fit_cfg = unres_cfg;
    boot_fit_cfg.parallel = false;

    let n_threads = if boot_config.parallel && b_count >= 4 {
        worker_count().min(b_count)
    } else {
        1
    };

    let mut stats_res: Vec<Result<f64>> = (0..b_count).map(|_| Ok(0.0)).collect();
    if n_threads <= 1 {
        let mut ws = IpcaWorkspace::new(l, t, boot_fit_cfg.n_factors, true, false);
        let mut pseudo_x = vec![0.0_f64; t * l];
        for (b, slot) in stats_res.iter_mut().enumerate() {
            *slot = (|| -> Result<f64> {
                fill_pseudo_x_flat(
                    &null_fitted,
                    &null_resids,
                    l,
                    t,
                    &mut streams[b],
                    boot_config.wild_dist,
                    &mut pseudo_x,
                )?;
                fit_ipca_flat_in_place(
                    &pseudo_x,
                    &flat.w_flat,
                    &flat.w_sym,
                    &flat.active_counts_f64,
                    flat.total_return_ss,
                    l,
                    t,
                    &boot_fit_cfg,
                    None,
                    &mut ws,
                    false,
                )?;
                Ok(sum_sq_unrolled4(&ws.gamma_alpha))
            })();
        }
    } else {
        let chunk_size = b_count.div_ceil(n_threads);
        thread::scope(|scope| {
            let flat_ref = &flat;
            let fitted_ref = &null_fitted;
            let resids_ref = &null_resids;
            let wild_dist = boot_config.wild_dist;

            for (stat_chunk, rng_chunk) in stats_res
                .chunks_mut(chunk_size)
                .zip(streams.chunks_mut(chunk_size))
            {
                scope.spawn(move || {
                    let mut ws = IpcaWorkspace::new(l, t, boot_fit_cfg.n_factors, true, false);
                    let mut pseudo_x = vec![0.0_f64; t * l];
                    for (slot, rng) in stat_chunk.iter_mut().zip(rng_chunk.iter_mut()) {
                        *slot = (|| -> Result<f64> {
                            fill_pseudo_x_flat(
                                fitted_ref,
                                resids_ref,
                                l,
                                t,
                                rng,
                                wild_dist,
                                &mut pseudo_x,
                            )?;
                            fit_ipca_flat_in_place(
                                &pseudo_x,
                                &flat_ref.w_flat,
                                &flat_ref.w_sym,
                                &flat_ref.active_counts_f64,
                                flat_ref.total_return_ss,
                                l,
                                t,
                                &boot_fit_cfg,
                                None,
                                &mut ws,
                                false,
                            )?;
                            Ok(sum_sq_unrolled4(&ws.gamma_alpha))
                        })();
                    }
                });
            }
        });
    }

    let mut bootstrap_stats = Vec::with_capacity(b_count);
    let mut exceed = 0usize;
    for r in stats_res {
        let w_b = r?;
        if w_b >= wald_stat {
            exceed += 1;
        }
        bootstrap_stats.push(w_b);
    }

    let p_value = ((1 + exceed) as f64) / ((b_count + 1) as f64);
    Ok(IpcaAlphaTestResult {
        wald_stat,
        p_value,
        bootstrap_stats,
    })
}

/// Run the KPS (2019) wild residual bootstrap test of $H_0: \gamma_{\beta,\ell} = 0$
/// for a single firm characteristic $\ell$.
pub fn test_ipca_characteristic(
    panel: &EquityPanel,
    characteristic_index: usize,
    config: &IpcaConfig,
    boot_config: &IpcaBootstrapConfig,
) -> Result<IpcaCharacteristicTestResult> {
    let n_chars = panel.n_characteristics().ok_or_else(|| {
        FactorError::invalid_parameter(
            "characteristics",
            "None",
            "IPCA characteristic test requires panel characteristic matrices Z_t",
        )
    })?;
    config.validate(n_chars, panel.n_periods())?;
    if characteristic_index >= n_chars {
        return Err(FactorError::invalid_parameter(
            "characteristic_index",
            format!("{characteristic_index}"),
            format!("must be strictly less than L ({n_chars})"),
        ));
    }
    if n_chars <= config.n_factors {
        return Err(FactorError::invalid_parameter(
            "characteristic_index",
            format!("{characteristic_index}"),
            format!(
                "requires L ({n_chars}) > K ({}) to impose H0: gamma_{{beta,l}} = 0",
                config.n_factors
            ),
        ));
    }
    if boot_config.n_bootstraps == 0 {
        return Err(FactorError::invalid_parameter(
            "n_bootstraps",
            "0",
            "must be at least 1",
        ));
    }

    let managed = build_managed_portfolios(panel, config.transform, config.parallel)?;
    let flat = ManagedFlat::from_managed(&managed)?;
    let l = flat.l;
    let t = flat.t;
    let k = config.n_factors;

    // Unconstrained IPCA estimate and Wald statistic W_{beta, ell} = ||gamma_{beta, ell}||_2^2.
    let full_fit = fit_ipca_managed_core(&managed, config, None)?;
    let row_ell = full_fit.gamma_beta.row(characteristic_index)?;
    let wald_stat = neumaier_dot(row_ell, row_ell);

    // Null-constrained IPCA estimate with row `characteristic_index` of Gamma_beta fixed to 0.
    let null_fit = fit_ipca_managed_core(&managed, config, Some(characteristic_index))?;
    let (null_fitted, null_resids) = managed_fitted_and_residuals_flat(&flat, &null_fit);

    let b_count = boot_config.n_bootstraps;
    let mut streams = build_bootstrap_streams(boot_config.seed, b_count);
    let mut boot_fit_cfg = *config;
    boot_fit_cfg.parallel = false;

    let n_threads = if boot_config.parallel && b_count >= 4 {
        worker_count().min(b_count)
    } else {
        1
    };

    let mut stats_res: Vec<Result<f64>> = (0..b_count).map(|_| Ok(0.0)).collect();
    if n_threads <= 1 {
        let mut ws = IpcaWorkspace::new(l, t, k, boot_fit_cfg.include_alpha, false);
        let mut pseudo_x = vec![0.0_f64; t * l];
        for (b, slot) in stats_res.iter_mut().enumerate() {
            *slot = (|| -> Result<f64> {
                fill_pseudo_x_flat(
                    &null_fitted,
                    &null_resids,
                    l,
                    t,
                    &mut streams[b],
                    boot_config.wild_dist,
                    &mut pseudo_x,
                )?;
                fit_ipca_flat_in_place(
                    &pseudo_x,
                    &flat.w_flat,
                    &flat.w_sym,
                    &flat.active_counts_f64,
                    flat.total_return_ss,
                    l,
                    t,
                    &boot_fit_cfg,
                    None,
                    &mut ws,
                    false,
                )?;
                let row_b =
                    &ws.gamma_beta[characteristic_index * k..(characteristic_index + 1) * k];
                Ok(sum_sq_unrolled4(row_b))
            })();
        }
    } else {
        let chunk_size = b_count.div_ceil(n_threads);
        thread::scope(|scope| {
            let flat_ref = &flat;
            let fitted_ref = &null_fitted;
            let resids_ref = &null_resids;
            let wild_dist = boot_config.wild_dist;

            for (stat_chunk, rng_chunk) in stats_res
                .chunks_mut(chunk_size)
                .zip(streams.chunks_mut(chunk_size))
            {
                scope.spawn(move || {
                    let mut ws = IpcaWorkspace::new(l, t, k, boot_fit_cfg.include_alpha, false);
                    let mut pseudo_x = vec![0.0_f64; t * l];
                    for (slot, rng) in stat_chunk.iter_mut().zip(rng_chunk.iter_mut()) {
                        *slot = (|| -> Result<f64> {
                            fill_pseudo_x_flat(
                                fitted_ref,
                                resids_ref,
                                l,
                                t,
                                rng,
                                wild_dist,
                                &mut pseudo_x,
                            )?;
                            fit_ipca_flat_in_place(
                                &pseudo_x,
                                &flat_ref.w_flat,
                                &flat_ref.w_sym,
                                &flat_ref.active_counts_f64,
                                flat_ref.total_return_ss,
                                l,
                                t,
                                &boot_fit_cfg,
                                None,
                                &mut ws,
                                false,
                            )?;
                            let row_b = &ws.gamma_beta
                                [characteristic_index * k..(characteristic_index + 1) * k];
                            Ok(sum_sq_unrolled4(row_b))
                        })();
                    }
                });
            }
        });
    }

    let mut bootstrap_stats = Vec::with_capacity(b_count);
    let mut exceed = 0usize;
    for r in stats_res {
        let w_b = r?;
        if w_b >= wald_stat {
            exceed += 1;
        }
        bootstrap_stats.push(w_b);
    }

    let p_value = ((1 + exceed) as f64) / ((b_count + 1) as f64);
    Ok(IpcaCharacteristicTestResult {
        characteristic_index,
        wald_stat,
        p_value,
        bootstrap_stats,
    })
}

/// Elementwise wild-bootstrap standard errors, $t$-statistics, and two-sided
/// $p$-values for IPCA parameter matrices $(\hat{\Gamma}_\beta, \hat{\Gamma}_\alpha, \bar{f})$.
#[derive(Debug, Clone)]
pub struct IpcaBootstrapInference {
    /// Point estimation result.
    pub estimate: IpcaResult,
    /// Bootstrap standard errors for $\hat{\Gamma}_\beta \in \mathbb{R}^{L \times K}$.
    pub gamma_beta_se: Matrix,
    /// Elementwise $t$-statistics $\hat{\Gamma}_{\beta,\ell,k} / \text{SE}(\hat{\Gamma}_{\beta,\ell,k})$.
    pub gamma_beta_t: Matrix,
    /// Two-sided asymptotic normal $p$-values for $\hat{\Gamma}_\beta$.
    pub gamma_beta_p: Matrix,
    /// Optional bootstrap standard errors for $\hat{\Gamma}_\alpha \in \mathbb{R}^L$.
    pub gamma_alpha_se: Option<Vec<f64>>,
    /// Optional $t$-statistics for $\hat{\Gamma}_\alpha \in \mathbb{R}^L$.
    pub gamma_alpha_t: Option<Vec<f64>>,
    /// Optional two-sided $p$-values for $\hat{\Gamma}_\alpha \in \mathbb{R}^L$.
    pub gamma_alpha_p: Option<Vec<f64>>,
    /// Bootstrap standard errors for latent factor mean premia $\bar{f} \in \mathbb{R}^K$.
    pub factor_mean_se: Vec<f64>,
    /// Bootstrap $t$-statistics for latent factor mean premia $\bar{f} \in \mathbb{R}^K$.
    pub factor_mean_t: Vec<f64>,
    /// Two-sided $p$-values for latent factor mean premia $\bar{f} \in \mathbb{R}^K$.
    pub factor_mean_p: Vec<f64>,
}

/// Align bootstrap factor columns to the point estimate `ref_gb` in-place into flat output
/// slices (zero allocations).
#[allow(clippy::too_many_arguments)]
fn align_bootstrap_columns_into(
    ref_s: &[f64],
    boot_s: &[f64],
    boot_factors: &[f64],
    l: usize,
    t: usize,
    k: usize,
    used: &mut [bool],
    aligned_gb: &mut [f64],
    aligned_means: &mut [f64],
) {
    used[..k].fill(false);
    let inv_t = 1.0 / (t as f64);

    for target_col in 0..k {
        let mut best_col = 0usize;
        let mut best_abs_corr = -1.0_f64;
        let mut best_sign = 1.0_f64;
        for cand_col in 0..k {
            if used[cand_col] {
                continue;
            }
            let mut dot = 0.0;
            for r in 0..l {
                dot += ref_s[r * k + target_col] * boot_s[r * k + cand_col];
            }
            if dot.abs() > best_abs_corr {
                best_abs_corr = dot.abs();
                best_col = cand_col;
                best_sign = if dot >= 0.0 { 1.0 } else { -1.0 };
            }
        }
        used[best_col] = true;
        for r in 0..l {
            aligned_gb[r * k + target_col] = best_sign * boot_s[r * k + best_col];
        }
        let mean_col = neumaier_sum(&boot_factors[best_col * t..(best_col + 1) * t]) * inv_t;
        aligned_means[target_col] = best_sign * mean_col;
    }
}

/// Compute elementwise wild residual bootstrap standard errors, $t$-statistics,
/// and two-sided $p$-values for all IPCA parameters $(\hat{\Gamma}_\beta, \hat{\Gamma}_\alpha, \bar{f})$.
pub fn bootstrap_ipca_inference(
    panel: &EquityPanel,
    config: &IpcaConfig,
    boot_config: &IpcaBootstrapConfig,
) -> Result<IpcaBootstrapInference> {
    let n_chars = panel.n_characteristics().ok_or_else(|| {
        FactorError::invalid_parameter(
            "characteristics",
            "None",
            "bootstrap_ipca_inference requires panel characteristic matrices Z_t",
        )
    })?;
    config.validate(n_chars, panel.n_periods())?;
    if boot_config.n_bootstraps < 2 {
        return Err(FactorError::insufficient_observations(
            2,
            boot_config.n_bootstraps,
            "bootstrap_ipca_inference (requires at least 2 bootstrap replications)",
        ));
    }

    let managed = build_managed_portfolios(panel, config.transform, config.parallel)?;
    let flat = ManagedFlat::from_managed(&managed)?;
    let estimate = fit_ipca_managed_core(&managed, config, None)?;
    let (fitted, resids) = managed_fitted_and_residuals_flat(&flat, &estimate);

    let l = n_chars;
    let t = flat.t;
    let k = config.n_factors;
    let lk = l * k;
    let b_count = boot_config.n_bootstraps;
    let mut streams = build_bootstrap_streams(boot_config.seed, b_count);
    let mut boot_fit_cfg = *config;
    boot_fit_cfg.parallel = false;

    let n_threads = if boot_config.parallel && b_count >= 4 {
        worker_count().min(b_count)
    } else {
        1
    };

    // Contiguous flat draw storage keeps memory compact and preserves deterministic Welford reduction order.
    let mut gb_draws = vec![0.0_f64; b_count * lk];
    let mut ga_draws = if config.include_alpha {
        vec![0.0_f64; b_count * l]
    } else {
        Vec::new()
    };
    let mut fm_draws = vec![0.0_f64; b_count * k];
    let mut draw_errs: Vec<Result<()>> = (0..n_threads).map(|_| Ok(())).collect();

    if n_threads <= 1 {
        let mut ws = IpcaWorkspace::new(l, t, k, boot_fit_cfg.include_alpha, false);
        let mut pseudo_x = vec![0.0_f64; t * l];
        let ref_s = estimate.gamma_beta.as_slice();
        for b in 0..b_count {
            fill_pseudo_x_flat(
                &fitted,
                &resids,
                l,
                t,
                &mut streams[b],
                boot_config.wild_dist,
                &mut pseudo_x,
            )?;
            fit_ipca_flat_in_place(
                &pseudo_x,
                &flat.w_flat,
                &flat.w_sym,
                &flat.active_counts_f64,
                flat.total_return_ss,
                l,
                t,
                &boot_fit_cfg,
                None,
                &mut ws,
                false,
            )?;
            align_bootstrap_columns_into(
                ref_s,
                &ws.gamma_beta,
                &ws.factors,
                l,
                t,
                k,
                &mut ws.align_used,
                &mut gb_draws[b * lk..(b + 1) * lk],
                &mut fm_draws[b * k..(b + 1) * k],
            );
            if config.include_alpha {
                ga_draws[b * l..(b + 1) * l].copy_from_slice(&ws.gamma_alpha);
            }
        }
    } else {
        let chunk_size = b_count.div_ceil(n_threads);
        thread::scope(|scope| {
            let flat_ref = &flat;
            let fitted_ref = &fitted;
            let resids_ref = &resids;
            let ref_s = estimate.gamma_beta.as_slice();
            let wild_dist = boot_config.wild_dist;
            let inc_alpha = config.include_alpha;

            let mut rem_gb = gb_draws.as_mut_slice();
            let mut rem_ga = ga_draws.as_mut_slice();
            let mut rem_fm = fm_draws.as_mut_slice();
            let mut rem_rng = streams.as_mut_slice();
            let mut rem_err = draw_errs.as_mut_slice();

            let mut done = 0usize;
            while done < b_count {
                let take = chunk_size.min(b_count - done);
                let (gb_chunk, gb_rest) = rem_gb.split_at_mut(take * lk);
                let (fm_chunk, fm_rest) = rem_fm.split_at_mut(take * k);
                let (rng_chunk, rng_rest) = rem_rng.split_at_mut(take);
                let (err_slot, err_rest) = rem_err.split_at_mut(1);
                let ga_chunk = if inc_alpha {
                    let (c, r) = rem_ga.split_at_mut(take * l);
                    rem_ga = r;
                    c
                } else {
                    &mut []
                };
                rem_gb = gb_rest;
                rem_fm = fm_rest;
                rem_rng = rng_rest;
                rem_err = err_rest;
                done += take;

                scope.spawn(move || {
                    let mut ws = IpcaWorkspace::new(l, t, k, inc_alpha, false);
                    let mut pseudo_x = vec![0.0_f64; t * l];
                    for local_b in 0..take {
                        let step = (|| -> Result<()> {
                            fill_pseudo_x_flat(
                                fitted_ref,
                                resids_ref,
                                l,
                                t,
                                &mut rng_chunk[local_b],
                                wild_dist,
                                &mut pseudo_x,
                            )?;
                            fit_ipca_flat_in_place(
                                &pseudo_x,
                                &flat_ref.w_flat,
                                &flat_ref.w_sym,
                                &flat_ref.active_counts_f64,
                                flat_ref.total_return_ss,
                                l,
                                t,
                                &boot_fit_cfg,
                                None,
                                &mut ws,
                                false,
                            )?;
                            align_bootstrap_columns_into(
                                ref_s,
                                &ws.gamma_beta,
                                &ws.factors,
                                l,
                                t,
                                k,
                                &mut ws.align_used,
                                &mut gb_chunk[local_b * lk..(local_b + 1) * lk],
                                &mut fm_chunk[local_b * k..(local_b + 1) * k],
                            );
                            if inc_alpha {
                                ga_chunk[local_b * l..(local_b + 1) * l]
                                    .copy_from_slice(&ws.gamma_alpha);
                            }
                            Ok(())
                        })();
                        if let Err(e) = step {
                            err_slot[0] = Err(e);
                            return;
                        }
                    }
                });
            }
        });
        for r in draw_errs {
            r?;
        }
    }

    let mut gb_stats = vec![WelfordStats::new(); lk];
    let mut ga_stats = vec![WelfordStats::new(); if config.include_alpha { l } else { 0 }];
    let mut fm_stats = vec![WelfordStats::new(); k];

    for b in 0..b_count {
        for (idx, &v) in gb_draws[b * lk..(b + 1) * lk].iter().enumerate() {
            gb_stats[idx].update(v)?;
        }
        if config.include_alpha {
            for (idx, &v) in ga_draws[b * l..(b + 1) * l].iter().enumerate() {
                ga_stats[idx].update(v)?;
            }
        }
        for (idx, &v) in fm_draws[b * k..(b + 1) * k].iter().enumerate() {
            fm_stats[idx].update(v)?;
        }
    }

    let gb_est = estimate.gamma_beta.as_slice();
    let mut gb_se = Vec::with_capacity(lk);
    let mut gb_t = Vec::with_capacity(lk);
    let mut gb_p = Vec::with_capacity(lk);
    for (idx, w) in gb_stats.iter().enumerate() {
        let se = w.variance_unbiased()?.sqrt();
        let t_val = if se > (1e-14 * gb_est[idx].abs()).max(1e-300) {
            gb_est[idx] / se
        } else {
            0.0
        };
        let p_val = normal_two_sided_pvalue(t_val)?;
        gb_se.push(se);
        gb_t.push(t_val);
        gb_p.push(p_val);
    }

    let (gamma_alpha_se, gamma_alpha_t, gamma_alpha_p) = if let Some(ga_est) = &estimate.gamma_alpha
    {
        let mut se_vec = Vec::with_capacity(l);
        let mut t_vec = Vec::with_capacity(l);
        let mut p_vec = Vec::with_capacity(l);
        for (idx, w) in ga_stats.iter().enumerate() {
            let se = w.variance_unbiased()?.sqrt();
            let t_val = if se > (1e-14 * ga_est[idx].abs()).max(1e-300) {
                ga_est[idx] / se
            } else {
                0.0
            };
            let p_val = normal_two_sided_pvalue(t_val)?;
            se_vec.push(se);
            t_vec.push(t_val);
            p_vec.push(p_val);
        }
        (Some(se_vec), Some(t_vec), Some(p_vec))
    } else {
        (None, None, None)
    };

    let mut factor_mean_se = Vec::with_capacity(k);
    let mut factor_mean_t = Vec::with_capacity(k);
    let mut factor_mean_p = Vec::with_capacity(k);
    for (idx, w) in fm_stats.iter().enumerate() {
        let se = w.variance_unbiased()?.sqrt();
        let t_val = if se > (1e-14 * estimate.factor_means[idx].abs()).max(1e-300) {
            estimate.factor_means[idx] / se
        } else {
            0.0
        };
        let p_val = normal_two_sided_pvalue(t_val)?;
        factor_mean_se.push(se);
        factor_mean_t.push(t_val);
        factor_mean_p.push(p_val);
    }

    Ok(IpcaBootstrapInference {
        estimate,
        gamma_beta_se: Matrix::from_vec(l, k, gb_se)?,
        gamma_beta_t: Matrix::from_vec(l, k, gb_t)?,
        gamma_beta_p: Matrix::from_vec(l, k, gb_p)?,
        gamma_alpha_se,
        gamma_alpha_t,
        gamma_alpha_p,
        factor_mean_se,
        factor_mean_t,
        factor_mean_p,
    })
}
