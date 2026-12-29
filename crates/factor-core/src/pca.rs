//! Connor & Korajczyk (1986, JFE) Asymptotic Principal Components Analysis
//! with Bai & Ng (2002, Econometrica) and Ahn & Horenstein (2013, Econometrica)
//! factor-number selection criteria.

use std::thread;

use crate::error::{FactorError, Result};
use crate::linalg::{
    dot_unrolled4, gram_aat_scaled, gram_ata_scaled, matmul, sum_sq_unrolled4, symmetric_eigen,
    top_k_symmetric_subspace, worker_count, EigenConfig, EigenSolverMethod, Matrix, WelfordStats,
};
use crate::panel::EquityPanel;
use crate::stats::{
    newey_west_cov, normal_two_sided_pvalue, student_t_two_sided_pvalue, HacConfig,
};

/// Demeaning transformation applied to the return panel $R \in \mathbb{R}^{N \times T}$
/// prior to extracting principal components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemeanMode {
    /// Raw excess returns $\tilde{R} = R$ (Connor & Korajczyk 1986 default).
    None,
    /// Subtract each asset's time-series mean: $\tilde{R} = R M_T$ (Giglio & Xiu Pass 1).
    TimeSeries,
    /// Subtract each period's cross-sectional mean: $\tilde{R} = M_N R$.
    CrossSection,
    /// Double-demeaned panel: $\tilde{R} = M_N R M_T$.
    Double,
}

/// Identification normalization convention for factors $\hat{F}$ and loadings $\hat{\Lambda}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcaNormalization {
    /// $\frac{1}{T}\hat{F}\hat{F}' = I_K$ and $\frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = D_K$
    /// (Connor & Korajczyk 1986; Bai & Ng 2002).
    FactorsOrthogonal,
    /// $\frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = I_K$ and $\frac{1}{T}\hat{F}\hat{F}' = D_K$
    /// (Bai 2003 loadings-normalized convention).
    LoadingsOrthogonal,
}

/// Indicates which dual Gram matrix was eigendecomposed for efficiency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcaDualForm {
    /// Cross-sectional dual $\Omega_T = \frac{1}{NT}\tilde{R}'\tilde{R} \in \mathbb{R}^{T \times T}$ ($T \le N$).
    SmallT,
    /// Time-series dual $\Omega_N = \frac{1}{NT}\tilde{R}\tilde{R}' \in \mathbb{R}^{N \times N}$ ($N < T$).
    SmallN,
}

/// Configuration for Connor-Korajczyk Asymptotic PCA.
#[derive(Debug, Clone, Copy)]
pub struct PcaConfig {
    /// Number of latent factors $K$ to extract.
    pub n_factors: usize,
    /// Symmetric eigensolver backend (Cyclic Jacobi, Symmetric Lanczos, or Auto).
    pub solver: EigenSolverMethod,
    /// Eigensolver convergence and parallelism controls.
    pub eigen_config: EigenConfig,
    /// Pre-estimation demeaning transformation.
    pub demean: DemeanMode,
    /// Identification normalization for $(\hat{\Lambda}, \hat{F})$.
    pub normalization: PcaNormalization,
    /// Optional $k_{\max}$ to compute Bai-Ng (2002) and Ahn-Horenstein (2013) criteria.
    pub max_factors_ic: Option<usize>,
    /// Maximum Stock-Watson EM iterations when an unbalanced mask is present.
    pub em_max_iter: usize,
    /// Relative Frobenius tolerance for EM completion on unbalanced panels.
    pub em_tol: f64,
}

impl PcaConfig {
    /// Create a standard Connor-Korajczyk (1986) configuration for `n_factors` factors.
    pub fn new(n_factors: usize) -> Self {
        Self {
            n_factors,
            solver: EigenSolverMethod::Auto,
            eigen_config: EigenConfig::default(),
            demean: DemeanMode::None,
            normalization: PcaNormalization::FactorsOrthogonal,
            max_factors_ic: None,
            em_max_iter: 200,
            em_tol: 1e-10,
        }
    }

    /// Validate configuration parameters against panel shape `(n_assets, n_periods)`.
    pub fn validate(&self, n_assets: usize, n_periods: usize) -> Result<()> {
        let min_dim = n_assets.min(n_periods);
        if self.n_factors == 0 || self.n_factors > min_dim {
            return Err(FactorError::invalid_parameter(
                "n_factors",
                format!("{}", self.n_factors),
                format!("must satisfy 1 <= K <= min(N, T) ({min_dim})"),
            ));
        }
        if let Some(k_max) = self.max_factors_ic {
            if k_max == 0 || k_max >= min_dim {
                return Err(FactorError::invalid_parameter(
                    "max_factors_ic",
                    format!("{k_max}"),
                    format!("must satisfy 1 <= k_max < min(N, T) ({min_dim})"),
                ));
            }
        }
        if !self.em_tol.is_finite() || self.em_tol <= 0.0 {
            return Err(FactorError::invalid_parameter(
                "em_tol",
                format!("{}", self.em_tol),
                "must be finite and strictly positive",
            ));
        }
        Ok(())
    }
}

/// Bai & Ng (2002) and Ahn & Horenstein (2013) factor-count selection criteria
/// evaluated over $k = 0, 1, \dots, k_{\max}$ (for $IC/PC$) and $k = 1, \dots, k_{\max}$
/// (for $ER/GR$).
#[derive(Debug, Clone)]
pub struct InformationCriteria {
    /// Maximum candidate factor count $k_{\max}$ evaluated.
    pub k_max: usize,
    /// Residual mean squared errors $V(k) = \frac{1}{NT}\|\tilde{R} - \hat{\Lambda}_k \hat{F}_k\|_F^2$ for $k = 0 \dots k_{\max}$.
    pub mse_by_k: Vec<f64>,
    /// Bai-Ng $IC_{p1}(k)$ for $k = 0 \dots k_{\max}$.
    pub ic_p1: Vec<f64>,
    /// Bai-Ng $IC_{p2}(k)$ for $k = 0 \dots k_{\max}$.
    pub ic_p2: Vec<f64>,
    /// Bai-Ng $IC_{p3}(k)$ for $k = 0 \dots k_{\max}$.
    pub ic_p3: Vec<f64>,
    /// Bai-Ng $PC_{p1}(k)$ for $k = 0 \dots k_{\max}$.
    pub pc_p1: Vec<f64>,
    /// Bai-Ng $PC_{p2}(k)$ for $k = 0 \dots k_{\max}$.
    pub pc_p2: Vec<f64>,
    /// Bai-Ng $PC_{p3}(k)$ for $k = 0 \dots k_{\max}$.
    pub pc_p3: Vec<f64>,
    /// Optimal factor count minimizing $IC_{p1}$.
    pub k_opt_ic1: usize,
    /// Optimal factor count minimizing $IC_{p2}$.
    pub k_opt_ic2: usize,
    /// Optimal factor count minimizing $IC_{p3}$.
    pub k_opt_ic3: usize,
    /// Ahn-Horenstein Eigenvalue Ratios $ER(k) = \hat{\mu}_k / \hat{\mu}_{k+1}$ for $k = 1 \dots k_{\max}$.
    pub er_ratio: Vec<f64>,
    /// Ahn-Horenstein Growth Ratios $GR(k)$ for $k = 1 \dots k_{\max}$.
    pub gr_ratio: Vec<f64>,
    /// Optimal factor count maximizing $ER(k)$.
    pub k_opt_er: usize,
    /// Optimal factor count maximizing $GR(k)$.
    pub k_opt_gr: usize,
}

/// Output of Connor & Korajczyk (1986) Asymptotic PCA.
#[derive(Debug, Clone)]
pub struct PcaResult {
    /// Extracted latent factor matrix $\hat{F} \in \mathbb{R}^{K \times T}$.
    pub factors: Matrix,
    /// Estimated factor loading matrix $\hat{\Lambda} \in \mathbb{R}^{N \times K}$.
    pub loadings: Matrix,
    /// Top-$K$ eigenvalues $\hat{\mu}_1 \ge \dots \ge \hat{\mu}_K$ of $\Omega = \frac{1}{NT}\tilde{R}'\tilde{R}$.
    pub eigenvalues: Vec<f64>,
    /// Fraction of total variance explained by each extracted factor.
    pub explained_variance_ratio: Vec<f64>,
    /// Cumulative explained variance fraction across factors $1 \dots K$.
    pub cumulative_variance_ratio: Vec<f64>,
    /// Panel-wide total $R^2 = 1 - \|\tilde{R} - \hat{\Lambda}\hat{F}\|_F^2 / \|\tilde{R}\|_F^2$.
    pub total_r2: f64,
    /// Per-asset time-series $R^2_i$ (length $N$).
    pub asset_r2: Vec<f64>,
    /// Residual matrix $\hat{E} = \tilde{R} - \hat{\Lambda}\hat{F} \in \mathbb{R}^{N \times T}$.
    pub residuals: Matrix,
    /// Mean squared residual variance $V(K) = \frac{1}{NT}\|\hat{E}\|_F^2$.
    pub sigma_sq_hat: f64,
    /// Dual Gram form chosen (`SmallT` or `SmallN`).
    pub dual_form: PcaDualForm,
    /// Optional factor-count selection criteria if `max_factors_ic` was requested.
    pub information_criteria: Option<InformationCriteria>,
}

/// Demean an `n x t` row-major buffer `data` in-place using preallocated scratch slices
/// `row_means` (length `n`) and `col_means` (length `t`).
fn demean_slice_in_place(
    data: &mut [f64],
    n: usize,
    t: usize,
    mode: DemeanMode,
    row_means: &mut [f64],
    col_means: &mut [f64],
) -> Result<()> {
    match mode {
        DemeanMode::None => {}
        DemeanMode::TimeSeries => {
            if t == 0 {
                return Err(FactorError::insufficient_observations(
                    1,
                    0,
                    "demean_slice_in_place",
                ));
            }
            let inv_t = 1.0 / (t as f64);
            let t4 = (t / 4) * 4;
            for i in 0..n {
                let off = i * t;
                let row = &mut data[off..off + t];
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                for c in row[..t4].chunks_exact(4) {
                    s0 += c[0];
                    s1 += c[1];
                    s2 += c[2];
                    s3 += c[3];
                }
                let mut tail = 0.0_f64;
                for &v in &row[t4..] {
                    tail += v;
                }
                let mean = (((s0 + s1) + (s2 + s3)) + tail) * inv_t;
                for v in row.iter_mut() {
                    *v -= mean;
                }
            }
        }
        DemeanMode::CrossSection => {
            for j in 0..t {
                let mut w = WelfordStats::new();
                for i in 0..n {
                    w.update(data[i * t + j])?;
                }
                let mean = w.mean()?;
                for i in 0..n {
                    data[i * t + j] -= mean;
                }
            }
        }
        DemeanMode::Double => {
            let mut grand = WelfordStats::new();
            for (i, rm_slot) in row_means[..n].iter_mut().enumerate() {
                let mut w = WelfordStats::new();
                let off = i * t;
                for j in 0..t {
                    let v = data[off + j];
                    w.update(v)?;
                    grand.update(v)?;
                }
                *rm_slot = w.mean()?;
            }
            for (j, cm_slot) in col_means[..t].iter_mut().enumerate() {
                let mut w = WelfordStats::new();
                for i in 0..n {
                    w.update(data[i * t + j])?;
                }
                *cm_slot = w.mean()?;
            }
            let grand_mean = grand.mean()?;
            for (i, &rm) in row_means[..n].iter().enumerate() {
                let off = i * t;
                for (j, &cm) in col_means[..t].iter().enumerate() {
                    data[off + j] = data[off + j] - rm - cm + grand_mean;
                }
            }
        }
    }
    Ok(())
}

/// Apply the requested demeaning transformation to an $N \times T$ return matrix.
fn demean_matrix(returns: &Matrix, mode: DemeanMode) -> Result<Matrix> {
    let n = returns.nrows();
    let t = returns.ncols();
    if mode == DemeanMode::None {
        return Ok(returns.clone());
    }
    let mut data = returns.as_slice().to_vec();
    let (mut row_means, mut col_means) = if mode == DemeanMode::Double {
        (vec![0.0_f64; n], vec![0.0_f64; t])
    } else {
        (Vec::new(), Vec::new())
    };
    demean_slice_in_place(&mut data, n, t, mode, &mut row_means, &mut col_means)?;
    Matrix::from_vec(n, t, data)
}

/// Core balanced asymptotic PCA on an already-demeaned matrix `r_tilde` ($N \times T$).
fn asymptotic_pca_balanced(r_tilde: &Matrix, config: &PcaConfig) -> Result<PcaResult> {
    let n = r_tilde.nrows();
    let t = r_tilde.ncols();
    let k = config.n_factors;
    let nt = (n * t) as f64;
    let tss = {
        let fn_norm = r_tilde.frobenius_norm();
        fn_norm * fn_norm
    };
    if tss <= 0.0 || !tss.is_finite() {
        return Err(FactorError::numerical_instability(
            "asymptotic_pca",
            "demeaned return panel has zero total sum of squares",
        ));
    }

    let total_var = tss / nt;
    let neg_clamp = -1e-12 * total_var;
    let deg_thresh = 1e-14 * total_var;

    let k_need = match config.max_factors_ic {
        Some(k_max) => k.max(k_max + 1),
        None => k,
    };

    let (dual_form, all_evals, loadings, factors) = if t <= n {
        let omega_t = gram_ata_scaled(r_tilde, 1.0 / nt, config.eigen_config.parallel)?;
        let eig = symmetric_eigen(&omega_t, k_need, config.solver, &config.eigen_config)?;
        let evals: Vec<f64> = eig
            .eigenvalues
            .iter()
            .map(|&v| if v < 0.0 && v > neg_clamp { 0.0 } else { v })
            .collect();

        // Extract top-K eigenvectors U_K (T x K).
        let q_full = eig.eigenvectors.as_slice();
        let q_cols = eig.eigenvectors.ncols();
        let mut u_k_data = vec![0.0_f64; t * k];
        for row in 0..t {
            for col in 0..k {
                u_k_data[row * k + col] = q_full[row * q_cols + col];
            }
        }
        let u_k = Matrix::from_vec(t, k, u_k_data)?;

        let sqrt_t = (t as f64).sqrt();
        // FactorsOrthogonal: F = sqrt(T) * U_K', Lambda = (1/sqrt(T)) * R_tilde * U_K.
        let mut f_mat = u_k.transpose().scale(sqrt_t)?;
        let mut lam_mat =
            matmul(r_tilde, &u_k, config.eigen_config.parallel)?.scale(1.0 / sqrt_t)?;

        if config.normalization == PcaNormalization::LoadingsOrthogonal {
            for j in 0..k {
                let mu = evals[j];
                if mu <= deg_thresh {
                    return Err(FactorError::numerical_instability(
                        "asymptotic_pca",
                        format!("degenerate eigenvalue {mu:.3e} cannot be rescaled to LoadingsOrthogonal"),
                    ));
                }
                let s = mu.sqrt();
                let inv_s = 1.0 / s;
                let lam_slice = lam_mat.as_mut_slice();
                for i in 0..n {
                    lam_slice[i * k + j] *= inv_s;
                }
                let f_slice = f_mat.as_mut_slice();
                for period in 0..t {
                    f_slice[j * t + period] *= s;
                }
            }
        }

        (PcaDualForm::SmallT, evals, lam_mat, f_mat)
    } else {
        let omega_n = gram_aat_scaled(r_tilde, 1.0 / nt, config.eigen_config.parallel)?;
        let eig = symmetric_eigen(&omega_n, k_need, config.solver, &config.eigen_config)?;
        let evals: Vec<f64> = eig
            .eigenvalues
            .iter()
            .map(|&v| if v < 0.0 && v > neg_clamp { 0.0 } else { v })
            .collect();

        // Extract top-K eigenvectors V_K (N x K).
        let q_full = eig.eigenvectors.as_slice();
        let q_cols = eig.eigenvectors.ncols();
        let mut v_k_data = vec![0.0_f64; n * k];
        for row in 0..n {
            for col in 0..k {
                v_k_data[row * k + col] = q_full[row * q_cols + col];
            }
        }
        let v_k = Matrix::from_vec(n, k, v_k_data)?;

        let sqrt_n = (n as f64).sqrt();
        // LoadingsOrthogonal: Lambda = sqrt(N) * V_K, F = (1/sqrt(N)) * V_K' * R_tilde.
        let mut lam_mat = v_k.scale(sqrt_n)?;
        let vt = v_k.transpose();
        let mut f_mat = matmul(&vt, r_tilde, config.eigen_config.parallel)?.scale(1.0 / sqrt_n)?;

        if config.normalization == PcaNormalization::FactorsOrthogonal {
            for j in 0..k {
                let mu = evals[j];
                if mu <= deg_thresh {
                    return Err(FactorError::numerical_instability(
                        "asymptotic_pca",
                        format!("degenerate eigenvalue {mu:.3e} cannot be rescaled to FactorsOrthogonal"),
                    ));
                }
                let s = mu.sqrt();
                let inv_s = 1.0 / s;
                let lam_slice = lam_mat.as_mut_slice();
                for i in 0..n {
                    lam_slice[i * k + j] *= s;
                }
                let f_slice = f_mat.as_mut_slice();
                for period in 0..t {
                    f_slice[j * t + period] *= inv_s;
                }
            }
        }

        (PcaDualForm::SmallN, evals, lam_mat, f_mat)
    };

    let eigenvalues = all_evals[..k].to_vec();
    let mut explained_variance_ratio = Vec::with_capacity(k);
    let mut cumulative_variance_ratio = Vec::with_capacity(k);
    let mut cum = 0.0;
    for &mu in &eigenvalues {
        let ratio = (mu / total_var).clamp(0.0, 1.0);
        cum += ratio;
        explained_variance_ratio.push(ratio);
        cumulative_variance_ratio.push(cum.min(1.0));
    }

    // Fused residuals + RSS + per-asset R^2 in a single L1-friendly row pass
    // (eliminates separate fitted allocation, sub pass, Frobenius norm pass, and asset_r2 pass).
    let l_slice = loadings.as_slice();
    let f_slice = factors.as_slice();
    let r_slice = r_tilde.as_slice();
    let mut e_data = vec![0.0_f64; n * t];
    let mut asset_r2 = Vec::with_capacity(n);
    let mut rss = 0.0_f64;

    for i in 0..n {
        let off = i * t;
        let r_row = &r_slice[off..off + t];
        let e_row = &mut e_data[off..off + t];
        let lam_row = &l_slice[i * k..(i + 1) * k];
        e_row.copy_from_slice(r_row);
        for (c, &lam_ic) in lam_row.iter().enumerate() {
            if lam_ic != 0.0 {
                crate::linalg::axpy_unrolled4(e_row, -lam_ic, &f_slice[c * t..(c + 1) * t]);
            }
        }
        let tss_i = sum_sq_unrolled4(r_row);
        let rss_i = sum_sq_unrolled4(e_row);
        rss += rss_i;
        asset_r2.push(if tss_i > 0.0 {
            1.0 - rss_i / tss_i
        } else {
            0.0
        });
    }
    let residuals = Matrix::from_vec(n, t, e_data)?;
    let total_r2 = 1.0 - rss / tss;
    let sigma_sq_hat = rss / nt;

    let information_criteria = match config.max_factors_ic {
        Some(k_max) => Some(build_information_criteria(
            &all_evals, total_var, n, t, k_max,
        )?),
        None => None,
    };

    Ok(PcaResult {
        factors,
        loadings,
        eigenvalues,
        explained_variance_ratio,
        cumulative_variance_ratio,
        total_r2,
        asset_r2,
        residuals,
        sigma_sq_hat,
        dual_form,
        information_criteria,
    })
}

/// Connor & Korajczyk (1987) pairwise cross-sectional second-moment matrix
/// $(\Omega_T^{\text{unbal}})_{t,s} = \frac{1}{T N_{t,s}} \sum_{i : O_{i,t}=O_{i,s}=1} \tilde{r}_{i,t}\tilde{r}_{i,s}$
/// (scaled by $1/T$ so balanced panels match $\Omega_T = \frac{1}{NT}\tilde{R}'\tilde{R}$ identically).
///
/// Returns `(omega_t, overlap_counts)` where `omega_t` is $T \times T$ and
/// `overlap_counts` is row-major $N_{t,s}$ of length $T^2$.
pub fn connor_korajczyk_pairwise_gram(
    panel: &EquityPanel,
    demean: DemeanMode,
) -> Result<(Matrix, Vec<usize>)> {
    let n = panel.n_assets();
    let t = panel.n_periods();
    let raw = panel.returns.as_slice();
    let mask_opt = panel.observed_mask.as_deref();

    // Demean using observed entries only.
    let mut r_obs = raw.to_vec();
    match demean {
        DemeanMode::None => {}
        DemeanMode::TimeSeries => {
            for i in 0..n {
                let mut w = WelfordStats::new();
                for j in 0..t {
                    if mask_opt.is_none_or(|m| m[i * t + j]) {
                        w.update(r_obs[i * t + j])?;
                    }
                }
                let mu = if w.count() > 0 { w.mean()? } else { 0.0 };
                for j in 0..t {
                    if mask_opt.is_none_or(|m| m[i * t + j]) {
                        r_obs[i * t + j] -= mu;
                    }
                }
            }
        }
        DemeanMode::CrossSection => {
            for j in 0..t {
                let mut w = WelfordStats::new();
                for i in 0..n {
                    if mask_opt.is_none_or(|m| m[i * t + j]) {
                        w.update(r_obs[i * t + j])?;
                    }
                }
                let mu = if w.count() > 0 { w.mean()? } else { 0.0 };
                for i in 0..n {
                    if mask_opt.is_none_or(|m| m[i * t + j]) {
                        r_obs[i * t + j] -= mu;
                    }
                }
            }
        }
        DemeanMode::Double => {
            let mut row_mu = vec![0.0_f64; n];
            let mut col_mu = vec![0.0_f64; t];
            let mut grand = WelfordStats::new();
            for i in 0..n {
                let mut w = WelfordStats::new();
                for j in 0..t {
                    if mask_opt.is_none_or(|m| m[i * t + j]) {
                        let v = r_obs[i * t + j];
                        w.update(v)?;
                        grand.update(v)?;
                    }
                }
                row_mu[i] = if w.count() > 0 { w.mean()? } else { 0.0 };
            }
            for j in 0..t {
                let mut w = WelfordStats::new();
                for i in 0..n {
                    if mask_opt.is_none_or(|m| m[i * t + j]) {
                        w.update(r_obs[i * t + j])?;
                    }
                }
                col_mu[j] = if w.count() > 0 { w.mean()? } else { 0.0 };
            }
            let g_mu = if grand.count() > 0 {
                grand.mean()?
            } else {
                0.0
            };
            for i in 0..n {
                for j in 0..t {
                    if mask_opt.is_none_or(|m| m[i * t + j]) {
                        r_obs[i * t + j] = r_obs[i * t + j] - row_mu[i] - col_mu[j] + g_mu;
                    }
                }
            }
        }
    }

    // Transpose demeaned observations and mask to period-major T x N flat layout
    // so pairwise period inner products stream sequentially across contiguous asset slices.
    let mut rt_obs = vec![0.0_f64; t * n];
    for i in 0..n {
        let row_off = i * t;
        for p in 0..t {
            rt_obs[p * n + i] = r_obs[row_off + p];
        }
    }
    let mask_t: Option<Vec<bool>> = mask_opt.map(|m| {
        let mut mt = vec![false; t * n];
        for i in 0..n {
            let row_off = i * t;
            for p in 0..t {
                mt[p * n + i] = m[row_off + p];
            }
        }
        mt
    });

    let inv_t = 1.0 / (t as f64);
    let mut omega = vec![0.0_f64; t * t];
    let mut counts = vec![0usize; t * t];

    let compute_pair = |p: usize, s: usize| -> (f64, usize) {
        let rp = &rt_obs[p * n..(p + 1) * n];
        let rs = &rt_obs[s * n..(s + 1) * n];
        match mask_t.as_deref() {
            None => (dot_unrolled4(rp, rs) / (n as f64) * inv_t, n),
            Some(mt) => {
                let mp = &mt[p * n..(p + 1) * n];
                let ms = &mt[s * n..(s + 1) * n];
                let mut cnt = 0usize;
                let mut sum = 0.0_f64;
                for i in 0..n {
                    if mp[i] && ms[i] {
                        cnt += 1;
                        sum += rp[i] * rs[i];
                    }
                }
                let val = if cnt > 0 {
                    (sum / (cnt as f64)) * inv_t
                } else {
                    0.0
                };
                (val, cnt)
            }
        }
    };

    let n_threads = if t >= 32 && n * t * t >= 131_072 {
        worker_count().min(t)
    } else {
        1
    };

    if n_threads <= 1 {
        for p in 0..t {
            for s in p..t {
                let (val, cnt) = compute_pair(p, s);
                if cnt == 0 {
                    return Err(FactorError::insufficient_observations(
                        1,
                        0,
                        format!("connor_korajczyk_pairwise_gram (no overlapping assets at periods ({p}, {s}))"),
                    ));
                }
                omega[p * t + s] = val;
                omega[s * t + p] = val;
                counts[p * t + s] = cnt;
                counts[s * t + p] = cnt;
            }
        }
    } else {
        let rows_per_chunk = t.div_ceil(n_threads);
        thread::scope(|scope| {
            for ((chunk_idx, om_chunk), cnt_chunk) in omega
                .chunks_mut(rows_per_chunk * t)
                .enumerate()
                .zip(counts.chunks_mut(rows_per_chunk * t))
            {
                let p_start = chunk_idx * rows_per_chunk;
                let chunk_rows = om_chunk.len() / t;
                scope.spawn(move || {
                    for local_p in 0..chunk_rows {
                        let p = p_start + local_p;
                        for s in p..t {
                            let (val, cnt) = compute_pair(p, s);
                            om_chunk[local_p * t + s] = val;
                            cnt_chunk[local_p * t + s] = cnt;
                        }
                    }
                });
            }
        });
        for p in 0..t {
            for s in p..t {
                let cnt = counts[p * t + s];
                if cnt == 0 {
                    return Err(FactorError::insufficient_observations(
                        1,
                        0,
                        format!("connor_korajczyk_pairwise_gram (no overlapping assets at periods ({p}, {s}))"),
                    ));
                }
                if s > p {
                    omega[s * t + p] = omega[p * t + s];
                    counts[s * t + p] = cnt;
                }
            }
        }
    }

    Ok((Matrix::from_vec(t, t, omega)?, counts))
}

/// Stock & Watson (2002) EM imputation loop for unbalanced panels with missing entries,
/// maintaining exact raw observed entries across all [`DemeanMode`]s and warm-starting
/// consecutive rank-$K$ subspace projections.
fn complete_unbalanced_panel(
    panel: &EquityPanel,
    mask: &[bool],
    config: &PcaConfig,
) -> Result<Matrix> {
    let n = panel.n_assets();
    let t = panel.n_periods();
    let k = config.n_factors;
    let raw = panel.returns.as_slice();
    let nt = (n * t) as f64;

    if !mask.iter().any(|&obs| obs) {
        return Err(FactorError::insufficient_observations(
            1,
            0,
            "complete_unbalanced_panel (no observed entries in mask)",
        ));
    }

    // Initialize missing values in RAW space to each asset's observed mean (or global observed mean).
    let mut global_w = WelfordStats::new();
    for (idx, &obs) in mask.iter().enumerate() {
        if obs {
            global_w.update(raw[idx])?;
        }
    }
    let global_mean = global_w.mean()?;

    let mut completed = raw.to_vec();
    for i in 0..n {
        let mut w = WelfordStats::new();
        for j in 0..t {
            if mask[i * t + j] {
                w.update(raw[i * t + j])?;
            }
        }
        let fill = if w.count() > 0 {
            w.mean()?
        } else {
            global_mean
        };
        for j in 0..t {
            if !mask[i * t + j] {
                completed[i * t + j] = fill;
            }
        }
    }

    let mut prev_fit = vec![0.0_f64; n * t];
    let mut demeaned = Matrix::zeros(n, t);
    let mut row_means = vec![0.0_f64; n];
    let mut col_means = vec![0.0_f64; t];
    let mut warm_q: Option<Matrix> = None;

    for _iter in 0..config.em_max_iter.max(1) {
        demeaned.as_mut_slice().copy_from_slice(&completed);
        demean_slice_in_place(
            demeaned.as_mut_slice(),
            n,
            t,
            config.demean,
            &mut row_means,
            &mut col_means,
        )?;

        // Extract exact top-K rank projection of `demeaned` using warm-started Rayleigh-Ritz subspace solver.
        let fit = if t <= n {
            let omega_t = gram_ata_scaled(&demeaned, 1.0 / nt, config.eigen_config.parallel)?;
            let (_evals, u_k) = top_k_symmetric_subspace(
                &omega_t,
                k,
                warm_q.as_ref(),
                1e-13,
                12,
                config.eigen_config.parallel,
            )?;
            let r_u = matmul(&demeaned, &u_k, config.eigen_config.parallel)?;
            let ut = u_k.transpose();
            warm_q = Some(u_k);
            matmul(&r_u, &ut, config.eigen_config.parallel)?
        } else {
            let omega_n = gram_aat_scaled(&demeaned, 1.0 / nt, config.eigen_config.parallel)?;
            let (_evals, v_k) = top_k_symmetric_subspace(
                &omega_n,
                k,
                warm_q.as_ref(),
                1e-13,
                12,
                config.eigen_config.parallel,
            )?;
            let vt = v_k.transpose();
            let vt_r = matmul(&vt, &demeaned, config.eigen_config.parallel)?;
            let out = matmul(&v_k, &vt_r, config.eigen_config.parallel)?;
            warm_q = Some(v_k);
            out
        };
        let dm_slice = demeaned.as_slice();
        let fit_slice = fit.as_slice();

        // Compute relative Frobenius change on common component via 4x unrolled reduction.
        let len_nt = n * t;
        let len4 = (len_nt / 4) * 4;
        let mut d0 = 0.0_f64;
        let mut d1 = 0.0_f64;
        let mut d2 = 0.0_f64;
        let mut d3 = 0.0_f64;
        let mut f0 = 0.0_f64;
        let mut f1 = 0.0_f64;
        let mut f2 = 0.0_f64;
        let mut f3 = 0.0_f64;
        for (fc, pc) in fit_slice[..len4]
            .chunks_exact(4)
            .zip(prev_fit[..len4].chunks_exact(4))
        {
            let e0 = fc[0] - pc[0];
            let e1 = fc[1] - pc[1];
            let e2 = fc[2] - pc[2];
            let e3 = fc[3] - pc[3];
            d0 += e0 * e0;
            d1 += e1 * e1;
            d2 += e2 * e2;
            d3 += e3 * e3;
            f0 += fc[0] * fc[0];
            f1 += fc[1] * fc[1];
            f2 += fc[2] * fc[2];
            f3 += fc[3] * fc[3];
        }
        let mut diff_ss = (d0 + d1) + (d2 + d3);
        let mut fit_ss = (f0 + f1) + (f2 + f3);
        for idx in len4..len_nt {
            let d = fit_slice[idx] - prev_fit[idx];
            diff_ss += d * d;
            fit_ss += fit_slice[idx] * fit_slice[idx];
        }
        prev_fit.copy_from_slice(fit_slice);

        // Update ONLY missing entries in raw space: raw_hat = mean_offset + common_fit.
        for idx in 0..(n * t) {
            if !mask[idx] {
                let mean_offset = completed[idx] - dm_slice[idx];
                completed[idx] = mean_offset + fit_slice[idx];
            } else {
                completed[idx] = raw[idx];
            }
        }

        if diff_ss.sqrt() <= config.em_tol * fit_ss.sqrt().max(1e-15) {
            break;
        }
    }

    Matrix::from_vec(n, t, completed)
}

/// Compute Bai & Ng (2002) and Ahn & Horenstein (2013) criteria from top `k_max + 1` eigenvalues.
fn build_information_criteria(
    eigenvalues: &[f64],
    total_var: f64,
    n: usize,
    t: usize,
    k_max: usize,
) -> Result<InformationCriteria> {
    if eigenvalues.len() < k_max + 1 {
        return Err(FactorError::dimension_mismatch(
            "build_information_criteria",
            format!("at least {} eigenvalues", k_max + 1),
            format!("{} eigenvalues", eigenvalues.len()),
        ));
    }

    let mut v_all = Vec::with_capacity(k_max + 2);
    let mut rem = total_var;
    v_all.push(rem.max(1e-300));
    for &mu in eigenvalues.iter().take(k_max + 1) {
        rem = (rem - mu.max(0.0)).max(1e-300);
        v_all.push(rem);
    }

    let mse_by_k = v_all[..=k_max].to_vec();
    let sigma_sq = mse_by_k[k_max];

    let nf = n as f64;
    let tf = t as f64;
    let nt = nf * tf;
    let n_plus_t = nf + tf;
    let c_nt_sq = nf.min(tf);

    let g1 = (n_plus_t / nt) * (nt / n_plus_t).ln();
    let g2 = (n_plus_t / nt) * c_nt_sq.ln();
    let g3 = c_nt_sq.ln() / c_nt_sq;

    let mut ic_p1 = Vec::with_capacity(k_max + 1);
    let mut ic_p2 = Vec::with_capacity(k_max + 1);
    let mut ic_p3 = Vec::with_capacity(k_max + 1);
    let mut pc_p1 = Vec::with_capacity(k_max + 1);
    let mut pc_p2 = Vec::with_capacity(k_max + 1);
    let mut pc_p3 = Vec::with_capacity(k_max + 1);

    for (k_idx, &vk) in mse_by_k.iter().enumerate() {
        let kf = k_idx as f64;
        let ln_v = vk.ln();
        ic_p1.push(ln_v + kf * g1);
        ic_p2.push(ln_v + kf * g2);
        ic_p3.push(ln_v + kf * g3);
        pc_p1.push(vk + kf * sigma_sq * g1);
        pc_p2.push(vk + kf * sigma_sq * g2);
        pc_p3.push(vk + kf * sigma_sq * g3);
    }

    let argmin = |vals: &[f64]| -> usize {
        let mut best_i = 0usize;
        let mut best_v = f64::INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            if v < best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    };

    let k_opt_ic1 = argmin(&ic_p1);
    let k_opt_ic2 = argmin(&ic_p2);
    let k_opt_ic3 = argmin(&ic_p3);

    // Ahn & Horenstein (2013) ER(k) and GR(k) for k = 1..=k_max.
    let mut er_ratio = Vec::with_capacity(k_max);
    let mut gr_ratio = Vec::with_capacity(k_max);
    for k_idx in 1..=k_max {
        let mu_k = eigenvalues[k_idx - 1].max(0.0);
        let mu_next = eigenvalues[k_idx].max(1e-300);
        er_ratio.push(mu_k / mu_next);

        let num = (1.0 + mu_k / v_all[k_idx]).ln();
        let den = (1.0 + eigenvalues[k_idx].max(0.0) / v_all[k_idx + 1])
            .ln()
            .max(1e-300);
        gr_ratio.push(num / den);
    }

    let argmax_1based = |vals: &[f64]| -> usize {
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i + 1
    };

    let k_opt_er = argmax_1based(&er_ratio);
    let k_opt_gr = argmax_1based(&gr_ratio);

    Ok(InformationCriteria {
        k_max,
        mse_by_k,
        ic_p1,
        ic_p2,
        ic_p3,
        pc_p1,
        pc_p2,
        pc_p3,
        k_opt_ic1,
        k_opt_ic2,
        k_opt_ic3,
        er_ratio,
        gr_ratio,
        k_opt_er,
        k_opt_gr,
    })
}

/// Internal zero-clone balanced asymptotic PCA on a matrix reference (used by `giglio_xiu`).
pub(crate) fn asymptotic_pca_ref(returns: &Matrix, config: &PcaConfig) -> Result<PcaResult> {
    config.validate(returns.nrows(), returns.ncols())?;
    if config.demean == DemeanMode::None {
        asymptotic_pca_balanced(returns, config)
    } else {
        let r_tilde = demean_matrix(returns, config.demean)?;
        asymptotic_pca_balanced(&r_tilde, config)
    }
}

/// Estimate latent factors and loadings via Connor & Korajczyk (1986) Asymptotic PCA.
pub fn asymptotic_pca(panel: &EquityPanel, config: &PcaConfig) -> Result<PcaResult> {
    config.validate(panel.n_assets(), panel.n_periods())?;
    let has_missing = panel
        .observed_mask
        .as_ref()
        .is_some_and(|mask| mask.iter().any(|&obs| !obs));

    if has_missing {
        if let Some(mask) = panel.observed_mask.as_deref() {
            let completed = complete_unbalanced_panel(panel, mask, config)?;
            if config.demean == DemeanMode::None {
                return asymptotic_pca_balanced(&completed, config);
            }
            let r_tilde = demean_matrix(&completed, config.demean)?;
            return asymptotic_pca_balanced(&r_tilde, config);
        }
    }

    if config.demean == DemeanMode::None {
        asymptotic_pca_balanced(&panel.returns, config)
    } else {
        let r_tilde = demean_matrix(&panel.returns, config.demean)?;
        asymptotic_pca_balanced(&r_tilde, config)
    }
}

/// Compute Bai & Ng (2002) $IC_{p1..p3}, PC_{p1..p3}$ and Ahn & Horenstein (2013)
/// $ER/GR$ factor-number criteria up to `k_max`.
pub fn select_factor_count(
    panel: &EquityPanel,
    k_max: usize,
    demean: DemeanMode,
    eigen_config: &EigenConfig,
) -> Result<InformationCriteria> {
    let n = panel.n_assets();
    let t = panel.n_periods();
    let min_dim = n.min(t);
    if k_max == 0 || k_max >= min_dim {
        return Err(FactorError::invalid_parameter(
            "k_max",
            format!("{k_max}"),
            format!("must satisfy 1 <= k_max < min(N, T) ({min_dim})"),
        ));
    }

    let mut cfg = PcaConfig::new(k_max);
    cfg.demean = demean;
    cfg.eigen_config = *eigen_config;
    cfg.max_factors_ic = Some(k_max);

    let res = asymptotic_pca(panel, &cfg)?;
    res.information_criteria.ok_or_else(|| {
        FactorError::numerical_instability(
            "select_factor_count",
            "information criteria missing from PCA result",
        )
    })
}

/// Time-series risk-premia inference for an extracted latent factor $f_k$.
#[derive(Debug, Clone, Copy)]
pub struct PcaFactorPremiaSummary {
    /// 0-based factor index $k$.
    pub factor_index: usize,
    /// Sample mean return $\bar{f}_k$.
    pub mean: f64,
    /// Unbiased sample standard error $s_k / \sqrt{T}$ under i.i.d. returns.
    pub se_iid: f64,
    /// Newey-West HAC standard error $\sqrt{\hat{\Omega}_{k,k} / T}$.
    pub se_hac: f64,
    /// Finite-sample i.i.d. Student-$t_{T-1}$ statistic.
    pub t_stat_iid: f64,
    /// Asymptotic HAC $z$-statistic.
    pub t_stat_hac: f64,
    /// Two-sided Student-$t_{T-1}$ $p$-value (i.i.d.).
    pub p_value_iid: f64,
    /// Two-sided asymptotic normal $p$-value (HAC).
    pub p_value_hac: f64,
}

/// Compute i.i.d. and Newey-West HAC risk-premia standard errors, $t$-statistics,
/// and two-sided $p$-values for each row of a $K \times T$ factor matrix.
pub fn pca_factor_premia_inference(
    factors: &Matrix,
    hac_config: &HacConfig,
) -> Result<Vec<PcaFactorPremiaSummary>> {
    let k = factors.nrows();
    let t = factors.ncols();
    if k == 0 || t < 2 {
        return Err(FactorError::insufficient_observations(
            2,
            t,
            "pca_factor_premia_inference",
        ));
    }
    factors.validate_finite("pca_factor_premia_inference")?;

    let omega_hac = newey_west_cov(factors, true, hac_config)?;
    let tf = t as f64;
    let sqrt_t = tf.sqrt();
    let df = (t - 1) as f64;
    let f_slice = factors.as_slice();

    let mut out = Vec::with_capacity(k);
    for j in 0..k {
        let mut w = WelfordStats::new();
        for period in 0..t {
            w.update(f_slice[j * t + period])?;
        }
        let mean = w.mean()?;
        let se_iid = w.variance_unbiased()?.sqrt() / sqrt_t;
        let se_hac = (omega_hac.get(j, j)?.max(0.0) / tf).sqrt();

        let se_floor = (1e-14 * mean.abs()).max(1e-300);
        let (t_iid, p_iid) = if se_iid > se_floor {
            let ts = mean / se_iid;
            (ts, student_t_two_sided_pvalue(ts, df)?)
        } else {
            (0.0, 1.0)
        };
        let (t_hac, p_hac) = if se_hac > se_floor {
            let ts = mean / se_hac;
            (ts, normal_two_sided_pvalue(ts)?)
        } else {
            (0.0, 1.0)
        };

        out.push(PcaFactorPremiaSummary {
            factor_index: j,
            mean,
            se_iid,
            se_hac,
            t_stat_iid: t_iid,
            t_stat_hac: t_hac,
            p_value_iid: p_iid,
            p_value_hac: p_hac,
        });
    }
    Ok(out)
}
