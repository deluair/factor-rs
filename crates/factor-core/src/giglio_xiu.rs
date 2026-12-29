//! Giglio & Xiu (2021, JPE) Three-Pass Omitted-Factor-Robust Risk Premia Estimator.
//!
//! Recovers the true risk premium $\lambda_g = \eta \gamma$ of observed (possibly
//! noisy) candidate factors $g_t$ without requiring the econometrician to observe
//! or specify all remaining pricing factors in the economy.

use std::thread;

use crate::error::{FactorError, Result};
use crate::linalg::{
    axpy_unrolled4, gram_aat_scaled, matmul, neumaier_dot, ols_solve, sum_sq_unrolled4,
    worker_count, EigenConfig, EigenSolverMethod, Matrix, WelfordStats,
};
use crate::pca::{asymptotic_pca_ref, DemeanMode, PcaConfig, PcaNormalization};
use crate::stats::{f_dist_upper_tail, newey_west_cov, normal_two_sided_pvalue, HacConfig};

/// Configuration for the Giglio & Xiu (2021) 3-Pass estimator.
#[derive(Debug, Clone, Copy)]
pub struct ThreePassConfig {
    /// Number of latent pricing factors $\hat{p} = K$ extracted in Pass 1.
    pub n_factors: usize,
    /// Whether Pass 2 includes a free zero-beta excess return intercept $\gamma_0$
    /// (default `false` for excess-return test assets per GX 2021 baseline).
    pub include_zero_beta: bool,
    /// Apply small-sample denominator $T - K - 1$ to $\hat{\Sigma}_z$ in i.i.d. variance
    /// (`false` uses MLE $1/T$ for asymptotic parity).
    pub small_sample_dof: bool,
    /// Eigensolver backend for Pass 1 PCA.
    pub pca_solver: EigenSolverMethod,
    /// Eigensolver controls for Pass 1 PCA.
    pub eigen_config: EigenConfig,
    /// Newey-West HAC configuration for influence-function variance $\hat{\Sigma}_\lambda^{\text{HAC}}$.
    pub hac_config: HacConfig,
    /// Threshold on Pass 3 spanning $R^2_g$ below which a weak-factor warning is raised (default `0.05`).
    pub weak_factor_r2_threshold: f64,
}

impl ThreePassConfig {
    /// Create a default Giglio-Xiu (2021) configuration extracting `n_factors` latent factors.
    pub fn new(n_factors: usize) -> Self {
        Self {
            n_factors,
            include_zero_beta: false,
            small_sample_dof: false,
            pca_solver: EigenSolverMethod::Auto,
            eigen_config: EigenConfig::default(),
            hac_config: HacConfig::default(),
            weak_factor_r2_threshold: 0.05,
        }
    }

    /// Validate 3-pass parameters against test assets $(N \times T)$ and candidates $(D \times T)$.
    pub fn validate(&self, n_assets: usize, n_periods: usize, n_candidates: usize) -> Result<()> {
        if n_candidates == 0 {
            return Err(FactorError::insufficient_observations(
                1,
                0,
                "ThreePassConfig::validate (candidate factors)",
            ));
        }
        let max_k_assets = if self.include_zero_beta {
            n_assets.saturating_sub(2)
        } else {
            n_assets.saturating_sub(1)
        };
        let max_k_periods = n_periods.saturating_sub(2);
        let max_k = max_k_assets.min(max_k_periods);
        if self.n_factors == 0 || self.n_factors > max_k {
            return Err(FactorError::invalid_parameter(
                "n_factors",
                format!("{}", self.n_factors),
                format!("must satisfy 1 <= K <= {max_k} for N={n_assets}, T={n_periods}"),
            ));
        }
        if !self.weak_factor_r2_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.weak_factor_r2_threshold)
        {
            return Err(FactorError::invalid_parameter(
                "weak_factor_r2_threshold",
                format!("{}", self.weak_factor_r2_threshold),
                "must lie in [0, 1]",
            ));
        }
        Ok(())
    }
}

/// Per-candidate factor estimates and weak-factor diagnostics from the 3-pass procedure.
#[derive(Debug, Clone)]
pub struct CandidateFactorDiagnostics {
    /// Human-readable factor label.
    pub name: String,
    /// Estimated risk premium $\hat{\lambda}_{g,d} = \hat{\eta}_d \hat{\gamma}$.
    pub risk_premium: f64,
    /// Asymptotic standard error under i.i.d. independence (GX 2021 Theorem 3).
    pub std_error_iid: f64,
    /// Newey-West HAC standard error from influence function $\hat{\psi}_t$.
    pub std_error_hac: f64,
    /// $t$-statistic using i.i.d. standard error.
    pub t_stat_iid: f64,
    /// $t$-statistic using HAC standard error.
    pub t_stat_hac: f64,
    /// Two-sided asymptotic $p$-value (i.i.d.).
    pub p_value_iid: f64,
    /// Two-sided asymptotic $p$-value (HAC).
    pub p_value_hac: f64,
    /// Pass 3 exposure vector $\hat{\eta}_d \in \mathbb{R}^K$.
    pub eta: Vec<f64>,
    /// Pass 3 spanning $R^2_{g,d} = 1 - \|\hat{z}_d\|_2^2 / \|\bar{g}_d\|_2^2$.
    pub r_squared: f64,
    /// Weak-factor $F$-statistic for $H_0: \eta_d = 0$.
    pub weak_f_stat: f64,
    /// Weak-factor $F$-test $p$-value.
    pub weak_f_pvalue: f64,
    /// `true` when $R^2_{g,d}$ is below threshold or weak-factor test fails to reject at 5%.
    pub is_weak_warning: bool,
    /// Denoised factor-mimicking series $\hat{g}_{d,t} = \hat{\eta}_d \hat{v}_t$ (length $T$).
    pub denoised_series: Vec<f64>,
    /// Estimated measurement-error variance $\hat{\sigma}_{z,d}^2$.
    pub measurement_error_var: f64,
}

/// Full estimation output of the Giglio & Xiu (2021, JPE) 3-Pass estimator.
#[derive(Debug, Clone)]
pub struct ThreePassResult {
    /// Number of latent factors $K$ used in Pass 1.
    pub n_factors: usize,
    /// Pass 1 extracted zero-mean latent factors $\hat{V} \in \mathbb{R}^{K \times T}$ ($\frac{1}{T}\hat{V}\hat{V}' = I_K$).
    pub latent_factors: Matrix,
    /// Pass 1 estimated test-asset loadings $\hat{\beta} \in \mathbb{R}^{N \times K}$.
    pub latent_loadings: Matrix,
    /// Pass 2 estimated latent factor risk premia $\hat{\gamma} \in \mathbb{R}^K$.
    pub latent_risk_premia: Vec<f64>,
    /// Pass 2 zero-beta excess return $\hat{\gamma}_0$ if `include_zero_beta = true`.
    pub zero_beta_rate: Option<f64>,
    /// Pass 3 projection matrix $\hat{\eta} \in \mathbb{R}^{D \times K}$.
    pub eta_matrix: Matrix,
    /// Final 3-pass risk premia vector $\hat{\lambda}_g = \hat{\eta}\hat{\gamma} \in \mathbb{R}^D$.
    pub risk_premia: Vec<f64>,
    /// Asymptotic covariance matrix $\widehat{\operatorname{Var}}_{\text{iid}}(\hat{\lambda}_g) \in \mathbb{R}^{D \times D}$ (already scaled by $1/T$).
    pub cov_iid: Matrix,
    /// Newey-West HAC covariance matrix $\widehat{\operatorname{Var}}_{\text{HAC}}(\hat{\lambda}_g) \in \mathbb{R}^{D \times D}$ (already scaled by $1/T$).
    pub cov_hac: Matrix,
    /// Pass 2 cross-sectional pricing errors $\hat{\alpha}_N = \bar{r} - \hat{\gamma}_0 \iota_N - \hat{\beta}\hat{\gamma} \in \mathbb{R}^N$.
    pub pricing_errors: Vec<f64>,
    /// Pass 2 cross-sectional $R^2_{\text{CS}}$.
    pub cross_sectional_r2: f64,
    /// Pass 1 PCA total panel $R^2$ on demeaned test-asset returns.
    pub pca_total_r2: f64,
    /// Detailed per-candidate factor inference and weak-factor diagnostics (length $D$).
    pub diagnostics: Vec<CandidateFactorDiagnostics>,
}

/// Summary point for a single latent dimension $k$ in a $K$-sensitivity grid.
#[derive(Debug, Clone)]
pub struct ThreePassGridPoint {
    /// Latent factor count $k$.
    pub n_factors: usize,
    /// Estimated candidate risk premia $\hat{\lambda}_g(k) \in \mathbb{R}^D$.
    pub risk_premia: Vec<f64>,
    /// HAC standard errors for each candidate factor at dimension $k$.
    pub std_errors_hac: Vec<f64>,
    /// Pass 3 spanning $R^2_g(k)$ for each candidate factor.
    pub candidate_r2: Vec<f64>,
    /// Pass 2 cross-sectional $R^2_{\text{CS}}(k)$.
    pub cross_sectional_r2: f64,
}

/// Compute row-wise time-series means of an $M \times T$ matrix via 4x unrolled pairwise sum
/// (avoids `M * T` per-element divisions in `WelfordStats` for already-validated finite data).
fn row_means(m: &Matrix) -> Result<Vec<f64>> {
    let rows = m.nrows();
    let cols = m.ncols();
    if cols == 0 {
        return Err(FactorError::insufficient_observations(1, 0, "row_means"));
    }
    let data = m.as_slice();
    let inv_cols = 1.0 / (cols as f64);
    let cols4 = (cols / 4) * 4;
    let mut means = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        for chunk in row[..cols4].chunks_exact(4) {
            s0 += chunk[0];
            s1 += chunk[1];
            s2 += chunk[2];
            s3 += chunk[3];
        }
        let mut tail = 0.0_f64;
        for &v in &row[cols4..] {
            tail += v;
        }
        let mean = (((s0 + s1) + (s2 + s3)) + tail) * inv_cols;
        if !mean.is_finite() {
            return Err(FactorError::non_finite("row_means", r, 0, mean));
        }
        means.push(mean);
    }
    Ok(means)
}

/// Demean each row of `m` across time and verify every row has positive variance.
fn demean_candidates(g: &Matrix) -> Result<(Matrix, Vec<f64>)> {
    let d = g.nrows();
    let t = g.ncols();
    let means = row_means(g)?;
    let src = g.as_slice();
    let mut g_bar = vec![0.0_f64; d * t];
    let mut tss_by_d = Vec::with_capacity(d);

    for (r, &mu) in means.iter().enumerate() {
        let off = r * t;
        for c in 0..t {
            g_bar[off + c] = src[off + c] - mu;
        }
        let row_slice = &g_bar[off..off + t];
        let tss = sum_sq_unrolled4(row_slice);
        if tss <= 0.0 || !tss.is_finite() {
            return Err(FactorError::numerical_instability(
                "giglio_xiu_three_pass",
                format!("candidate factor row {r} has zero variance"),
            ));
        }
        tss_by_d.push(tss);
    }

    Ok((Matrix::from_vec(d, t, g_bar)?, tss_by_d))
}

/// Execute Passes 2 & 3 given Pass 1 latent factors `v_hat` ($K \times T$) and
/// loadings `beta_hat` ($N \times K$).
#[allow(clippy::too_many_arguments)]
fn run_passes_2_and_3(
    r_bar: &[f64],
    g_bar: &Matrix,
    g_tss: &[f64],
    v_hat: Matrix,
    beta_hat: Matrix,
    pca_total_r2: f64,
    candidate_names: Option<&[String]>,
    config: &ThreePassConfig,
) -> Result<ThreePassResult> {
    let n = beta_hat.nrows();
    let k = beta_hat.ncols();
    let t = v_hat.ncols();
    let d = g_bar.nrows();

    // Pass 2: Cross-sectional regression of r_bar on beta_hat (optionally with intercept).
    let y_cs = Matrix::from_col_vec(r_bar.to_vec())?;
    let (zero_beta_rate, latent_risk_premia, pricing_errors, cross_sectional_r2) =
        if config.include_zero_beta {
            let mut x_data = vec![0.0_f64; n * (k + 1)];
            let b_slice = beta_hat.as_slice();
            for i in 0..n {
                x_data[i * (k + 1)] = 1.0;
                for j in 0..k {
                    x_data[i * (k + 1) + (j + 1)] = b_slice[i * k + j];
                }
            }
            let x_cs = Matrix::from_vec(n, k + 1, x_data)?;
            let ols = ols_solve(&x_cs, &y_cs)?;
            if ols.rank < k + 1 {
                return Err(FactorError::singular_matrix(
                    "giglio_xiu_three_pass (Pass 2 with zero-beta)",
                    0.0,
                ));
            }
            let coef = ols.coefficients.as_slice();
            let gamma0 = coef[0];
            let gamma = coef[1..].to_vec();
            let alpha_n = ols.residuals.as_slice().to_vec();

            let mut w = WelfordStats::new();
            for &v in r_bar {
                w.update(v)?;
            }
            let mean_r = w.mean()?;
            let mut tss_centered = 0.0;
            for &v in r_bar {
                let diff = v - mean_r;
                tss_centered += diff * diff;
            }
            let rss = neumaier_dot(&alpha_n, &alpha_n);
            let r2_cs = if tss_centered > 0.0 {
                1.0 - rss / tss_centered
            } else {
                0.0
            };
            (Some(gamma0), gamma, alpha_n, r2_cs)
        } else {
            let ols = ols_solve(&beta_hat, &y_cs)?;
            if ols.rank < k {
                return Err(FactorError::singular_matrix(
                    "giglio_xiu_three_pass (Pass 2)",
                    0.0,
                ));
            }
            let gamma = ols.coefficients.as_slice().to_vec();
            let alpha_n = ols.residuals.as_slice().to_vec();
            let tss_raw = neumaier_dot(r_bar, r_bar);
            let rss = neumaier_dot(&alpha_n, &alpha_n);
            let r2_cs = if tss_raw > 0.0 {
                1.0 - rss / tss_raw
            } else {
                0.0
            };
            (None, gamma, alpha_n, r2_cs)
        };

    // Pass 3: Project demeaned candidate factors onto latent factors: eta = (1/T) G_bar V_hat'.
    let par = config.eigen_config.parallel;
    let inv_t = 1.0 / (t as f64);
    let vt = v_hat.transpose();
    let eta_matrix = matmul(g_bar, &vt, par)?.scale(inv_t)?;
    let g_denoised = matmul(&eta_matrix, &v_hat, par)?;
    let z_hat = g_bar.sub(&g_denoised)?;

    // Final 3-pass risk premia: lambda_g = eta * gamma.
    let risk_premia = eta_matrix.matvec(&latent_risk_premia)?;

    // Asymptotic i.i.d. covariance (GX 2021 Theorem 3):
    // Sigma_lambda^iid = eta * Sigma_v * eta' + (gamma' Sigma_v^{-1} gamma) * Sigma_z,
    // with Sigma_v = I_K under Pass 1 normalization.
    let gamma_sq = neumaier_dot(&latent_risk_premia, &latent_risk_premia);
    let eta_eta_t = gram_aat_scaled(&eta_matrix, 1.0, false)?;

    let denom_z = if config.small_sample_dof {
        (t - k - 1) as f64
    } else {
        t as f64
    };
    let sigma_z = gram_aat_scaled(&z_hat, 1.0 / denom_z, par)?;

    let mut cov_iid_data = vec![0.0_f64; d * d];
    let eet_slice = eta_eta_t.as_slice();
    let sz_slice = sigma_z.as_slice();
    for i in 0..d {
        for j in i..d {
            let val = (eet_slice[i * d + j] + gamma_sq * sz_slice[i * d + j]) * inv_t;
            cov_iid_data[i * d + j] = val;
            cov_iid_data[j * d + i] = val;
        }
    }
    let cov_iid = Matrix::from_vec(d, d, cov_iid_data)?;

    // Influence function series: psi_t = eta * v_t + z_t * (gamma' * v_t) (D x T).
    // Precompute s_t = gamma' * v_t via contiguous 4x-unrolled AXPY, then fill psi_data row-major.
    let gd_slice = g_denoised.as_slice();
    let z_slice = z_hat.as_slice();
    let v_slice = v_hat.as_slice();
    let mut s_t_vec = vec![0.0_f64; t];
    for (j, &gamma_j) in latent_risk_premia.iter().enumerate() {
        axpy_unrolled4(&mut s_t_vec, gamma_j, &v_slice[j * t..(j + 1) * t]);
    }
    let mut psi_data = vec![0.0_f64; d * t];
    for c_idx in 0..d {
        let off = c_idx * t;
        let gd_row = &gd_slice[off..off + t];
        let z_row = &z_slice[off..off + t];
        let psi_row = &mut psi_data[off..off + t];
        for period in 0..t {
            psi_row[period] = gd_row[period] + z_row[period] * s_t_vec[period];
        }
    }
    let psi_mat = Matrix::from_vec(d, t, psi_data)?;
    let omega_hac = newey_west_cov(&psi_mat, false, &config.hac_config)?;
    let cov_hac = omega_hac.scale(inv_t)?;

    // Per-candidate diagnostics and weak-factor F-tests.
    let mut diagnostics = Vec::with_capacity(d);
    let eta_slice = eta_matrix.as_slice();
    let cov_iid_s = cov_iid.as_slice();
    let cov_hac_s = cov_hac.as_slice();
    let df1 = k as f64;
    let df2 = (t - k - 1) as f64;

    for c_idx in 0..d {
        let name = candidate_names
            .and_then(|names| names.get(c_idx))
            .cloned()
            .unwrap_or_else(|| format!("FACTOR_{}", c_idx + 1));
        let lam = risk_premia[c_idx];
        let se_iid = cov_iid_s[c_idx * d + c_idx].max(0.0).sqrt();
        let se_hac = cov_hac_s[c_idx * d + c_idx].max(0.0).sqrt();

        let se_floor = (1e-14 * lam.abs()).max(1e-300);
        let (t_iid, p_iid) = if se_iid > se_floor {
            let t_stat = lam / se_iid;
            (t_stat, normal_two_sided_pvalue(t_stat)?)
        } else {
            (0.0, 1.0)
        };
        let (t_hac, p_hac) = if se_hac > se_floor {
            let t_stat = lam / se_hac;
            (t_stat, normal_two_sided_pvalue(t_stat)?)
        } else {
            (0.0, 1.0)
        };

        let z_row = &z_slice[c_idx * t..(c_idx + 1) * t];
        let rss_g = sum_sq_unrolled4(z_row);
        let r_squared = (1.0 - rss_g / g_tss[c_idx]).clamp(0.0, 1.0);

        let (weak_f_stat, weak_f_pvalue) = if 1.0 - r_squared <= 1e-15 {
            (1e15, 0.0)
        } else {
            let f_stat = (r_squared / df1) / ((1.0 - r_squared) / df2);
            let p_val = f_dist_upper_tail(f_stat, df1, df2)?;
            (f_stat, p_val)
        };
        let is_weak_warning = r_squared < config.weak_factor_r2_threshold || weak_f_pvalue > 0.05;

        let eta_row = eta_slice[c_idx * k..(c_idx + 1) * k].to_vec();
        let denoised_series = gd_slice[c_idx * t..(c_idx + 1) * t].to_vec();
        let measurement_error_var = sz_slice[c_idx * d + c_idx];

        diagnostics.push(CandidateFactorDiagnostics {
            name,
            risk_premium: lam,
            std_error_iid: se_iid,
            std_error_hac: se_hac,
            t_stat_iid: t_iid,
            t_stat_hac: t_hac,
            p_value_iid: p_iid,
            p_value_hac: p_hac,
            eta: eta_row,
            r_squared,
            weak_f_stat,
            weak_f_pvalue,
            is_weak_warning,
            denoised_series,
            measurement_error_var,
        });
    }

    Ok(ThreePassResult {
        n_factors: k,
        latent_factors: v_hat,
        latent_loadings: beta_hat,
        latent_risk_premia,
        zero_beta_rate,
        eta_matrix,
        risk_premia,
        cov_iid,
        cov_hac,
        pricing_errors,
        cross_sectional_r2,
        pca_total_r2,
        diagnostics,
    })
}

/// Execute the Giglio & Xiu (2021) 3-pass estimator on test-asset excess returns
/// `test_returns` ($N \times T$) and observed candidate factors `candidate_factors` ($D \times T$).
pub fn giglio_xiu_three_pass(
    test_returns: &Matrix,
    candidate_factors: &Matrix,
    candidate_names: Option<&[String]>,
    config: &ThreePassConfig,
) -> Result<ThreePassResult> {
    if test_returns.ncols() != candidate_factors.ncols() {
        return Err(FactorError::dimension_mismatch(
            "giglio_xiu_three_pass",
            format!(
                "candidate_factors with {} time periods",
                test_returns.ncols()
            ),
            format!("{} time periods", candidate_factors.ncols()),
        ));
    }
    if let Some(names) = candidate_names {
        if names.len() != candidate_factors.nrows() {
            return Err(FactorError::dimension_mismatch(
                "giglio_xiu_three_pass",
                format!("{} candidate names", candidate_factors.nrows()),
                format!("{} names", names.len()),
            ));
        }
    }
    test_returns.validate_finite("giglio_xiu_three_pass::test_returns")?;
    candidate_factors.validate_finite("giglio_xiu_three_pass::candidate_factors")?;
    config.validate(
        test_returns.nrows(),
        test_returns.ncols(),
        candidate_factors.nrows(),
    )?;

    let r_bar = row_means(test_returns)?;
    let (g_bar, g_tss) = demean_candidates(candidate_factors)?;

    // Pass 1: Asymptotic PCA on time-demeaned test-asset returns (zero-clone input).
    let mut pca_cfg = PcaConfig::new(config.n_factors);
    pca_cfg.demean = DemeanMode::TimeSeries;
    pca_cfg.normalization = PcaNormalization::FactorsOrthogonal;
    pca_cfg.solver = config.pca_solver;
    pca_cfg.eigen_config = config.eigen_config;
    let pca = asymptotic_pca_ref(test_returns, &pca_cfg)?;

    run_passes_2_and_3(
        &r_bar,
        &g_bar,
        &g_tss,
        pca.factors,
        pca.loadings,
        pca.total_r2,
        candidate_names,
        config,
    )
}

/// Evaluate the 3-pass risk premia trajectory across $k = 1, \dots, k_{\max}$ to
/// diagnose stability as latent factors are added (GX 2021 empirical stability check).
pub fn three_pass_sensitivity_grid(
    test_returns: &Matrix,
    candidate_factors: &Matrix,
    k_max: usize,
    base_config: &ThreePassConfig,
) -> Result<Vec<ThreePassGridPoint>> {
    if test_returns.ncols() != candidate_factors.ncols() {
        return Err(FactorError::dimension_mismatch(
            "three_pass_sensitivity_grid",
            format!(
                "candidate_factors with {} time periods",
                test_returns.ncols()
            ),
            format!("{} time periods", candidate_factors.ncols()),
        ));
    }
    test_returns.validate_finite("three_pass_sensitivity_grid::test_returns")?;
    candidate_factors.validate_finite("three_pass_sensitivity_grid::candidate_factors")?;

    let mut cfg_max = *base_config;
    cfg_max.n_factors = k_max;
    cfg_max.validate(
        test_returns.nrows(),
        test_returns.ncols(),
        candidate_factors.nrows(),
    )?;

    let n = test_returns.nrows();
    let t = test_returns.ncols();
    let r_bar = row_means(test_returns)?;
    let (g_bar, g_tss) = demean_candidates(candidate_factors)?;

    // Run Pass 1 once at k_max and slice prefixes 1..=k_max (exact nested PCA property).
    let mut pca_cfg = PcaConfig::new(k_max);
    pca_cfg.demean = DemeanMode::TimeSeries;
    pca_cfg.normalization = PcaNormalization::FactorsOrthogonal;
    pca_cfg.solver = base_config.pca_solver;
    pca_cfg.eigen_config = base_config.eigen_config;
    let pca_max = asymptotic_pca_ref(test_returns, &pca_cfg)?;

    let v_all = pca_max.factors.as_slice();
    let b_all = pca_max.loadings.as_slice();
    let cum_var = &pca_max.cumulative_variance_ratio;

    let eval_k = |k: usize| -> Result<ThreePassGridPoint> {
        let mut cfg_k = *base_config;
        cfg_k.n_factors = k;
        cfg_k.eigen_config.parallel = false;

        let v_k = Matrix::from_vec(k, t, v_all[..k * t].to_vec())?;
        let mut b_k_data = Vec::with_capacity(n * k);
        for i in 0..n {
            b_k_data.extend_from_slice(&b_all[i * k_max..i * k_max + k]);
        }
        let b_k = Matrix::from_vec(n, k, b_k_data)?;
        let pca_r2_k = cum_var[k - 1];

        let res_k = run_passes_2_and_3(&r_bar, &g_bar, &g_tss, v_k, b_k, pca_r2_k, None, &cfg_k)?;
        let std_errors_hac = res_k
            .diagnostics
            .iter()
            .map(|diag| diag.std_error_hac)
            .collect();
        let candidate_r2 = res_k
            .diagnostics
            .iter()
            .map(|diag| diag.r_squared)
            .collect();

        Ok(ThreePassGridPoint {
            n_factors: k,
            risk_premia: res_k.risk_premia,
            std_errors_hac,
            candidate_r2,
            cross_sectional_r2: res_k.cross_sectional_r2,
        })
    };

    let n_threads = if base_config.eigen_config.parallel && k_max >= 4 {
        worker_count().min(k_max)
    } else {
        1
    };

    if n_threads <= 1 {
        let mut grid = Vec::with_capacity(k_max);
        for k in 1..=k_max {
            grid.push(eval_k(k)?);
        }
        Ok(grid)
    } else {
        let mut slots: Vec<Option<Result<ThreePassGridPoint>>> = (0..k_max).map(|_| None).collect();
        let chunk_size = k_max.div_ceil(n_threads);
        thread::scope(|scope| {
            for (chunk_idx, slot_chunk) in slots.chunks_mut(chunk_size).enumerate() {
                let start_k = chunk_idx * chunk_size + 1;
                scope.spawn(move || {
                    for (offset, slot) in slot_chunk.iter_mut().enumerate() {
                        *slot = Some(eval_k(start_k + offset));
                    }
                });
            }
        });
        let mut grid = Vec::with_capacity(k_max);
        for opt in slots {
            let pt = opt.ok_or_else(|| {
                FactorError::numerical_instability(
                    "three_pass_sensitivity_grid",
                    "missing parallel grid worker output",
                )
            })??;
            grid.push(pt);
        }
        Ok(grid)
    }
}
