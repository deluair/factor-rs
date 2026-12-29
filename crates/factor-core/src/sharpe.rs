//! Barillas & Shanken (2017, RFS) Squared Sharpe Alpha Test, Gibbons-Ross-Shanken
//! (1989, Econometrica) Spanning $F$-Test, and Barillas-Kan-Robotti-Shanken (2020, JFQA)
//! Non-Nested Model Comparison Tests.

use crate::error::{FactorError, Result};
use crate::linalg::{
    cholesky, cholesky_solve, dot_unrolled4, neumaier_dot, neumaier_sum, ols_solve, solve_spd_vec,
    sum_sq_unrolled4, Matrix, WelfordStats,
};
use crate::stats::{
    chi2_upper_tail, f_dist_upper_tail, newey_west_cov, normal_two_sided_pvalue, HacConfig,
};

/// Configuration for squared Sharpe estimation and model comparison tests.
#[derive(Debug, Clone, Copy)]
pub struct SharpeTestConfig {
    /// Annualization factor $A$ for reporting annualized Sharpe ratios (`12.0` monthly, `252.0` daily).
    pub annualization_factor: f64,
    /// Newey-West HAC configuration for non-nested asymptotic $\Delta \operatorname{Sh}^2$ standard errors.
    pub hac_config: HacConfig,
}

impl Default for SharpeTestConfig {
    fn default() -> Self {
        Self {
            annualization_factor: 12.0,
            hac_config: HacConfig::default(),
        }
    }
}

impl SharpeTestConfig {
    /// Validate test configuration.
    pub fn validate(&self) -> Result<()> {
        if !self.annualization_factor.is_finite() || self.annualization_factor <= 0.0 {
            return Err(FactorError::invalid_parameter(
                "annualization_factor",
                format!("{}", self.annualization_factor),
                "must be finite and strictly positive",
            ));
        }
        Ok(())
    }
}

/// Sample and small-sample unbiased maximum squared Sharpe ratio of a traded factor model.
#[derive(Debug, Clone)]
pub struct SquaredSharpeEstimate {
    /// Number of factors $K$.
    pub k_factors: usize,
    /// Number of time-series observations $T$.
    pub t_obs: usize,
    /// MLE sample squared Sharpe ratio $\widehat{\operatorname{Sh}}^2 = \bar{f}' \hat{\Sigma}_f^{-1} \bar{f}$.
    pub sh2_sample: f64,
    /// Exact small-sample unbiased estimator $\frac{T - K - 2}{T}\widehat{\operatorname{Sh}}^2 - \frac{K}{T}$
    /// (`None` if $T \le K + 2$).
    pub sh2_unbiased: Option<f64>,
    /// Per-period sample maximum Sharpe ratio $\sqrt{\widehat{\operatorname{Sh}}^2}$.
    pub sharpe_sample: f64,
    /// Annualized maximum Sharpe ratio $\sqrt{A \cdot \widehat{\operatorname{Sh}}^2}$.
    pub sharpe_annualized: f64,
    /// Mean-variance tangency portfolio weights (length $K$, normalized to sum to 1 when denominator $\neq 0$).
    pub tangency_weights: Vec<f64>,
    /// Sample mean factor returns $\bar{f} \in \mathbb{R}^K$.
    pub mean_returns: Vec<f64>,
    /// MLE sample covariance matrix $\hat{\Sigma}_f \in \mathbb{R}^{K \times K}$.
    pub cov_mle: Matrix,
}

/// Output of the nested Barillas & Shanken (2017) / GRS (1989) spanning regression
/// $f_{2,t} = \alpha + B f_{1,t} + \varepsilon_t$.
#[derive(Debug, Clone)]
pub struct SpanningTestResult {
    /// Number of benchmark model factors $K_1$.
    pub k1: usize,
    /// Number of excluded / test factors $K_2$.
    pub k2: usize,
    /// Number of time periods $T$.
    pub t_obs: usize,
    /// Spanning regression intercepts $\hat{\alpha} \in \mathbb{R}^{K_2}$.
    pub alphas: Vec<f64>,
    /// Exact finite-sample OLS standard errors of $\hat{\alpha}_j$.
    pub alpha_se_ols: Vec<f64>,
    /// Individual OLS $t$-statistics $\hat{\alpha}_j / \text{SE}(\hat{\alpha}_j)$.
    pub alpha_t_ols: Vec<f64>,
    /// Spanning factor loadings $\hat{B} \in \mathbb{R}^{K_2 \times K_1}$.
    pub betas: Matrix,
    /// MLE residual covariance $\hat{\Sigma}_\varepsilon = \frac{1}{T}\hat{E}\hat{E}' \in \mathbb{R}^{K_2 \times K_2}$.
    pub residual_cov_mle: Matrix,
    /// Benchmark squared Sharpe ratio $\widehat{\operatorname{Sh}}^2(F_1)$.
    pub sh2_benchmark: f64,
    /// Combined squared Sharpe ratio $\widehat{\operatorname{Sh}}^2(F_1, F_2)$.
    pub sh2_combined: f64,
    /// Squared Sharpe improvement $\Delta \widehat{\operatorname{Sh}}^2 = \hat{\alpha}' \hat{\Sigma}_\varepsilon^{-1} \hat{\alpha}$.
    pub delta_sh2: f64,
    /// Exact finite-sample GRS / Barillas-Shanken $F$-statistic.
    pub grs_f_stat: f64,
    /// Numerator degrees of freedom $d_1 = K_2$.
    pub df1: usize,
    /// Denominator degrees of freedom $d_2 = T - K_1 - K_2$.
    pub df2: usize,
    /// Exact finite-sample $F(d_1, d_2)$ upper-tail $p$-value.
    pub p_value: f64,
    /// Asymptotic Wald $\chi^2_{K_2}$ statistic.
    pub wald_chi2_stat: f64,
    /// Asymptotic $\chi^2_{K_2}$ upper-tail $p$-value.
    pub wald_chi2_pvalue: f64,
}

/// Output of comparing two non-nested traded factor models $A$ and $B$
/// (Barillas & Shanken 2017; Barillas, Kan, Robotti & Shanken 2020).
#[derive(Debug, Clone)]
pub struct NonNestedComparisonResult {
    /// Name of Model A.
    pub model_a_name: String,
    /// Name of Model B.
    pub model_b_name: String,
    /// Model A MLE sample squared Sharpe $\widehat{\operatorname{Sh}}^2(F_A)$.
    pub sh2_a: f64,
    /// Model B MLE sample squared Sharpe $\widehat{\operatorname{Sh}}^2(F_B)$.
    pub sh2_b: f64,
    /// Model A small-sample unbiased squared Sharpe (if $T > K_A + 2$).
    pub sh2_a_unbiased: Option<f64>,
    /// Model B small-sample unbiased squared Sharpe (if $T > K_B + 2$).
    pub sh2_b_unbiased: Option<f64>,
    /// Sample difference $\hat{\Delta}_{AB} = \widehat{\operatorname{Sh}}^2(F_A) - \widehat{\operatorname{Sh}}^2(F_B)$.
    pub diff_sh2: f64,
    /// Asymptotic standard error of $\hat{\Delta}_{AB}$ under i.i.d. (robust to non-normality).
    pub se_diff_iid: f64,
    /// Newey-West HAC asymptotic standard error of $\hat{\Delta}_{AB}$.
    pub se_diff_hac: f64,
    /// Asymptotic $z$-statistic (i.i.d.).
    pub z_stat_iid: f64,
    /// Asymptotic $z$-statistic (HAC).
    pub z_stat_hac: f64,
    /// Two-sided $p$-value for $H_0: \operatorname{Sh}^2_A = \operatorname{Sh}^2_B$ (i.i.d.).
    pub p_value_iid: f64,
    /// Two-sided $p$-value for $H_0: \operatorname{Sh}^2_A = \operatorname{Sh}^2_B$ (HAC).
    pub p_value_hac: f64,
    /// `true` if influence variance is numerically zero (degenerate/nested SDFs).
    pub is_degenerate_nested: bool,
    /// Spanning test of Model A against Model B ($A$ spans $B$?).
    pub a_spans_b: SpanningTestResult,
    /// Spanning test of Model B against Model A ($B$ spans $A$?).
    pub b_spans_a: SpanningTestResult,
}

/// Compute sample means (length $K$) and MLE covariance matrix ($K \times K$, denominator $T$)
/// for a $K \times T$ factor matrix.
fn sample_mean_and_mle_cov(factors: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let k = factors.nrows();
    let t = factors.ncols();
    let data = factors.as_slice();
    let mut means = Vec::with_capacity(k);
    for i in 0..k {
        let mut w = WelfordStats::new();
        for period in 0..t {
            w.update(data[i * t + period])?;
        }
        means.push(w.mean()?);
    }

    let inv_t = 1.0 / (t as f64);
    let mut centered = vec![0.0_f64; k * t];
    for (a, &ma) in means.iter().enumerate() {
        let off = a * t;
        for period in 0..t {
            centered[off + period] = data[off + period] - ma;
        }
    }
    let mut cov_data = vec![0.0_f64; k * k];
    for a in 0..k {
        let row_a = &centered[a * t..(a + 1) * t];
        for b in a..k {
            let row_b = &centered[b * t..(b + 1) * t];
            let val = dot_unrolled4(row_a, row_b) * inv_t;
            cov_data[a * k + b] = val;
            cov_data[b * k + a] = val;
        }
    }
    Ok((means, Matrix::from_vec(k, k, cov_data)?))
}

/// Internal helper returning `(SquaredSharpeEstimate, raw_w = Sigma_f^{-1} f_bar)`.
fn squared_sharpe_with_raw_weights(
    factors: &Matrix,
    config: &SharpeTestConfig,
) -> Result<(SquaredSharpeEstimate, Vec<f64>)> {
    config.validate()?;
    factors.validate_finite("squared_sharpe")?;
    let k = factors.nrows();
    let t = factors.ncols();
    if k == 0 {
        return Err(FactorError::invalid_parameter(
            "factors",
            "0 rows",
            "must supply at least 1 factor",
        ));
    }
    if t <= k {
        return Err(FactorError::insufficient_observations(
            k + 1,
            t,
            "squared_sharpe (requires T > K for nonsingular covariance)",
        ));
    }

    let (mean_returns, cov_mle) = sample_mean_and_mle_cov(factors)?;
    let chol = cholesky(&cov_mle)?;
    let rhs = Matrix::from_col_vec(mean_returns.clone())?;
    let raw_w = cholesky_solve(&chol, &rhs)?.as_slice().to_vec();
    let sh2_sample = neumaier_dot(&mean_returns, &raw_w).max(0.0);

    let sh2_unbiased = if t > k + 2 {
        let tf = t as f64;
        let kf = k as f64;
        Some(((t - k - 2) as f64 / tf) * sh2_sample - kf / tf)
    } else {
        None
    };

    let sharpe_sample = sh2_sample.sqrt();
    let sharpe_annualized = (config.annualization_factor * sh2_sample).sqrt();

    let w_sum = neumaier_sum(&raw_w);
    let w_l1: f64 = raw_w.iter().map(|x| x.abs()).sum();
    let tangency_weights = if w_l1 > 0.0 && w_sum.abs() > 1e-14 * w_l1 {
        raw_w.iter().map(|&w| w / w_sum).collect()
    } else {
        raw_w.clone()
    };

    let estimate = SquaredSharpeEstimate {
        k_factors: k,
        t_obs: t,
        sh2_sample,
        sh2_unbiased,
        sharpe_sample,
        sharpe_annualized,
        tangency_weights,
        mean_returns,
        cov_mle,
    };
    Ok((estimate, raw_w))
}

/// Compute the maximum squared Sharpe ratio $\widehat{\operatorname{Sh}}^2(F) = \bar{f}'\hat{\Sigma}_f^{-1}\bar{f}$
/// for a factor excess-return matrix `factors` ($K \times T$).
pub fn squared_sharpe(
    factors: &Matrix,
    config: &SharpeTestConfig,
) -> Result<SquaredSharpeEstimate> {
    let (est, _) = squared_sharpe_with_raw_weights(factors, config)?;
    Ok(est)
}

/// Run the exact nested Barillas-Shanken (2017) / GRS (1989) squared Sharpe alpha
/// spanning test: does `benchmark_factors` ($K_1 \times T$) span `test_factors` ($K_2 \times T$)?
pub fn barillas_shanken_spanning_test(
    benchmark_factors: &Matrix,
    test_factors: &Matrix,
    config: &SharpeTestConfig,
) -> Result<SpanningTestResult> {
    config.validate()?;
    benchmark_factors.validate_finite("barillas_shanken_spanning_test::benchmark")?;
    test_factors.validate_finite("barillas_shanken_spanning_test::test")?;
    if benchmark_factors.ncols() != test_factors.ncols() {
        return Err(FactorError::dimension_mismatch(
            "barillas_shanken_spanning_test",
            format!("test_factors with {} periods", benchmark_factors.ncols()),
            format!("{} periods", test_factors.ncols()),
        ));
    }
    let k1 = benchmark_factors.nrows();
    let k2 = test_factors.nrows();
    let t = benchmark_factors.ncols();
    if k2 == 0 {
        return Err(FactorError::invalid_parameter(
            "test_factors",
            "0 rows",
            "must supply at least 1 test factor or asset",
        ));
    }
    if t <= k1 + k2 {
        return Err(FactorError::insufficient_observations(
            k1 + k2 + 1,
            t,
            "barillas_shanken_spanning_test (requires T > K1 + K2)",
        ));
    }

    let (sh2_benchmark, alphas, betas, residual_cov_mle) = if k1 == 0 {
        // Hotelling T^2 test of H0: mu_{F2} = 0.
        let (means, cov) = sample_mean_and_mle_cov(test_factors)?;
        (0.0, means, Matrix::zeros(k2, 0), cov)
    } else {
        let bench = squared_sharpe(benchmark_factors, config)?;

        // Multivariate OLS spanning regression: F2' = [1, F1'] [alpha'; B'] + E'.
        let f1_s = benchmark_factors.as_slice();
        let mut x_data = vec![0.0_f64; t * (k1 + 1)];
        for period in 0..t {
            x_data[period * (k1 + 1)] = 1.0;
            for j in 0..k1 {
                x_data[period * (k1 + 1) + (j + 1)] = f1_s[j * t + period];
            }
        }
        let x_mat = Matrix::from_vec(t, k1 + 1, x_data)?;
        let y_mat = test_factors.transpose();
        let ols = ols_solve(&x_mat, &y_mat)?;
        if ols.rank < k1 + 1 {
            return Err(FactorError::singular_matrix(
                "barillas_shanken_spanning_test (collinear benchmark factors)",
                0.0,
            ));
        }

        let coef_s = ols.coefficients.as_slice();
        let alphas = coef_s[..k2].to_vec();
        let mut beta_data = vec![0.0_f64; k2 * k1];
        for j in 0..k2 {
            for r in 0..k1 {
                beta_data[j * k1 + r] = coef_s[(r + 1) * k2 + j];
            }
        }
        let betas = Matrix::from_vec(k2, k1, beta_data)?;

        // Residual covariance (MLE denominator T): (1/T) E E' where ols.residuals is T x K2.
        let e_t = ols.residuals.transpose();
        let e_s = e_t.as_slice();
        let inv_t = 1.0 / (t as f64);
        let mut sigma_e = vec![0.0_f64; k2 * k2];
        for a in 0..k2 {
            let row_a = &e_s[a * t..(a + 1) * t];
            for b in a..k2 {
                let row_b = &e_s[b * t..(b + 1) * t];
                let val = dot_unrolled4(row_a, row_b) * inv_t;
                sigma_e[a * k2 + b] = val;
                sigma_e[b * k2 + a] = val;
            }
        }
        let residual_cov_mle = Matrix::from_vec(k2, k2, sigma_e)?;
        (bench.sh2_sample, alphas, betas, residual_cov_mle)
    };

    let chol_e = cholesky(&residual_cov_mle)?;
    let alpha_col = Matrix::from_col_vec(alphas.clone())?;
    let inv_e_alpha = cholesky_solve(&chol_e, &alpha_col)?.as_slice().to_vec();
    let delta_sh2 = neumaier_dot(&alphas, &inv_e_alpha).max(0.0);
    let sh2_combined = sh2_benchmark + delta_sh2;

    // Individual OLS standard errors and t-statistics for each spanning alpha.
    let tf = t as f64;
    let dof_ols = (t - k1 - 1) as f64;
    let se_mult = (1.0 + sh2_benchmark) / dof_ols;
    let sig_s = residual_cov_mle.as_slice();
    let mut alpha_se_ols = Vec::with_capacity(k2);
    let mut alpha_t_ols = Vec::with_capacity(k2);
    for j in 0..k2 {
        // s_j^2 = (T / (T - K1 - 1)) * Sigma_eps[j, j], SE = sqrt(s_j^2 * (1 + Sh^2(F1)) / T)
        //       = sqrt(Sigma_eps[j, j] * (1 + Sh^2(F1)) / (T - K1 - 1)).
        let se = (sig_s[j * k2 + j] * se_mult).max(0.0).sqrt();
        alpha_se_ols.push(se);
        let se_floor = (1e-14 * alphas[j].abs()).max(1e-300);
        alpha_t_ols.push(if se > se_floor { alphas[j] / se } else { 0.0 });
    }

    let df1 = k2;
    let df2 = t - k1 - k2;
    let denom = 1.0 + sh2_benchmark;
    let grs_f_stat = ((df2 as f64) / (df1 as f64)) * (delta_sh2 / denom);
    let p_value = f_dist_upper_tail(grs_f_stat, df1 as f64, df2 as f64)?;

    let wald_chi2_stat = tf * (delta_sh2 / denom);
    let wald_chi2_pvalue = chi2_upper_tail(wald_chi2_stat, df1 as f64)?;

    Ok(SpanningTestResult {
        k1,
        k2,
        t_obs: t,
        alphas,
        alpha_se_ols,
        alpha_t_ols,
        betas,
        residual_cov_mle,
        sh2_benchmark,
        sh2_combined,
        delta_sh2,
        grs_f_stat,
        df1,
        df2,
        p_value,
        wald_chi2_stat,
        wald_chi2_pvalue,
    })
}

/// Filter out rows of `test_factors` that are exact linear combinations of
/// `[1, benchmark_factors]` (e.g., a shared market factor in non-nested model comparisons).
fn spanning_against_non_redundant(
    benchmark_factors: &Matrix,
    test_factors: &Matrix,
    sh2_benchmark: f64,
    config: &SharpeTestConfig,
) -> Result<SpanningTestResult> {
    let k1 = benchmark_factors.nrows();
    let k2 = test_factors.nrows();
    let t = benchmark_factors.ncols();

    let f1_s = benchmark_factors.as_slice();
    let mut x_data = vec![0.0_f64; t * (k1 + 1)];
    for period in 0..t {
        x_data[period * (k1 + 1)] = 1.0;
        for j in 0..k1 {
            x_data[period * (k1 + 1) + (j + 1)] = f1_s[j * t + period];
        }
    }
    let x_mat = Matrix::from_vec(t, k1 + 1, x_data)?;
    let y_mat = test_factors.transpose();
    let ols = ols_solve(&x_mat, &y_mat)?;
    let e_t = ols.residuals.transpose();
    let e_s = e_t.as_slice();
    let f2_s = test_factors.as_slice();

    let mut kept_rows = Vec::with_capacity(k2);
    for j in 0..k2 {
        let e_row = &e_s[j * t..(j + 1) * t];
        let f_row = &f2_s[j * t..(j + 1) * t];
        let e_ss = neumaier_dot(e_row, e_row);
        let f_ss = neumaier_dot(f_row, f_row);
        if f_ss > 0.0 && e_ss > 1e-22 * f_ss {
            kept_rows.push(j);
        }
    }

    if kept_rows.len() == k2 {
        return barillas_shanken_spanning_test(benchmark_factors, test_factors, config);
    }

    if kept_rows.is_empty() {
        // Every factor in test_factors is already spanned identically by benchmark_factors.
        return Ok(SpanningTestResult {
            k1,
            k2: 0,
            t_obs: t,
            alphas: Vec::new(),
            alpha_se_ols: Vec::new(),
            alpha_t_ols: Vec::new(),
            betas: Matrix::zeros(0, k1),
            residual_cov_mle: Matrix::zeros(0, 0),
            sh2_benchmark,
            sh2_combined: sh2_benchmark,
            delta_sh2: 0.0,
            grs_f_stat: 0.0,
            df1: 0,
            df2: t.saturating_sub(k1),
            p_value: 1.0,
            wald_chi2_stat: 0.0,
            wald_chi2_pvalue: 1.0,
        });
    }

    let mut filtered_data = Vec::with_capacity(kept_rows.len() * t);
    for &j in &kept_rows {
        filtered_data.extend_from_slice(&f2_s[j * t..(j + 1) * t]);
    }
    let filtered = Matrix::from_vec(kept_rows.len(), t, filtered_data)?;
    barillas_shanken_spanning_test(benchmark_factors, &filtered, config)
}

/// Compare two non-nested traded factor models `model_a` ($K_A \times T$) and
/// `model_b` ($K_B \times T$) via both Barillas-Shanken spanning tests and the
/// Barillas-Kan-Robotti-Shanken (2020) asymptotic $\Delta \operatorname{Sh}^2$ test.
pub fn barillas_shanken_non_nested_test(
    model_a_name: impl Into<String>,
    model_a: &Matrix,
    model_b_name: impl Into<String>,
    model_b: &Matrix,
    config: &SharpeTestConfig,
) -> Result<NonNestedComparisonResult> {
    config.validate()?;
    model_a.validate_finite("barillas_shanken_non_nested_test::model_a")?;
    model_b.validate_finite("barillas_shanken_non_nested_test::model_b")?;
    if model_a.ncols() != model_b.ncols() {
        return Err(FactorError::dimension_mismatch(
            "barillas_shanken_non_nested_test",
            format!("model_b with {} periods", model_a.ncols()),
            format!("{} periods", model_b.ncols()),
        ));
    }
    let ka = model_a.nrows();
    let kb = model_b.nrows();
    let t = model_a.ncols();
    if ka == 0 || kb == 0 {
        return Err(FactorError::invalid_parameter(
            "model_a/model_b",
            format!("K_A={ka}, K_B={kb}"),
            "both models must have at least 1 factor",
        ));
    }
    if t <= ka + kb {
        return Err(FactorError::insufficient_observations(
            ka + kb + 1,
            t,
            "barillas_shanken_non_nested_test (requires T > K_A + K_B)",
        ));
    }

    let (est_a, w_a) = squared_sharpe_with_raw_weights(model_a, config)?;
    let (est_b, w_b) = squared_sharpe_with_raw_weights(model_b, config)?;
    let diff_sh2 = est_a.sh2_sample - est_b.sh2_sample;

    // Pairwise delta-method influence series (BKRS 2020):
    // d_t = (2 u_{A,t} - u_{A,t}^2 + Sh^2_A) - (2 u_{B,t} - u_{B,t}^2 + Sh^2_B).
    let fa_s = model_a.as_slice();
    let fb_s = model_b.as_slice();
    let mut d_series = Vec::with_capacity(t);
    for period in 0..t {
        let mut u_a = 0.0;
        for j in 0..ka {
            u_a += (fa_s[j * t + period] - est_a.mean_returns[j]) * w_a[j];
        }
        let mut u_b = 0.0;
        for j in 0..kb {
            u_b += (fb_s[j * t + period] - est_b.mean_returns[j]) * w_b[j];
        }
        let term_a = 2.0 * u_a - u_a * u_a + est_a.sh2_sample;
        let term_b = 2.0 * u_b - u_b * u_b + est_b.sh2_sample;
        d_series.push(term_a - term_b);
    }

    let tf = t as f64;
    let v_iid = sum_sq_unrolled4(&d_series) / tf;
    let is_degenerate_nested = v_iid <= 1e-14;

    let (se_diff_iid, se_diff_hac, z_stat_iid, z_stat_hac, p_value_iid, p_value_hac) =
        if is_degenerate_nested {
            (0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
        } else {
            let d_mat = Matrix::from_vec(1, t, d_series)?;
            let v_hac = newey_west_cov(&d_mat, false, &config.hac_config)?
                .get(0, 0)?
                .max(0.0);
            let se_iid = (v_iid / tf).sqrt();
            let se_hac = (v_hac / tf).sqrt();
            let z_iid = diff_sh2 / se_iid;
            let p_iid = normal_two_sided_pvalue(z_iid)?;
            let (z_hac, p_hac) = if se_hac > (1e-14 * diff_sh2.abs()).max(1e-300) {
                let z = diff_sh2 / se_hac;
                (z, normal_two_sided_pvalue(z)?)
            } else {
                (0.0, 1.0)
            };
            (se_iid, se_hac, z_iid, z_hac, p_iid, p_hac)
        };

    let a_spans_b = spanning_against_non_redundant(model_a, model_b, est_a.sh2_sample, config)?;
    let b_spans_a = spanning_against_non_redundant(model_b, model_a, est_b.sh2_sample, config)?;

    Ok(NonNestedComparisonResult {
        model_a_name: model_a_name.into(),
        model_b_name: model_b_name.into(),
        sh2_a: est_a.sh2_sample,
        sh2_b: est_b.sh2_sample,
        sh2_a_unbiased: est_a.sh2_unbiased,
        sh2_b_unbiased: est_b.sh2_unbiased,
        diff_sh2,
        se_diff_iid,
        se_diff_hac,
        z_stat_iid,
        z_stat_hac,
        p_value_iid,
        p_value_hac,
        is_degenerate_nested,
        a_spans_b,
        b_spans_a,
    })
}

/// GMM / Newey-West HAC heteroskedasticity- and autocorrelation-robust spanning
/// test output complementing homoskedastic finite-sample GRS.
#[derive(Debug, Clone)]
pub struct HacSpanningTestResult {
    /// Baseline homoskedastic GRS / Barillas-Shanken spanning result.
    pub grs: SpanningTestResult,
    /// Newey-West HAC covariance matrix of $\hat{\alpha} \in \mathbb{R}^{K_2}$.
    pub alpha_cov_hac: Matrix,
    /// Individual HAC standard errors for $\hat{\alpha}_j$ (length $K_2$).
    pub alpha_se_hac: Vec<f64>,
    /// Individual HAC $t$-statistics $\hat{\alpha}_j / \text{SE}_{\text{HAC}}(\hat{\alpha}_j)$ (length $K_2$).
    pub alpha_t_hac: Vec<f64>,
    /// Individual two-sided asymptotic normal $p$-values (length $K_2$).
    pub alpha_p_hac: Vec<f64>,
    /// Joint GMM-HAC Wald $\chi^2_{K_2}$ statistic $\hat{\alpha}' \widehat{\operatorname{Var}}_{\text{HAC}}(\hat{\alpha})^{-1} \hat{\alpha}$.
    pub wald_hac_stat: f64,
    /// Asymptotic $\chi^2_{K_2}$ upper-tail $p$-value for `wald_hac_stat`.
    pub wald_hac_pvalue: f64,
}

/// Run the GMM / Newey-West HAC spanning test for $f_{2,t} = \alpha + B f_{1,t} + \varepsilon_t$
/// using the exact Schur-complement influence series $\hat{\psi}_{\alpha,t} = [1 - \hat{w}_1'(f_{1,t} - \bar{f}_1)] \hat{\varepsilon}_t$.
pub fn barillas_shanken_hac_spanning_test(
    benchmark_factors: &Matrix,
    test_factors: &Matrix,
    config: &SharpeTestConfig,
) -> Result<HacSpanningTestResult> {
    let grs = barillas_shanken_spanning_test(benchmark_factors, test_factors, config)?;
    let k1 = grs.k1;
    let k2 = grs.k2;
    let t = grs.t_obs;
    let tf = t as f64;

    // Construct q_t = 1 - w_1' (f_{1,t} - f_bar_1) and residuals eps_t = f_{2,t} - alpha - B f_{1,t}.
    let f2_s = test_factors.as_slice();
    let mut psi_data = vec![0.0_f64; k2 * t];

    if k1 == 0 {
        for j in 0..k2 {
            let a_j = grs.alphas[j];
            for period in 0..t {
                psi_data[j * t + period] = f2_s[j * t + period] - a_j;
            }
        }
    } else {
        let (est_1, w_1) = squared_sharpe_with_raw_weights(benchmark_factors, config)?;
        let f1_s = benchmark_factors.as_slice();
        let b_s = grs.betas.as_slice();
        for period in 0..t {
            let mut u_1 = 0.0;
            for r in 0..k1 {
                u_1 += (f1_s[r * t + period] - est_1.mean_returns[r]) * w_1[r];
            }
            let q_t = 1.0 - u_1;
            for j in 0..k2 {
                let mut fit = grs.alphas[j];
                for r in 0..k1 {
                    fit += b_s[j * k1 + r] * f1_s[r * t + period];
                }
                let eps_jt = f2_s[j * t + period] - fit;
                psi_data[j * t + period] = q_t * eps_jt;
            }
        }
    }

    let psi_mat = Matrix::from_vec(k2, t, psi_data)?;
    let omega_hac = newey_west_cov(&psi_mat, false, &config.hac_config)?;
    let alpha_cov_hac = omega_hac.scale(1.0 / tf)?;

    let mut alpha_se_hac = Vec::with_capacity(k2);
    let mut alpha_t_hac = Vec::with_capacity(k2);
    let mut alpha_p_hac = Vec::with_capacity(k2);
    for j in 0..k2 {
        let se = alpha_cov_hac.get(j, j)?.max(0.0).sqrt();
        let se_floor = (1e-14 * grs.alphas[j].abs()).max(1e-300);
        let (t_val, p_val) = if se > se_floor {
            let ts = grs.alphas[j] / se;
            (ts, normal_two_sided_pvalue(ts)?)
        } else {
            (0.0, 1.0)
        };
        alpha_se_hac.push(se);
        alpha_t_hac.push(t_val);
        alpha_p_hac.push(p_val);
    }

    let inv_cov_alpha = solve_spd_vec(&alpha_cov_hac, &grs.alphas)?;
    let wald_hac_stat = neumaier_dot(&grs.alphas, &inv_cov_alpha).max(0.0);
    let wald_hac_pvalue = chi2_upper_tail(wald_hac_stat, k2 as f64)?;

    Ok(HacSpanningTestResult {
        grs,
        alpha_cov_hac,
        alpha_se_hac,
        alpha_t_hac,
        alpha_p_hac,
        wald_hac_stat,
        wald_hac_pvalue,
    })
}
