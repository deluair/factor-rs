//! Cross-sectional equity panel representation and deterministic synthetic
//! Data Generating Process (DGP) for benchmark and parity verification.
//!
//! Supports both balanced and unbalanced observation masks along with
//! pre-aligned time-varying firm characteristics $Z_t \in \mathbb{R}^{N \times L}$.

use std::thread;

use crate::error::{FactorError, Result};
use crate::linalg::{
    dot_unrolled4, neumaier_dot, qr_decompose, worker_count, Matrix, WelfordStats,
};
use crate::rng::Rng;

/// Cross-sectional panel of excess returns $R \in \mathbb{R}^{N \times T}$ and
/// optional observable firm characteristics $\{Z_t\}_{t=0}^{T-1}$ where each
/// $Z_t \in \mathbb{R}^{N \times L}$ holds characteristics known immediately
/// prior to realizing excess return $r_t$.
#[derive(Debug, Clone)]
pub struct EquityPanel {
    /// Excess return matrix $R \in \mathbb{R}^{N \times T}$ (assets $\times$ periods).
    pub returns: Matrix,
    /// Optional per-period characteristic matrices, length $T$, each $N \times L$.
    pub characteristics: Option<Vec<Matrix>>,
    /// Optional row-major observation mask of length $N \cdot T$ (`true` = observed).
    pub observed_mask: Option<Vec<bool>>,
    /// Optional asset identifiers (length $N$).
    pub asset_ids: Option<Vec<String>>,
    /// Optional period/date labels (length $T$).
    pub period_labels: Option<Vec<String>>,
    /// Optional characteristic names (length $L$).
    pub characteristic_names: Option<Vec<String>>,
}

impl EquityPanel {
    /// Construct a balanced return-only panel $R \in \mathbb{R}^{N \times T}$.
    pub fn from_returns(returns: Matrix) -> Result<Self> {
        if returns.nrows() == 0 || returns.ncols() == 0 {
            return Err(FactorError::dimension_mismatch(
                "EquityPanel::from_returns",
                "non-empty N x T return matrix",
                format!("{}x{}", returns.nrows(), returns.ncols()),
            ));
        }
        returns.validate_finite("EquityPanel::from_returns")?;
        Ok(Self {
            returns,
            characteristics: None,
            observed_mask: None,
            asset_ids: None,
            period_labels: None,
            characteristic_names: None,
        })
    }

    /// Construct a panel with excess returns $R \in \mathbb{R}^{N \times T}$ and
    /// characteristic slices $\{Z_t\}_{t=0}^{T-1}$ (each $N \times L$).
    pub fn with_characteristics(returns: Matrix, characteristics: Vec<Matrix>) -> Result<Self> {
        let mut panel = Self::from_returns(returns)?;
        let n = panel.n_assets();
        let t = panel.n_periods();
        if characteristics.len() != t {
            return Err(FactorError::dimension_mismatch(
                "EquityPanel::with_characteristics",
                format!("{t} characteristic matrices"),
                format!("{} matrices", characteristics.len()),
            ));
        }
        let mut l_expected: Option<usize> = None;
        for (period, z_t) in characteristics.iter().enumerate() {
            if z_t.nrows() != n || z_t.ncols() == 0 {
                return Err(FactorError::dimension_mismatch(
                    "EquityPanel::with_characteristics",
                    format!("{n} x L (L >= 1) at period {period}"),
                    format!("{}x{}", z_t.nrows(), z_t.ncols()),
                ));
            }
            if let Some(l_exp) = l_expected {
                if z_t.ncols() != l_exp {
                    return Err(FactorError::dimension_mismatch(
                        "EquityPanel::with_characteristics",
                        format!("{n}x{l_exp} at period {period}"),
                        format!("{}x{}", z_t.nrows(), z_t.ncols()),
                    ));
                }
            } else {
                l_expected = Some(z_t.ncols());
            }
            z_t.validate_finite("EquityPanel::characteristics")?;
        }
        panel.characteristics = Some(characteristics);
        Ok(panel)
    }

    /// Attach an unbalanced observation mask of length $N \cdot T$.
    pub fn with_observed_mask(mut self, mask: Vec<bool>) -> Result<Self> {
        let expected = self.n_assets() * self.n_periods();
        if mask.len() != expected {
            return Err(FactorError::dimension_mismatch(
                "EquityPanel::with_observed_mask",
                format!("mask length {expected} (N*T)"),
                format!("length {}", mask.len()),
            ));
        }
        self.observed_mask = Some(mask);
        Ok(self)
    }

    /// Number of cross-sectional assets $N$.
    pub fn n_assets(&self) -> usize {
        self.returns.nrows()
    }

    /// Number of time periods $T$.
    pub fn n_periods(&self) -> usize {
        self.returns.ncols()
    }

    /// Number of firm characteristics $L$ if present.
    pub fn n_characteristics(&self) -> Option<usize> {
        self.characteristics
            .as_ref()
            .and_then(|zs| zs.first().map(Matrix::ncols))
    }

    /// Returns `true` if observation `(asset, period)` is present.
    pub fn is_observed(&self, asset: usize, period: usize) -> Result<bool> {
        if asset >= self.n_assets() || period >= self.n_periods() {
            return Err(FactorError::dimension_mismatch(
                "EquityPanel::is_observed",
                format!("asset < {}, period < {}", self.n_assets(), self.n_periods()),
                format!("({asset}, {period})"),
            ));
        }
        match &self.observed_mask {
            None => Ok(true),
            Some(mask) => Ok(mask[asset * self.n_periods() + period]),
        }
    }
}

/// Configuration for the synthetic cross-sectional equity panel DGP documented
/// in `docs/MATH_SPEC.md` §7.
#[derive(Debug, Clone)]
pub struct BenchmarkDgpConfig {
    /// Number of stocks $N$ (default `500`, parity preset `100`).
    pub n_assets: usize,
    /// Number of monthly periods $T$ (default `360`, parity preset `120`).
    pub n_periods: usize,
    /// Number of observable firm characteristics $L$ (default `10`).
    pub n_characteristics: usize,
    /// Number of true latent pricing factors $K$ (default `5`).
    pub n_factors: usize,
    /// Number of observable Giglio-Xiu candidate factors $D$ (default `4`).
    pub n_candidates: usize,
    /// Include an intercept column of ones as characteristic 0 (default `true`).
    pub include_intercept_char: bool,
    /// L2 norm of true mispricing vector $\Gamma_\alpha \perp \Gamma_\beta$ (default `0.0`).
    pub alpha_norm: f64,
    /// Monthly idiosyncratic volatility range `(min, max)` across stocks.
    pub idio_vol_range: (f64, f64),
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for BenchmarkDgpConfig {
    fn default() -> Self {
        Self::full_benchmark()
    }
}

impl BenchmarkDgpConfig {
    /// Standard full-scale benchmark dataset: $N=500, T=360, L=10, K=5$.
    pub fn full_benchmark() -> Self {
        Self {
            n_assets: 500,
            n_periods: 360,
            n_characteristics: 10,
            n_factors: 5,
            n_candidates: 4,
            include_intercept_char: true,
            alpha_norm: 0.0,
            idio_vol_range: (0.04, 0.10),
            seed: 2026_0500_0360,
        }
    }

    /// Smaller exact-parity verification dataset: $N=100, T=120, L=10, K=5$.
    pub fn parity_preset() -> Self {
        Self {
            n_assets: 100,
            n_periods: 120,
            n_characteristics: 10,
            n_factors: 5,
            n_candidates: 4,
            include_intercept_char: true,
            alpha_norm: 0.0,
            idio_vol_range: (0.04, 0.10),
            seed: 2026_0100_0120,
        }
    }

    /// Validate all structural DGP parameters.
    pub fn validate(&self) -> Result<()> {
        if self.n_assets < 2 {
            return Err(FactorError::invalid_parameter(
                "n_assets",
                format!("{}", self.n_assets),
                "must be at least 2",
            ));
        }
        if self.n_periods < 2 {
            return Err(FactorError::invalid_parameter(
                "n_periods",
                format!("{}", self.n_periods),
                "must be at least 2",
            ));
        }
        if self.n_characteristics == 0 {
            return Err(FactorError::invalid_parameter(
                "n_characteristics",
                "0",
                "must be at least 1",
            ));
        }
        if self.n_factors == 0 || self.n_factors > self.n_characteristics {
            return Err(FactorError::invalid_parameter(
                "n_factors",
                format!("{}", self.n_factors),
                format!("must satisfy 1 <= K <= L ({})", self.n_characteristics),
            ));
        }
        if !self.alpha_norm.is_finite() || self.alpha_norm < 0.0 {
            return Err(FactorError::invalid_parameter(
                "alpha_norm",
                format!("{}", self.alpha_norm),
                "must be finite and non-negative",
            ));
        }
        let (v_lo, v_hi) = self.idio_vol_range;
        if !v_lo.is_finite() || !v_hi.is_finite() || v_lo <= 0.0 || v_hi < v_lo {
            return Err(FactorError::invalid_parameter(
                "idio_vol_range",
                format!("({v_lo}, {v_hi})"),
                "requires 0 < min <= max",
            ));
        }
        Ok(())
    }
}

/// Complete simulated asset pricing economy including ground-truth latent
/// parameters for Monte Carlo and parity verification.
#[derive(Debug, Clone)]
pub struct SimulatedPanel {
    /// Observed equity excess returns and firm characteristics.
    pub panel: EquityPanel,
    /// True latent factors $F_{\text{true}} \in \mathbb{R}^{K \times T}$.
    pub true_factors: Matrix,
    /// True orthonormal characteristic-to-beta mapping $\Gamma_{\beta,\text{true}} \in \mathbb{R}^{L \times K}$.
    pub true_gamma_beta: Matrix,
    /// True mispricing mapping $\Gamma_{\alpha,\text{true}} \in \mathbb{R}^{L}$.
    pub true_gamma_alpha: Vec<f64>,
    /// True latent factor risk premia $\lambda_{\text{true}} \in \mathbb{R}^{K}$.
    pub true_risk_premia: Vec<f64>,
    /// Observed candidate factors $G \in \mathbb{R}^{D \times T}$ for Giglio-Xiu 3-pass.
    pub candidate_factors: Matrix,
    /// True exposure matrix $\eta_{\text{true}} \in \mathbb{R}^{D \times K}$ mapping latent factors to $G$.
    pub true_eta: Matrix,
    /// True candidate factor risk premia $\lambda_{g,\text{true}} = \eta_{\text{true}} \lambda_{\text{true}} \in \mathbb{R}^{D}$.
    pub true_candidate_premia: Vec<f64>,
}

/// Generate a reproducible synthetic cross-sectional equity panel from [`BenchmarkDgpConfig`].
pub fn simulate_benchmark_panel(config: &BenchmarkDgpConfig) -> Result<SimulatedPanel> {
    config.validate()?;
    let n = config.n_assets;
    let t = config.n_periods;
    let l = config.n_characteristics;
    let k = config.n_factors;
    let d = config.n_candidates;

    let mut rng = Rng::seed_from_u64(config.seed);

    // 1. Construct orthonormal true Gamma_beta (L x K) via QR of random Gaussian draw.
    let mut raw_gb = vec![0.0_f64; l * k];
    for v in &mut raw_gb {
        *v = rng.next_normal();
    }
    let qr_gb = qr_decompose(&Matrix::from_vec(l, k, raw_gb)?)?;
    let true_gamma_beta = qr_gb.q;

    // 2. Construct true Gamma_alpha (length L), orthogonal to Gamma_beta when L > K.
    let mut true_gamma_alpha = vec![0.0_f64; l];
    if config.alpha_norm > 0.0 {
        let mut a: Vec<f64> = (0..l).map(|_| rng.next_normal()).collect();
        if l > k {
            for col in 0..k {
                let g_col = true_gamma_beta.col(col)?;
                let proj = neumaier_dot(&g_col, &a);
                for row in 0..l {
                    a[row] -= proj * g_col[row];
                }
            }
        }
        let norm_a = neumaier_dot(&a, &a).sqrt();
        if norm_a > 1e-14 {
            let scale = config.alpha_norm / norm_a;
            for (dst, &val) in true_gamma_alpha.iter_mut().zip(a.iter()) {
                *dst = val * scale;
            }
        }
    }

    // 3. Construct well-separated latent factor volatilities and monthly risk premia.
    let mut factor_vols = Vec::with_capacity(k);
    let mut true_risk_premia = Vec::with_capacity(k);
    let inv_sqrt_12 = 1.0 / 12.0_f64.sqrt();
    for j in 0..k {
        let vol = 0.055 * 0.78_f64.powi(j as i32);
        let frac = if k > 1 {
            (j as f64) / ((k - 1) as f64)
        } else {
            0.0
        };
        let ann_sharpe = 0.85 - 0.50 * frac;
        factor_vols.push(vol);
        true_risk_premia.push(ann_sharpe * inv_sqrt_12 * vol);
    }

    // Draw latent innovations v_{k,t} ~ N(0, sigma_k^2) and factors f_{k,t} = lambda_k + v_{k,t}.
    let mut v_innov = vec![0.0_f64; k * t];
    let mut f_data = vec![0.0_f64; k * t];
    for j in 0..k {
        let vol = factor_vols[j];
        let lam = true_risk_premia[j];
        for period in 0..t {
            let v = vol * rng.next_normal();
            v_innov[j * t + period] = v;
            f_data[j * t + period] = lam + v;
        }
    }
    let true_factors = Matrix::from_vec(k, t, f_data)?;

    // 4. Generate persistent AR(1) firm characteristics Z_t (N x L) standardized cross-sectionally.
    let char_start = usize::from(config.include_intercept_char);
    let n_dyn = l - char_start;
    let mut phis = Vec::with_capacity(n_dyn);
    for idx in 0..n_dyn {
        let frac = if n_dyn > 1 {
            (idx as f64) / ((n_dyn - 1) as f64)
        } else {
            0.5
        };
        phis.push(0.85 + 0.13 * frac);
    }

    let mut state = vec![0.0_f64; n * n_dyn];
    for val in &mut state {
        *val = rng.next_normal();
    }

    let mut characteristics = Vec::with_capacity(t);
    for period in 0..t {
        if period > 0 {
            for (c, &phi) in phis.iter().enumerate() {
                let innov_sd = (1.0 - phi * phi).sqrt();
                for i in 0..n {
                    let idx = i * n_dyn + c;
                    state[idx] = phi * state[idx] + innov_sd * rng.next_normal();
                }
            }
        }

        let mut z_data = vec![0.0_f64; n * l];
        if config.include_intercept_char {
            for i in 0..n {
                z_data[i * l] = 1.0;
            }
        }
        for c in 0..n_dyn {
            let mut stats = WelfordStats::new();
            for i in 0..n {
                stats.update(state[i * n_dyn + c])?;
            }
            let mean = stats.mean()?;
            let sd = stats.variance_mle()?.sqrt().max(1e-12);
            let col_idx = char_start + c;
            for i in 0..n {
                z_data[i * l + col_idx] = (state[i * n_dyn + c] - mean) / sd;
            }
        }
        characteristics.push(Matrix::from_vec(n, l, z_data)?);
    }

    // 5. Generate excess returns R (N x T) = Z_t (Gamma_alpha + Gamma_beta f_t) + eps_t.
    let (v_lo, v_hi) = config.idio_vol_range;
    let mut idio_vols = Vec::with_capacity(n);
    for i in 0..n {
        let frac = if n > 1 {
            (i as f64) / ((n - 1) as f64)
        } else {
            0.5
        };
        idio_vols.push(v_lo + (v_hi - v_lo) * frac);
    }

    let gb_data = true_gamma_beta.as_slice();
    let f_slice = true_factors.as_slice();
    let mut r_data = vec![0.0_f64; n * t];

    for period in 0..t {
        // Compute theta_t = Gamma_alpha + Gamma_beta * f_t (length L).
        let mut theta = true_gamma_alpha.clone();
        for ell in 0..l {
            let mut sum = 0.0;
            for j in 0..k {
                sum += gb_data[ell * k + j] * f_slice[j * t + period];
            }
            theta[ell] += sum;
        }
        let z_slice = characteristics[period].as_slice();
        for (i, &vol_i) in idio_vols.iter().enumerate() {
            let z_row = &z_slice[i * l..(i + 1) * l];
            let sys = dot_unrolled4(z_row, &theta);
            let eps = vol_i * rng.next_normal();
            r_data[i * t + period] = sys + eps;
        }
    }
    let returns = Matrix::from_vec(n, t, r_data)?;

    // 6. Generate Giglio-Xiu candidate factors G (D x T) = mu_g + eta_true * v_t + z_t.
    let mut eta_data = vec![0.0_f64; d * k];
    let mut g_data = vec![0.0_f64; d * t];
    let mut true_candidate_premia = vec![0.0_f64; d];

    for c_idx in 0..d {
        let is_weak = d >= 3 && c_idx == d - 1;
        if is_weak {
            // Pure-noise unspanned factor (eta_d = 0).
            for period in 0..t {
                g_data[c_idx * t + period] = 0.04 * rng.next_normal();
            }
            true_candidate_premia[c_idx] = 0.0;
        } else {
            // Non-zero exposure to latent factors.
            let mut signal_var = 0.0;
            for j in 0..k {
                let loading = if j == (c_idx % k) {
                    1.0
                } else {
                    0.35 * rng.next_normal()
                };
                eta_data[c_idx * k + j] = loading;
                signal_var += (loading * factor_vols[j]).powi(2);
            }
            let eta_row = &eta_data[c_idx * k..(c_idx + 1) * k];
            let prem = neumaier_dot(eta_row, &true_risk_premia);
            true_candidate_premia[c_idx] = prem;

            // Strong candidates (~0.70 R^2) for first half, noisy (~0.25 R^2) for remainder.
            let target_r2 = if c_idx * 2 < d { 0.70 } else { 0.25 };
            let noise_sd = (signal_var * (1.0 - target_r2) / target_r2).sqrt();
            for period in 0..t {
                let mut sig = 0.0;
                for j in 0..k {
                    sig += eta_row[j] * v_innov[j * t + period];
                }
                g_data[c_idx * t + period] = prem + sig + noise_sd * rng.next_normal();
            }
        }
    }

    let true_eta = Matrix::from_vec(d, k, eta_data)?;
    let candidate_factors = Matrix::from_vec(d, t, g_data)?;

    let mut panel = EquityPanel::with_characteristics(returns, characteristics)?;
    panel.asset_ids = Some((1..=n).map(|i| format!("ASSET_{i:04}")).collect());
    panel.period_labels = Some((1..=t).map(|p| format!("T{p:04}")).collect());
    let mut char_names = Vec::with_capacity(l);
    if config.include_intercept_char {
        char_names.push("CONST".to_string());
    }
    for c in 1..=n_dyn {
        char_names.push(format!("CHAR_{c:02}"));
    }
    panel.characteristic_names = Some(char_names);

    Ok(SimulatedPanel {
        panel,
        true_factors,
        true_gamma_beta,
        true_gamma_alpha,
        true_risk_premia,
        candidate_factors,
        true_eta,
        true_candidate_premia,
    })
}

/// Configuration for the synthetic Harvey-Liu-Zhu (2016) correlated factor-zoo DGP
/// documented in `docs/MATH_SPEC.md` §7.2 Item 6.
#[derive(Debug, Clone, Copy)]
pub struct FactorZooDgpConfig {
    /// Total number of tested candidate factors $M$ (default `315`, parity `200`).
    pub n_factors: usize,
    /// Number of monthly return observations $T$ (default `360`, parity `120`).
    pub n_periods: usize,
    /// Fraction of factors with non-zero true risk premia (`0.15` = 15% true priced factors).
    pub signal_fraction: f64,
    /// Pairwise cross-factor correlation $\rho \in [0, 0.95)$ inducing realistic dependence.
    pub pairwise_correlation: f64,
    /// Monthly factor volatility (default `0.045`).
    pub monthly_vol: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for FactorZooDgpConfig {
    fn default() -> Self {
        Self::full_benchmark()
    }
}

impl FactorZooDgpConfig {
    /// Full Harvey-Liu-Zhu (2016) 315-factor zoo over $T = 360$ months.
    pub fn full_benchmark() -> Self {
        Self {
            n_factors: 315,
            n_periods: 360,
            signal_fraction: 0.15,
            pairwise_correlation: 0.25,
            monthly_vol: 0.045,
            seed: 2016_0315_0360,
        }
    }

    /// Parity preset: $M = 200$ candidate factors over $T = 120$ months.
    pub fn parity_preset() -> Self {
        Self {
            n_factors: 200,
            n_periods: 120,
            signal_fraction: 0.15,
            pairwise_correlation: 0.25,
            monthly_vol: 0.045,
            seed: 2016_0200_0120,
        }
    }

    /// Validate DGP parameters.
    pub fn validate(&self) -> Result<()> {
        if self.n_factors == 0 {
            return Err(FactorError::invalid_parameter(
                "n_factors",
                "0",
                "must be at least 1",
            ));
        }
        if self.n_periods < 3 {
            return Err(FactorError::insufficient_observations(
                3,
                self.n_periods,
                "FactorZooDgpConfig::validate",
            ));
        }
        if !self.signal_fraction.is_finite() || !(0.0..=1.0).contains(&self.signal_fraction) {
            return Err(FactorError::invalid_parameter(
                "signal_fraction",
                format!("{}", self.signal_fraction),
                "must lie in [0, 1]",
            ));
        }
        if !self.pairwise_correlation.is_finite()
            || !(0.0..0.99).contains(&self.pairwise_correlation)
        {
            return Err(FactorError::invalid_parameter(
                "pairwise_correlation",
                format!("{}", self.pairwise_correlation),
                "must lie in [0, 0.99)",
            ));
        }
        if !self.monthly_vol.is_finite() || self.monthly_vol <= 0.0 {
            return Err(FactorError::invalid_parameter(
                "monthly_vol",
                format!("{}", self.monthly_vol),
                "must be finite and strictly positive",
            ));
        }
        Ok(())
    }
}

/// Simulated factor zoo containing full $M \times T$ factor excess-return histories,
/// ground-truth null indicators, and computed OLS and Newey-West HAC $t$-statistics.
#[derive(Debug, Clone)]
pub struct SimulatedFactorZoo {
    /// Factor excess-return matrix $G \in \mathbb{R}^{M \times T}$.
    pub factor_returns: Matrix,
    /// Factor names (length $M$).
    pub factor_names: Vec<String>,
    /// `true` if factor $i$ has non-zero ground-truth risk premium (length $M$).
    pub is_true_factor: Vec<bool>,
    /// Ground-truth monthly risk premia $\mu_i$ (length $M$).
    pub true_premia: Vec<f64>,
    /// Realized sample mean returns $\bar{g}_i$ (length $M$).
    pub sample_means: Vec<f64>,
    /// Realized i.i.d. OLS $t$-statistics $\bar{g}_i / (s_i / \sqrt{T})$ (length $M$).
    pub t_stats_ols: Vec<f64>,
    /// Realized Newey-West HAC $t$-statistics (length $M$).
    pub t_stats_hac: Vec<f64>,
}

/// Simulate a correlated Harvey-Liu-Zhu (2016) factor zoo and compute exact sample
/// OLS and Newey-West HAC $t$-statistics from the realized return panel.
pub fn simulate_factor_zoo(config: &FactorZooDgpConfig) -> Result<SimulatedFactorZoo> {
    use crate::stats::{newey_west_var_1d_in_place, HacConfig};

    config.validate()?;
    let m = config.n_factors;
    let t = config.n_periods;
    let n_true = ((m as f64) * config.signal_fraction).round() as usize;
    let n_true = n_true.min(m);

    let mut rng = Rng::seed_from_u64(config.seed);
    let rho = config.pairwise_correlation;
    let common_wt = rho.sqrt();
    let idio_wt = (1.0 - rho).sqrt();
    let vol = config.monthly_vol;
    let inv_sqrt_12 = 1.0 / 12.0_f64.sqrt();

    let common_shocks: Vec<f64> = (0..t).map(|_| rng.next_normal()).collect();

    let mut g_data = vec![0.0_f64; m * t];
    let mut factor_names = Vec::with_capacity(m);
    let mut is_true_factor = Vec::with_capacity(m);
    let mut true_premia = Vec::with_capacity(m);
    let mut sample_means = Vec::with_capacity(m);
    let mut t_stats_ols = Vec::with_capacity(m);

    let tf = t as f64;
    let sqrt_t = tf.sqrt();
    let hac_cfg = HacConfig::default();

    for i in 0..m {
        factor_names.push(format!("ZOO_{:03}", i + 1));
        let is_sig = i < n_true;
        is_true_factor.push(is_sig);
        let mu = if is_sig {
            let frac = if n_true > 1 {
                (i as f64) / ((n_true - 1) as f64)
            } else {
                0.0
            };
            // Annualized Sharpe ratios spanning [0.55, 1.15] across true factors.
            let ann_sr = 1.15 - 0.60 * frac;
            ann_sr * inv_sqrt_12 * vol
        } else {
            0.0
        };
        true_premia.push(mu);

        let mut w = WelfordStats::new();
        let row_off = i * t;
        for (period, &c_shock) in common_shocks.iter().enumerate() {
            let z = common_wt * c_shock + idio_wt * rng.next_normal();
            let ret = mu + vol * z;
            g_data[row_off + period] = ret;
            w.update(ret)?;
        }
        let mean = w.mean()?;
        let sd_unbiased = w.variance_unbiased()?.sqrt();
        sample_means.push(mean);
        let se_ols = sd_unbiased / sqrt_t;
        let t_ols = if se_ols > (1e-14 * mean.abs()).max(1e-300) {
            mean / se_ols
        } else {
            0.0
        };
        t_stats_ols.push(t_ols);
    }

    // Compute per-factor Newey-West HAC t-statistics in parallel using zero-allocation 1D scratch buffers.
    let n_threads = if m >= 32 { worker_count().min(m) } else { 1 };
    let mut t_stats_hac = vec![0.0_f64; m];
    if n_threads <= 1 {
        let mut work = vec![0.0_f64; t];
        for i in 0..m {
            let row = &g_data[i * t..(i + 1) * t];
            let lr_var = newey_west_var_1d_in_place(row, true, &hac_cfg, &mut work)?.max(0.0);
            let se_hac = (lr_var / tf).sqrt();
            t_stats_hac[i] = if se_hac > (1e-14 * sample_means[i].abs()).max(1e-300) {
                sample_means[i] / se_hac
            } else {
                0.0
            };
        }
    } else {
        let chunk_size = m.div_ceil(n_threads);
        let mut hac_res: Vec<Result<f64>> = (0..m).map(|_| Ok(0.0)).collect();
        let g_ref = &g_data;
        let means_ref = &sample_means;
        thread::scope(|scope| {
            for (chunk_idx, res_chunk) in hac_res.chunks_mut(chunk_size).enumerate() {
                let start = chunk_idx * chunk_size;
                scope.spawn(move || {
                    let mut work = vec![0.0_f64; t];
                    for (offset, slot) in res_chunk.iter_mut().enumerate() {
                        let i = start + offset;
                        let row = &g_ref[i * t..(i + 1) * t];
                        *slot =
                            newey_west_var_1d_in_place(row, true, &hac_cfg, &mut work).map(|v| {
                                let se_hac = (v.max(0.0) / tf).sqrt();
                                if se_hac > (1e-14 * means_ref[i].abs()).max(1e-300) {
                                    means_ref[i] / se_hac
                                } else {
                                    0.0
                                }
                            });
                    }
                });
            }
        });
        for (i, r) in hac_res.into_iter().enumerate() {
            t_stats_hac[i] = r?;
        }
    }

    Ok(SimulatedFactorZoo {
        factor_returns: Matrix::from_vec(m, t, g_data)?,
        factor_names,
        is_true_factor,
        true_premia,
        sample_means,
        t_stats_ols,
        t_stats_hac,
    })
}
