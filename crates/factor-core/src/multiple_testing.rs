//! Harvey, Liu & Zhu (2016, RFS) Multiple Testing for the Factor Zoo.
//!
//! Implements Bonferroni (FWER), Holm (1979) step-down (FWER), Benjamini-Hochberg
//! (1995) step-up (FDR under independence/PRDS), Benjamini-Hochberg-Yekutieli
//! (2001) step-up (FDR under arbitrary dependence), implied $t$-statistic hurdles,
//! and Harvey & Liu (2015) / HLZ haircut Sharpe ratios.

use std::thread;

use crate::error::{FactorError, Result};
use crate::linalg::{dot_unrolled4, sum_sq_unrolled4, worker_count, Matrix, WelfordStats};
use crate::rng::Rng;
use crate::stats::{
    normal_inv_upper_tail, normal_two_sided_pvalue, normal_upper_tail, student_t_inv_upper_tail,
    student_t_two_sided_pvalue, student_t_upper_tail,
};

/// Multiple-testing adjustment procedure selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultipleTestingMethod {
    /// Bonferroni family-wise error rate control ($p^{\text{adj}} = \min(1, M p)$).
    Bonferroni,
    /// Holm (1979) step-down FWER control.
    Holm,
    /// Benjamini & Hochberg (1995) step-up FDR control.
    BenjaminiHochberg,
    /// Benjamini, Hochberg & Yekutieli (2001) step-up FDR control under arbitrary dependence.
    BenjaminiHochbergYekutieli,
}

/// Reference null distribution used to convert $t$-statistics to raw $p$-values
/// and invert significance cutoffs into $t$-statistic hurdles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TestDistribution {
    /// Asymptotic standard normal $\mathcal{N}(0, 1)$ (HLZ 2016 baseline).
    StandardNormal,
    /// Finite-sample Student-$t$ distribution with `df > 0` degrees of freedom.
    StudentT {
        /// Degrees of freedom $\nu > 0$.
        df: f64,
    },
}

/// Input specification for a single tested factor / strategy in the factor zoo.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorHypothesis {
    /// Factor or anomaly name (e.g., `"SMB"`, `"HML"`, `"UMD"`).
    pub name: String,
    /// Observed $t$-statistic.
    pub t_stat: f64,
    /// Optional per-factor Student-$t$ degrees of freedom overriding the global config.
    pub df: Option<f64>,
}

impl FactorHypothesis {
    /// Create a factor hypothesis using the global distribution in [`MultipleTestingConfig`].
    pub fn new(name: impl Into<String>, t_stat: f64) -> Self {
        Self {
            name: name.into(),
            t_stat,
            df: None,
        }
    }

    /// Create a factor hypothesis with an explicit Student-$t$ degrees of freedom.
    pub fn with_df(name: impl Into<String>, t_stat: f64, df: f64) -> Self {
        Self {
            name: name.into(),
            t_stat,
            df: Some(df),
        }
    }
}

/// Configuration for Harvey, Liu & Zhu (2016) multiple-testing evaluation.
#[derive(Debug, Clone, Copy)]
pub struct MultipleTestingConfig {
    /// Nominal significance / FWER / FDR level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Default null distribution for converting $t$-stats and hurdles (default `StandardNormal`).
    pub distribution: TestDistribution,
    /// Two-sided test (`true`, default) vs one-sided upper-tail test (`false`).
    pub two_sided: bool,
    /// Optional effective test count $M_{\text{eff}} \ge M$ modeling unpublished
    /// data-mined tests in the file drawer (HLZ 2016 Section 2).
    pub total_tests_override: Option<usize>,
}

impl Default for MultipleTestingConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            distribution: TestDistribution::StandardNormal,
            two_sided: true,
            total_tests_override: None,
        }
    }
}

impl MultipleTestingConfig {
    /// Validate configuration parameters against observed test count `m_observed`.
    pub fn validate(&self, m_observed: usize) -> Result<usize> {
        if m_observed == 0 {
            return Err(FactorError::insufficient_observations(
                1,
                0,
                "MultipleTestingConfig::validate",
            ));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(FactorError::invalid_parameter(
                "alpha",
                format!("{}", self.alpha),
                "must lie strictly in (0, 1)",
            ));
        }
        if let TestDistribution::StudentT { df } = self.distribution {
            if !df.is_finite() || df <= 0.0 {
                return Err(FactorError::invalid_parameter(
                    "distribution.df",
                    format!("{df}"),
                    "must be finite and strictly positive",
                ));
            }
        }
        let m_eff = self.total_tests_override.unwrap_or(m_observed);
        if m_eff < m_observed {
            return Err(FactorError::invalid_parameter(
                "total_tests_override",
                format!("{m_eff}"),
                format!("must be >= observed hypothesis count {m_observed}"),
            ));
        }
        Ok(m_eff)
    }
}

/// Adjusted $p$-values and rejection decisions for a single factor hypothesis.
#[derive(Debug, Clone)]
pub struct AdjustedFactorTest {
    /// Factor label.
    pub name: String,
    /// Original 0-based index in the input slice.
    pub original_index: usize,
    /// 1-based rank ordered by ascending raw $p$-value ($1 \dots M$).
    pub rank: usize,
    /// Original signed $t$-statistic.
    pub t_stat: f64,
    /// Magnitude $|t_i|$.
    pub abs_t_stat: f64,
    /// Unadjusted raw $p$-value.
    pub raw_p_value: f64,
    /// Bonferroni adjusted $p$-value.
    pub p_bonferroni: f64,
    /// Holm (1979) step-down adjusted $p$-value.
    pub p_holm: f64,
    /// Benjamini-Hochberg (1995) adjusted $p$-value.
    pub p_bh: f64,
    /// Benjamini-Hochberg-Yekutieli (2001) adjusted $p$-value.
    pub p_bhy: f64,
    /// Rejection indicator under Bonferroni at level $\alpha$.
    pub reject_bonferroni: bool,
    /// Rejection indicator under Holm at level $\alpha$.
    pub reject_holm: bool,
    /// Rejection indicator under BH at level $\alpha$.
    pub reject_bh: bool,
    /// Rejection indicator under BHY at level $\alpha$.
    pub reject_bhy: bool,
}

/// Implied $p$-value cutoffs and critical $|t|$-statistic hurdles for $M_{\text{eff}}$ tests.
#[derive(Debug, Clone, Copy)]
pub struct HurdleThresholds {
    /// Effective number of tests $M_{\text{eff}}$.
    pub m_tests: usize,
    /// Nominal significance level $\alpha$.
    pub alpha: f64,
    /// Harmonic dependence constant $c(M_{\text{eff}}) = \sum_{j=1}^{M_{\text{eff}}} 1/j$.
    pub c_m: f64,
    /// Unadjusted single-test $|t|$-hurdle at $\alpha$.
    pub single_test_t_hurdle: f64,
    /// Bonferroni $p$-value cutoff $\alpha / M_{\text{eff}}$.
    pub bonferroni_p_cutoff: f64,
    /// Bonferroni critical $|t|$-hurdle.
    pub bonferroni_t_hurdle: f64,
    /// Holm rank-$M$ (most permissive) $|t|$-hurdle.
    pub holm_min_t_hurdle: f64,
    /// BH rank-1 (strictest) $|t|$-hurdle.
    pub bh_first_t_hurdle: f64,
    /// BHY rank-1 (strictest) $|t|$-hurdle: $Q(1 - \frac{\alpha}{2 M c(M)})$.
    pub bhy_first_t_hurdle: f64,
    /// BHY median-rank ($i = \lceil M / 2 \rceil$) $|t|$-hurdle.
    pub bhy_median_t_hurdle: f64,
    /// BHY rank-$M$ (most permissive) $|t|$-hurdle: $Q(1 - \frac{\alpha}{2 c(M)})$.
    pub bhy_last_t_hurdle: f64,
    /// Empirical HLZ implied $|t|$-hurdle (smallest $|t_i|$ rejected under BHY, or `bhy_first_t_hurdle` if none).
    pub empirical_bhy_t_hurdle: f64,
}

/// Complete Harvey-Liu-Zhu (2016) multiple-testing evaluation report.
#[derive(Debug, Clone)]
pub struct MultipleTestingResult {
    /// Configuration used for the evaluation.
    pub config: MultipleTestingConfig,
    /// Effective number of tests $M_{\text{eff}}$.
    pub m_effective: usize,
    /// Harmonic constant $c(M_{\text{eff}}) = \sum_{j=1}^{M_{\text{eff}}} 1/j$.
    pub c_m: f64,
    /// Adjusted results sorted in original input order (each carries its rank $1 \dots M$).
    pub tests: Vec<AdjustedFactorTest>,
    /// Number of hypotheses rejected under unadjusted raw $p \le \alpha$.
    pub n_rejected_raw: usize,
    /// Number of hypotheses rejected under Bonferroni.
    pub n_rejected_bonferroni: usize,
    /// Number of hypotheses rejected under Holm step-down.
    pub n_rejected_holm: usize,
    /// Number of hypotheses rejected under Benjamini-Hochberg.
    pub n_rejected_bh: usize,
    /// Number of hypotheses rejected under Benjamini-Hochberg-Yekutieli.
    pub n_rejected_bhy: usize,
    /// Implied $t$-statistic hurdles across procedures.
    pub hurdles: HurdleThresholds,
}

/// Harvey & Liu (2015) / HLZ haircut Sharpe ratio output.
#[derive(Debug, Clone, Copy)]
pub struct HaircutSharpeResult {
    /// Original annualized sample Sharpe ratio.
    pub raw_sharpe: f64,
    /// Implied sample $t$-statistic $\widehat{\text{SR}} \sqrt{T_{\text{yr}}}$.
    pub implied_t_stat: f64,
    /// Haircut Sharpe ratio under Bonferroni adjustment.
    pub haircut_bonferroni: f64,
    /// Haircut Sharpe ratio under Holm (rank `rank`) adjustment.
    pub haircut_holm: f64,
    /// Haircut Sharpe ratio under BH (rank `rank`) adjustment.
    pub haircut_bh: f64,
    /// Haircut Sharpe ratio under BHY (rank `rank`) adjustment.
    pub haircut_bhy: f64,
    /// Percentage haircut under BHY: $1 - \widehat{\text{SR}}_{\text{BHY}} / \widehat{\text{SR}}$.
    pub percent_haircut_bhy: f64,
}

/// Compute the exact harmonic constant $c(M) = \sum_{j=1}^M 1/j$ via reverse
/// Neumaier compensated summation (Euler-Maclaurin for $M > 10^7$).
pub fn harmonic_number(m: usize) -> Result<f64> {
    if m == 0 {
        return Err(FactorError::invalid_parameter(
            "m",
            "0",
            "harmonic constant c(M) requires M >= 1",
        ));
    }
    if m > 10_000_000 {
        const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;
        let mf = m as f64;
        let inv = 1.0 / mf;
        let inv2 = inv * inv;
        return Ok(mf.ln() + EULER_MASCHERONI + 0.5 * inv - inv2 / 12.0 + (inv2 * inv2) / 120.0);
    }
    // Sum from M down to 1 with Neumaier compensation to minimize rounding error.
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for j in (1..=m).rev() {
        let term = 1.0 / (j as f64);
        let t = sum + term;
        if sum.abs() >= term.abs() {
            comp += (sum - t) + term;
        } else {
            comp += (term - t) + sum;
        }
        sum = t;
    }
    Ok(sum + comp)
}

/// Convert a significance cutoff `p_cutoff` into the corresponding critical
/// $t$-statistic hurdle without precision loss in extreme tails.
fn critical_t_from_p(
    p_cutoff: f64,
    distribution: TestDistribution,
    two_sided: bool,
) -> Result<f64> {
    let q = if two_sided { 0.5 * p_cutoff } else { p_cutoff };
    if q >= 1.0 {
        return Ok(0.0);
    }
    if (q - 0.5).abs() <= 1e-16 || (two_sided && q >= 0.5) {
        return Ok(0.0);
    }
    if q > 0.5 {
        let lower_q = 1.0 - q;
        return match distribution {
            TestDistribution::StandardNormal => Ok(-normal_inv_upper_tail(lower_q)?),
            TestDistribution::StudentT { df } => Ok(-student_t_inv_upper_tail(lower_q, df)?),
        };
    }
    match distribution {
        TestDistribution::StandardNormal => normal_inv_upper_tail(q),
        TestDistribution::StudentT { df } => student_t_inv_upper_tail(q, df),
    }
}

/// Adjust raw $p$-values under Bonferroni, Holm, BH, or BHY, preserving input order.
pub fn adjust_p_values(
    raw_p_values: &[f64],
    method: MultipleTestingMethod,
    m_effective: Option<usize>,
) -> Result<Vec<f64>> {
    if raw_p_values.is_empty() {
        return Err(FactorError::insufficient_observations(
            1,
            0,
            "adjust_p_values",
        ));
    }
    for (idx, &p) in raw_p_values.iter().enumerate() {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(FactorError::invalid_parameter(
                format!("raw_p_values[{idx}]"),
                format!("{p}"),
                "p-values must be finite and lie in [0, 1]",
            ));
        }
    }
    let m = raw_p_values.len();
    let m_eff = m_effective.unwrap_or(m);
    if m_eff < m {
        return Err(FactorError::invalid_parameter(
            "m_effective",
            format!("{m_eff}"),
            format!("must be >= {m}"),
        ));
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        raw_p_values[a]
            .total_cmp(&raw_p_values[b])
            .then_with(|| a.cmp(&b))
    });

    let mut adj_sorted = vec![0.0_f64; m];
    let m_eff_f = m_eff as f64;

    match method {
        MultipleTestingMethod::Bonferroni => {
            for (rank0, &orig) in order.iter().enumerate() {
                adj_sorted[rank0] = (m_eff_f * raw_p_values[orig]).min(1.0);
            }
        }
        MultipleTestingMethod::Holm => {
            let mut running_max = 0.0_f64;
            for (rank0, &orig) in order.iter().enumerate() {
                let mult = (m_eff - rank0) as f64;
                running_max = running_max.max(mult * raw_p_values[orig]);
                adj_sorted[rank0] = running_max.min(1.0);
            }
        }
        MultipleTestingMethod::BenjaminiHochberg => {
            let mut running_min = 1.0_f64;
            for rank0 in (0..m).rev() {
                let rank1 = (rank0 + 1) as f64;
                let cand = (m_eff_f / rank1) * raw_p_values[order[rank0]];
                running_min = running_min.min(cand);
                adj_sorted[rank0] = running_min.min(1.0);
            }
        }
        MultipleTestingMethod::BenjaminiHochbergYekutieli => {
            let c_m = harmonic_number(m_eff)?;
            let scale = m_eff_f * c_m;
            let mut running_min = 1.0_f64;
            for rank0 in (0..m).rev() {
                let rank1 = (rank0 + 1) as f64;
                let cand = (scale / rank1) * raw_p_values[order[rank0]];
                running_min = running_min.min(cand);
                adj_sorted[rank0] = running_min.min(1.0);
            }
        }
    }

    let mut out = vec![0.0_f64; m];
    for (rank0, &orig) in order.iter().enumerate() {
        out[orig] = adj_sorted[rank0];
    }
    Ok(out)
}

/// Compute analytical $t$-statistic hurdles for $M$ tests at significance level $\alpha$.
pub fn compute_t_hurdles(
    m_tests: usize,
    alpha: f64,
    distribution: TestDistribution,
    two_sided: bool,
) -> Result<HurdleThresholds> {
    let cfg = MultipleTestingConfig {
        alpha,
        distribution,
        two_sided,
        total_tests_override: Some(m_tests),
    };
    let m_eff = cfg.validate(m_tests)?;
    let c_m = harmonic_number(m_eff)?;
    let m_f = m_eff as f64;
    let median_rank = m_eff.div_ceil(2) as f64;

    let bonferroni_p_cutoff = alpha / m_f;
    let single_test_t_hurdle = critical_t_from_p(alpha, distribution, two_sided)?;
    let bonferroni_t_hurdle = critical_t_from_p(bonferroni_p_cutoff, distribution, two_sided)?;
    let holm_min_t_hurdle = single_test_t_hurdle;
    let bh_first_t_hurdle = bonferroni_t_hurdle;
    let bhy_first_t_hurdle = critical_t_from_p(alpha / (m_f * c_m), distribution, two_sided)?;
    let bhy_median_t_hurdle =
        critical_t_from_p((median_rank * alpha) / (m_f * c_m), distribution, two_sided)?;
    let bhy_last_t_hurdle = critical_t_from_p(alpha / c_m, distribution, two_sided)?;

    Ok(HurdleThresholds {
        m_tests: m_eff,
        alpha,
        c_m,
        single_test_t_hurdle,
        bonferroni_p_cutoff,
        bonferroni_t_hurdle,
        holm_min_t_hurdle,
        bh_first_t_hurdle,
        bhy_first_t_hurdle,
        bhy_median_t_hurdle,
        bhy_last_t_hurdle,
        empirical_bhy_t_hurdle: bhy_first_t_hurdle,
    })
}

/// Evaluate an entire factor zoo under Bonferroni, Holm, BH, and BHY simultaneously.
pub fn evaluate_factor_zoo(
    hypotheses: &[FactorHypothesis],
    config: &MultipleTestingConfig,
) -> Result<MultipleTestingResult> {
    let m = hypotheses.len();
    let m_eff = config.validate(m)?;
    let c_m = harmonic_number(m_eff)?;

    let mut raw_ps = Vec::with_capacity(m);
    for (idx, h) in hypotheses.iter().enumerate() {
        if !h.t_stat.is_finite() {
            return Err(FactorError::non_finite(
                "evaluate_factor_zoo",
                0,
                idx,
                h.t_stat,
            ));
        }
        let dist = match h.df {
            Some(df) => {
                if !df.is_finite() || df <= 0.0 {
                    return Err(FactorError::invalid_parameter(
                        format!("hypotheses[{idx}].df"),
                        format!("{df}"),
                        "must be finite and strictly positive",
                    ));
                }
                TestDistribution::StudentT { df }
            }
            None => config.distribution,
        };

        let p = if config.two_sided {
            match dist {
                TestDistribution::StandardNormal => normal_two_sided_pvalue(h.t_stat)?,
                TestDistribution::StudentT { df } => student_t_two_sided_pvalue(h.t_stat, df)?,
            }
        } else {
            match dist {
                TestDistribution::StandardNormal => normal_upper_tail(h.t_stat),
                TestDistribution::StudentT { df } => student_t_upper_tail(h.t_stat, df),
            }
        };
        raw_ps.push(p);
    }

    // Sort ascending by raw p-value, breaking exact ties by descending |t| (or t), then original index.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        let p_cmp = raw_ps[a].total_cmp(&raw_ps[b]);
        if p_cmp != std::cmp::Ordering::Equal {
            return p_cmp;
        }
        let t_cmp = if config.two_sided {
            hypotheses[b]
                .t_stat
                .abs()
                .total_cmp(&hypotheses[a].t_stat.abs())
        } else {
            hypotheses[b].t_stat.total_cmp(&hypotheses[a].t_stat)
        };
        t_cmp.then_with(|| a.cmp(&b))
    });

    let m_eff_f = m_eff as f64;
    let mut p_bonf_sorted = vec![0.0_f64; m];
    let mut p_holm_sorted = vec![0.0_f64; m];
    let mut p_bh_sorted = vec![0.0_f64; m];
    let mut p_bhy_sorted = vec![0.0_f64; m];

    let mut run_max_holm = 0.0_f64;
    for (rank0, &orig) in order.iter().enumerate() {
        let p = raw_ps[orig];
        p_bonf_sorted[rank0] = (m_eff_f * p).min(1.0);
        run_max_holm = run_max_holm.max(((m_eff - rank0) as f64) * p);
        p_holm_sorted[rank0] = run_max_holm.min(1.0);
    }

    let mut run_min_bh = 1.0_f64;
    let mut run_min_bhy = 1.0_f64;
    let bhy_scale = m_eff_f * c_m;
    for rank0 in (0..m).rev() {
        let p = raw_ps[order[rank0]];
        let rank1 = (rank0 + 1) as f64;
        run_min_bh = run_min_bh.min((m_eff_f / rank1) * p);
        p_bh_sorted[rank0] = run_min_bh.min(1.0);
        run_min_bhy = run_min_bhy.min((bhy_scale / rank1) * p);
        p_bhy_sorted[rank0] = run_min_bhy.min(1.0);
    }

    let mut rank_of = vec![0usize; m];
    let mut p_bonf = vec![0.0_f64; m];
    let mut p_holm = vec![0.0_f64; m];
    let mut p_bh = vec![0.0_f64; m];
    let mut p_bhy = vec![0.0_f64; m];
    for (rank0, &orig) in order.iter().enumerate() {
        rank_of[orig] = rank0 + 1;
        p_bonf[orig] = p_bonf_sorted[rank0];
        p_holm[orig] = p_holm_sorted[rank0];
        p_bh[orig] = p_bh_sorted[rank0];
        p_bhy[orig] = p_bhy_sorted[rank0];
    }

    let mut tests = Vec::with_capacity(m);
    let mut n_rejected_raw = 0usize;
    let mut n_rejected_bonferroni = 0usize;
    let mut n_rejected_holm = 0usize;
    let mut n_rejected_bh = 0usize;
    let mut n_rejected_bhy = 0usize;
    let mut min_rejected_bhy_t: Option<f64> = None;

    for (idx, h) in hypotheses.iter().enumerate() {
        let abs_t = h.t_stat.abs();
        let r_raw = raw_ps[idx] <= config.alpha;
        let r_bonf = p_bonf[idx] <= config.alpha;
        let r_holm = p_holm[idx] <= config.alpha;
        let r_bh = p_bh[idx] <= config.alpha;
        let r_bhy = p_bhy[idx] <= config.alpha;

        if r_raw {
            n_rejected_raw += 1;
        }
        if r_bonf {
            n_rejected_bonferroni += 1;
        }
        if r_holm {
            n_rejected_holm += 1;
        }
        if r_bh {
            n_rejected_bh += 1;
        }
        if r_bhy {
            n_rejected_bhy += 1;
            let hurdle_val = if config.two_sided { abs_t } else { h.t_stat };
            min_rejected_bhy_t = Some(match min_rejected_bhy_t {
                Some(prev) => prev.min(hurdle_val),
                None => hurdle_val,
            });
        }

        tests.push(AdjustedFactorTest {
            name: h.name.clone(),
            original_index: idx,
            rank: rank_of[idx],
            t_stat: h.t_stat,
            abs_t_stat: abs_t,
            raw_p_value: raw_ps[idx],
            p_bonferroni: p_bonf[idx],
            p_holm: p_holm[idx],
            p_bh: p_bh[idx],
            p_bhy: p_bhy[idx],
            reject_bonferroni: r_bonf,
            reject_holm: r_holm,
            reject_bh: r_bh,
            reject_bhy: r_bhy,
        });
    }

    let mut hurdles =
        compute_t_hurdles(m_eff, config.alpha, config.distribution, config.two_sided)?;
    if let Some(emp_t) = min_rejected_bhy_t {
        hurdles.empirical_bhy_t_hurdle = emp_t;
    }

    Ok(MultipleTestingResult {
        config: *config,
        m_effective: m_eff,
        c_m,
        tests,
        n_rejected_raw,
        n_rejected_bonferroni,
        n_rejected_holm,
        n_rejected_bh,
        n_rejected_bhy,
        hurdles,
    })
}

/// Compute Harvey & Liu (2015) / HLZ multiple-testing haircut Sharpe ratios for
/// a strategy with annualized Sharpe `raw_sharpe` over `years` of data, ranked
/// `rank` ($1 \dots M$) out of `m_tests` strategies evaluated.
pub fn hlz_haircut_sharpe(
    raw_sharpe: f64,
    years: f64,
    m_tests: usize,
    rank: usize,
) -> Result<HaircutSharpeResult> {
    if !raw_sharpe.is_finite() || raw_sharpe < 0.0 {
        return Err(FactorError::invalid_parameter(
            "raw_sharpe",
            format!("{raw_sharpe}"),
            "must be finite and non-negative",
        ));
    }
    if !years.is_finite() || years <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "years",
            format!("{years}"),
            "must be finite and strictly positive",
        ));
    }
    if m_tests == 0 || rank == 0 || rank > m_tests {
        return Err(FactorError::invalid_parameter(
            "rank",
            format!("{rank}"),
            format!("must satisfy 1 <= rank <= m_tests ({m_tests})"),
        ));
    }

    let sqrt_years = years.sqrt();
    let implied_t_stat = raw_sharpe * sqrt_years;
    if raw_sharpe == 0.0 {
        return Ok(HaircutSharpeResult {
            raw_sharpe: 0.0,
            implied_t_stat: 0.0,
            haircut_bonferroni: 0.0,
            haircut_holm: 0.0,
            haircut_bh: 0.0,
            haircut_bhy: 0.0,
            percent_haircut_bhy: 0.0,
        });
    }

    let raw_p = normal_two_sided_pvalue(implied_t_stat)?;
    let c_m = harmonic_number(m_tests)?;
    let m_f = m_tests as f64;
    let r_f = rank as f64;

    let p_bonf = (m_f * raw_p).min(1.0);
    let p_holm = (((m_tests - rank + 1) as f64) * raw_p).min(1.0);
    let p_bh = ((m_f / r_f) * raw_p).min(1.0);
    let p_bhy = ((m_f * c_m / r_f) * raw_p).min(1.0);

    let to_sr = |p_adj: f64| -> Result<f64> {
        if p_adj >= 1.0 {
            Ok(0.0)
        } else if p_adj <= 0.0 {
            Ok(raw_sharpe)
        } else {
            let t_adj = normal_inv_upper_tail(0.5 * p_adj)?;
            Ok(t_adj / sqrt_years)
        }
    };

    let haircut_bonferroni = to_sr(p_bonf)?;
    let haircut_holm = to_sr(p_holm)?;
    let haircut_bh = to_sr(p_bh)?;
    let haircut_bhy = to_sr(p_bhy)?;
    let percent_haircut_bhy = (1.0 - haircut_bhy / raw_sharpe).clamp(0.0, 1.0);

    Ok(HaircutSharpeResult {
        raw_sharpe,
        implied_t_stat,
        haircut_bonferroni,
        haircut_holm,
        haircut_bh,
        haircut_bhy,
        percent_haircut_bhy,
    })
}

/// Output of Romano & Wolf (2005, Econometrica) / Westfall-Young correlation-preserving
/// sign-permutation step-down FWER multiple testing on an $M \times T$ factor return panel.
#[derive(Debug, Clone)]
pub struct RomanoWolfStepdownResult {
    /// Factor names in original input order (length $M$).
    pub factor_names: Vec<String>,
    /// Observed i.i.d. OLS $t$-statistics in original input order (length $M$).
    pub t_stats: Vec<f64>,
    /// Monotonic step-down permutation FWER-adjusted $p$-values in original input order (length $M$).
    pub p_romano_wolf: Vec<f64>,
    /// Rejection indicators at level $\alpha$ in original input order (length $M$).
    pub rejected: Vec<bool>,
    /// Total count of factors rejected at FWER level $\alpha$.
    pub n_rejected: usize,
    /// Empirical $(1 - \alpha)$ critical threshold of $\max_{1 \le j \le M} |t_j^{(b)}|$.
    pub single_step_max_t_hurdle: f64,
}

/// Run Romano & Wolf (2005) / Westfall-Young joint sign-permutation step-down FWER
/// inference on an $M \times T$ factor excess-return matrix `factor_returns`.
///
/// Multiplying each time period $t$'s cross-section $g_{\cdot, t} \in \mathbb{R}^M$
/// by a common Rademacher sign $\varepsilon_t^{(b)} \in \{-1, +1\}$ preserves exact
/// contemporaneous cross-factor correlation while imposing $H_{0,i}: \mathbb{E}[g_{i,t}] = 0$.
pub fn romano_wolf_stepdown_fwer(
    factor_returns: &Matrix,
    factor_names: Option<&[String]>,
    alpha: f64,
    n_permutations: usize,
    seed: u64,
    parallel: bool,
) -> Result<RomanoWolfStepdownResult> {
    let m = factor_returns.nrows();
    let t = factor_returns.ncols();
    if m == 0 {
        return Err(FactorError::insufficient_observations(
            1,
            0,
            "romano_wolf_stepdown_fwer (factors)",
        ));
    }
    if t < 3 {
        return Err(FactorError::insufficient_observations(
            3,
            t,
            "romano_wolf_stepdown_fwer (periods)",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(FactorError::invalid_parameter(
            "alpha",
            format!("{alpha}"),
            "must lie strictly in (0, 1)",
        ));
    }
    if n_permutations == 0 {
        return Err(FactorError::invalid_parameter(
            "n_permutations",
            "0",
            "must be at least 1",
        ));
    }
    if let Some(names) = factor_names {
        if names.len() != m {
            return Err(FactorError::dimension_mismatch(
                "romano_wolf_stepdown_fwer",
                format!("{m} factor names"),
                format!("{} names", names.len()),
            ));
        }
    }
    factor_returns.validate_finite("romano_wolf_stepdown_fwer")?;

    let g_slice = factor_returns.as_slice();
    let tf = t as f64;
    let sqrt_t = tf.sqrt();
    let tm1 = (t - 1) as f64;

    // Observed t-statistics and recentered factor rows (imposing H_{0,i}: E[g_{i,t}] = 0
    // per Romano & Wolf 2005 Algorithm 4.1, preserving exact cross-factor covariance and
    // eliminating variance cancellation under large nonzero means).
    let mut t_stats = Vec::with_capacity(m);
    let mut g_centered = vec![0.0_f64; m * t];
    let mut centered_ss = Vec::with_capacity(m);
    for i in 0..m {
        let row = &g_slice[i * t..(i + 1) * t];
        let mut w = WelfordStats::new();
        for &v in row {
            w.update(v)?;
        }
        let mean = w.mean()?;
        let var_u = w.variance_unbiased()?;
        let se = (var_u / tf).sqrt();
        let se_floor = (1e-14 * mean.abs()).max(1e-300);
        let t_val = if se > se_floor { mean / se } else { 0.0 };
        t_stats.push(t_val);

        let dst = &mut g_centered[i * t..(i + 1) * t];
        for (slot, &v) in dst.iter_mut().zip(row.iter()) {
            *slot = v - mean;
        }
        centered_ss.push(sum_sq_unrolled4(dst));
    }

    // Sort indices by descending |t_i| (ties broken by original index).
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        t_stats[b]
            .abs()
            .total_cmp(&t_stats[a].abs())
            .then_with(|| a.cmp(&b))
    });
    let abs_t_sorted: Vec<f64> = order.iter().map(|&idx| t_stats[idx].abs()).collect();

    // Reorder recentered rows in sorted order so backward max sweep in workers is contiguous.
    let mut g_sorted = vec![0.0_f64; m * t];
    let mut ss_sorted = Vec::with_capacity(m);
    for (rank0, &orig) in order.iter().enumerate() {
        g_sorted[rank0 * t..(rank0 + 1) * t].copy_from_slice(&g_centered[orig * t..(orig + 1) * t]);
        ss_sorted.push(centered_ss[orig]);
    }

    // Pre-generate deterministic jumped streams.
    let mut base_rng = Rng::seed_from_u64(seed);
    let mut streams: Vec<Rng> = (0..n_permutations).map(|_| base_rng.fork_jump()).collect();

    // Zero-allocation permutation kernel reusing per-worker `signs` and `perm_abs_t` buffers.
    let eval_perm_in_place = |rng: &mut Rng,
                              signs: &mut [f64],
                              perm_abs_t: &mut [f64],
                              exceed_acc: &mut [usize]|
     -> f64 {
        for s in signs.iter_mut() {
            *s = rng.next_rademacher();
        }
        for r in 0..m {
            let row = &g_sorted[r * t..(r + 1) * t];
            let s_val = dot_unrolled4(row, signs);
            let mean_b = s_val / tf;
            let ss_r = ss_sorted[r];
            let var_b = ((ss_r - tf * mean_b * mean_b) / tm1).max(0.0);
            let var_floor = (1e-28 * (ss_r / tm1)).max(1e-300);
            perm_abs_t[r] = if var_b > var_floor {
                (mean_b.abs() * sqrt_t) / var_b.sqrt()
            } else {
                0.0
            };
        }
        let mut running_max = 0.0_f64;
        for r in (0..m).rev() {
            if perm_abs_t[r] > running_max {
                running_max = perm_abs_t[r];
            }
            if running_max >= abs_t_sorted[r] {
                exceed_acc[r] += 1;
            }
        }
        running_max
    };

    let n_threads = if parallel && n_permutations >= 8 {
        worker_count().min(n_permutations)
    } else {
        1
    };

    let mut total_exceed = vec![0usize; m];
    let mut max_t_draws = Vec::with_capacity(n_permutations);

    if n_threads <= 1 {
        let mut signs = vec![0.0_f64; t];
        let mut perm_abs_t = vec![0.0_f64; m];
        for rng in &mut streams {
            let max_t = eval_perm_in_place(rng, &mut signs, &mut perm_abs_t, &mut total_exceed);
            max_t_draws.push(max_t);
        }
    } else {
        let chunk_size = n_permutations.div_ceil(n_threads);
        let mut worker_out: Vec<(Vec<usize>, Vec<f64>)> = streams
            .chunks(chunk_size)
            .map(|c| (vec![0usize; m], Vec::with_capacity(c.len())))
            .collect();
        thread::scope(|scope| {
            for (rng_chunk, out_slot) in streams.chunks_mut(chunk_size).zip(worker_out.iter_mut()) {
                scope.spawn(move || {
                    let mut signs = vec![0.0_f64; t];
                    let mut perm_abs_t = vec![0.0_f64; m];
                    for rng in rng_chunk {
                        let max_t =
                            eval_perm_in_place(rng, &mut signs, &mut perm_abs_t, &mut out_slot.0);
                        out_slot.1.push(max_t);
                    }
                });
            }
        });
        for (exc_vec, draws_vec) in worker_out {
            for (dst, &e) in total_exceed.iter_mut().zip(exc_vec.iter()) {
                *dst += e;
            }
            max_t_draws.extend(draws_vec);
        }
    }

    // Step-down monotonicity enforcement: p_RW[(r)] = max_{j <= r} p_raw[(j)].
    let denom = (n_permutations + 1) as f64;
    let mut p_rw_sorted = vec![0.0_f64; m];
    let mut run_max = 0.0_f64;
    for r in 0..m {
        let p_step = ((1 + total_exceed[r]) as f64) / denom;
        run_max = run_max.max(p_step);
        p_rw_sorted[r] = run_max.min(1.0);
    }

    max_t_draws.sort_by(|a, b| a.total_cmp(b));
    let q_idx = (((1.0 - alpha) * (n_permutations as f64)).ceil() as usize)
        .saturating_sub(1)
        .min(n_permutations - 1);
    let single_step_max_t_hurdle = max_t_draws[q_idx];

    let mut p_romano_wolf = vec![0.0_f64; m];
    for (rank0, &orig) in order.iter().enumerate() {
        p_romano_wolf[orig] = p_rw_sorted[rank0];
    }
    let rejected: Vec<bool> = p_romano_wolf.iter().map(|&p| p <= alpha).collect();
    let n_rejected = rejected.iter().filter(|&&r| r).count();
    let names = match factor_names {
        Some(n) => n.to_vec(),
        None => (1..=m).map(|i| format!("FACTOR_{i:03}")).collect(),
    };

    Ok(RomanoWolfStepdownResult {
        factor_names: names,
        t_stats,
        p_romano_wolf,
        rejected,
        n_rejected,
        single_step_max_t_hurdle,
    })
}
