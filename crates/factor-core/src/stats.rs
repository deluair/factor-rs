//! Special probability distributions, quantiles, and Newey-West HAC covariance
//! estimation in pure base Rust.
//!
//! All distribution tails and quantiles target $\le 10^{-13}$ relative accuracy
//! across the full IEEE-754 `f64` domain, supporting exact $10^{-8}$ parity for
//! Harvey-Liu-Zhu multiple testing, Giglio-Xiu 3-pass inference, and
//! Barillas-Shanken / GRS F-tests.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{FactorError, Result};
use crate::linalg::{Matrix, WelfordStats};

/// Kernel choice for heteroskedasticity and autocorrelation consistent (HAC)
/// long-run covariance estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HacKernel {
    /// Bartlett (Newey-West 1987) linear decay kernel guaranteeing PSD estimates.
    Bartlett,
    /// Parzen cubic kernel guaranteeing PSD estimates.
    Parzen,
}

/// Configuration for Newey-West HAC covariance estimation.
#[derive(Debug, Clone, Copy)]
pub struct HacConfig {
    /// Kernel function (default [`HacKernel::Bartlett`]).
    pub kernel: HacKernel,
    /// Lag truncation bandwidth $L$; `None` applies Newey-West (1994) rule
    /// $\lfloor 4 (T / 100)^{2/9} \rfloor$.
    pub max_lags: Option<usize>,
    /// Whether to apply small-sample degrees-of-freedom multiplier $T / (T - k)$.
    pub small_sample_dof: bool,
    /// Number of estimated parameters $k$ subtracted if `small_sample_dof = true`.
    pub dof_adjustment: usize,
}

impl Default for HacConfig {
    fn default() -> Self {
        Self {
            kernel: HacKernel::Bartlett,
            max_lags: None,
            small_sample_dof: false,
            dof_adjustment: 0,
        }
    }
}

/// Compute the default Newey-West (1994) automatic lag bandwidth
/// $\lfloor 4 (T / 100)^{2/9} \rfloor$.
pub fn newey_west_default_lags(t_obs: usize) -> usize {
    if t_obs <= 1 {
        return 0;
    }
    let raw = (4.0 * ((t_obs as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
    raw.min(t_obs - 1)
}

/// Estimate the Newey-West HAC long-run covariance matrix $\hat{\Omega}$ of a
/// $D \times T$ score / influence matrix $\Psi = [\psi_1, \dots, \psi_T]$.
pub fn newey_west_cov(psi: &Matrix, demean: bool, config: &HacConfig) -> Result<Matrix> {
    let d = psi.nrows();
    let t = psi.ncols();
    if d == 0 || t < 2 {
        return Err(FactorError::insufficient_observations(
            2,
            t,
            "newey_west_cov",
        ));
    }
    psi.validate_finite("newey_west_cov")?;

    if config.small_sample_dof && t <= config.dof_adjustment {
        return Err(FactorError::insufficient_observations(
            config.dof_adjustment + 1,
            t,
            "newey_west_cov (small_sample_dof)",
        ));
    }

    let mut work = psi.as_slice().to_vec();
    if demean {
        for r in 0..d {
            let mut w = WelfordStats::new();
            let row_off = r * t;
            for c in 0..t {
                w.update(work[row_off + c])?;
            }
            let mean = w.mean()?;
            for c in 0..t {
                work[row_off + c] -= mean;
            }
        }
    }

    let max_lags = config
        .max_lags
        .unwrap_or_else(|| newey_west_default_lags(t))
        .min(t - 1);

    let inv_t = 1.0 / (t as f64);
    let mut omega = vec![0.0_f64; d * d];

    // Lag 0: Gamma_0 = (1/T) sum_t psi_t psi_t'.
    for i in 0..d {
        let row_i = &work[i * t..(i + 1) * t];
        for j in i..d {
            let row_j = &work[j * t..(j + 1) * t];
            let val = crate::linalg::dot_unrolled4(row_i, row_j) * inv_t;
            omega[i * d + j] = val;
            omega[j * d + i] = val;
        }
    }

    // Lags 1..=max_lags: w(lag) * (Gamma_lag + Gamma_lag').
    for lag in 1..=max_lags {
        let u = (lag as f64) / ((max_lags + 1) as f64);
        let weight = match config.kernel {
            HacKernel::Bartlett => 1.0 - u,
            HacKernel::Parzen => {
                if u <= 0.5 {
                    1.0 - 6.0 * u * u + 6.0 * u * u * u
                } else {
                    let one_minus_u = 1.0 - u;
                    2.0 * one_minus_u * one_minus_u * one_minus_u
                }
            }
        };
        if weight == 0.0 {
            continue;
        }

        let span = t - lag;
        for i in 0..d {
            let row_i = &work[i * t..(i + 1) * t];
            for j in i..d {
                let row_j = &work[j * t..(j + 1) * t];
                let sum_ij = crate::linalg::dot_unrolled4(&row_i[lag..t], &row_j[..span]);
                let sum_ji = if i == j {
                    sum_ij
                } else {
                    crate::linalg::dot_unrolled4(&row_j[lag..t], &row_i[..span])
                };
                let contrib = weight * inv_t * (sum_ij + sum_ji);
                omega[i * d + j] += contrib;
                if i != j {
                    omega[j * d + i] += contrib;
                }
            }
        }
    }

    if config.small_sample_dof {
        let mult = (t as f64) / ((t - config.dof_adjustment) as f64);
        for v in &mut omega {
            *v *= mult;
        }
    }

    Matrix::from_vec(d, d, omega)
}

/// Fast univariate Newey-West HAC long-run variance for a 1D slice `series`
/// using a caller-supplied scratch slice `work` of length `series.len()` (zero allocations).
pub(crate) fn newey_west_var_1d_in_place(
    series: &[f64],
    demean: bool,
    config: &HacConfig,
    work: &mut [f64],
) -> Result<f64> {
    let t = series.len();
    if t < 2 {
        return Err(FactorError::insufficient_observations(
            2,
            t,
            "newey_west_var_1d_in_place",
        ));
    }
    if config.small_sample_dof && t <= config.dof_adjustment {
        return Err(FactorError::insufficient_observations(
            config.dof_adjustment + 1,
            t,
            "newey_west_var_1d_in_place (small_sample_dof)",
        ));
    }
    work[..t].copy_from_slice(series);
    if demean {
        let mut w = WelfordStats::new();
        for &v in &work[..t] {
            w.update(v)?;
        }
        let mean = w.mean()?;
        for v in &mut work[..t] {
            *v -= mean;
        }
    } else {
        for (idx, &v) in work[..t].iter().enumerate() {
            if !v.is_finite() {
                return Err(FactorError::non_finite(
                    "newey_west_var_1d_in_place",
                    0,
                    idx,
                    v,
                ));
            }
        }
    }

    let max_lags = config
        .max_lags
        .unwrap_or_else(|| newey_west_default_lags(t))
        .min(t - 1);
    let inv_t = 1.0 / (t as f64);
    let s = &work[..t];
    let mut omega = crate::linalg::sum_sq_unrolled4(s) * inv_t;

    for lag in 1..=max_lags {
        let u = (lag as f64) / ((max_lags + 1) as f64);
        let weight = match config.kernel {
            HacKernel::Bartlett => 1.0 - u,
            HacKernel::Parzen => {
                if u <= 0.5 {
                    1.0 - 6.0 * u * u + 6.0 * u * u * u
                } else {
                    let one_minus_u = 1.0 - u;
                    2.0 * one_minus_u * one_minus_u * one_minus_u
                }
            }
        };
        if weight != 0.0 {
            let gamma_l = crate::linalg::dot_unrolled4(&s[lag..t], &s[..t - lag]);
            omega += 2.0 * weight * inv_t * gamma_l;
        }
    }
    if config.small_sample_dof {
        omega *= (t as f64) / ((t - config.dof_adjustment) as f64);
    }
    Ok(omega)
}

/// Natural logarithm of the Gamma function $\ln \Gamma(z)$ for $z > 0$ using the
/// Lanczos approximation ($g = 7$, 9 coefficients) with reflection formula.
pub fn ln_gamma(z: f64) -> Result<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "z",
            format!("{z}"),
            "ln_gamma requires finite z > 0",
        ));
    }
    Ok(ln_gamma_unchecked(z))
}

fn ln_gamma_unchecked(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - ln_gamma_unchecked(1.0 - z);
    }
    let z1 = z - 1.0;
    let mut x = COEFFS[0];
    for (idx, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z1 + idx as f64);
    }
    let t = z1 + 7.5;
    0.5 * (2.0 * PI).ln() + (z1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower incomplete gamma $P(a, x)$ via series expansion ($x < a + 1$).
fn gamma_p_series(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 0..4000 {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * 1e-15 {
            break;
        }
    }
    let log_pref = -x + a * x.ln() - ln_gamma_unchecked(a);
    let log_val = log_pref + sum.ln();
    if log_val < -745.0 {
        0.0
    } else {
        log_val.exp().clamp(0.0, 1.0)
    }
}

/// Raw Modified Lentz continued fraction factor $h$ for $Q(a, x) = e^{-x} x^a \Gamma(a)^{-1} h$.
fn gamma_q_cf_raw(a: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = if b.abs() < FPMIN {
        1.0 / FPMIN
    } else {
        1.0 / b
    };
    let mut h = d;
    for i in 1..=4000 {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    h
}

/// Regularized upper incomplete gamma $Q(a, x)$ via Modified Lentz continued fraction ($x \ge a + 1$).
fn gamma_q_cf(a: f64, x: f64) -> f64 {
    let h = gamma_q_cf_raw(a, x);
    let log_pref = -x + a * x.ln() - ln_gamma_unchecked(a);
    let log_val = log_pref + h.ln();
    if log_val < -745.0 {
        0.0
    } else {
        log_val.exp().clamp(0.0, 1.0)
    }
}

/// Scaled complementary error function $\operatorname{erfcx}(u) = e^{u^2} \operatorname{erfc}(u)$
/// for $u \ge 0$, avoiding overflow of $e^{u^2}$ for arbitrarily large $u$.
fn erfcx_nonneg(u: f64) -> f64 {
    if u <= 0.0 {
        return 1.0;
    }
    if u < 1.5 {
        return (u * u).exp() * erfc_exact(u);
    }
    if u > 1e8 {
        let inv_u = 1.0 / u;
        return (inv_u / PI.sqrt()) * (1.0 - 0.5 * inv_u * inv_u);
    }
    u * gamma_q_cf_raw(0.5, u * u) / PI.sqrt()
}

/// Regularized upper incomplete gamma $Q(a, x)$ for $a > 0, x \ge 0$.
fn regularized_gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        (1.0 - gamma_p_series(a, x)).clamp(0.0, 1.0)
    } else {
        gamma_q_cf(a, x)
    }
}

/// Complementary error function $\operatorname{erfc}(x)$ for any finite $x \in \mathbb{R}$,
/// computed via exact incomplete gamma $Q(\frac{1}{2}, x^2)$ for full double precision.
pub(crate) fn erfc_exact(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x < 0.0 {
        return 2.0 - erfc_exact(-x);
    }
    let x2 = x * x;
    if x2 > 750.0 {
        return 0.0;
    }
    regularized_gamma_q(0.5, x2)
}

/// Modified Lentz continued fraction for regularized incomplete beta $I_x(a, b)$.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 4000;
    const EPS: f64 = 3e-15;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step.
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1]$, $a, b > 0$.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(FactorError::invalid_parameter(
            "x",
            format!("{x}"),
            "must lie in [0, 1]",
        ));
    }
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "a,b",
            format!("({a}, {b})"),
            "shape parameters must be finite and strictly positive",
        ));
    }
    Ok(reg_inc_beta_unchecked(x, a, b))
}

fn reg_inc_beta_xy(x: f64, y: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if y <= 0.0 {
        return 1.0;
    }
    let (ln_x, ln_y) = if x <= y {
        (x.ln(), (-x).ln_1p())
    } else {
        ((-y).ln_1p(), y.ln())
    };
    let ln_bt = ln_gamma_unchecked(a + b) - ln_gamma_unchecked(a) - ln_gamma_unchecked(b)
        + a * ln_x
        + b * ln_y;

    if x * (a + b + 2.0) < a + 1.0 {
        let cf = betacf(a, b, x);
        if cf <= 0.0 {
            return 0.0;
        }
        let log_val = ln_bt + (cf / a).ln();
        if log_val < -745.0 {
            0.0
        } else {
            log_val.exp().clamp(0.0, 1.0)
        }
    } else {
        let cf = betacf(b, a, y);
        if cf <= 0.0 {
            return 1.0;
        }
        let log_val = ln_bt + (cf / b).ln();
        let tail = if log_val < -745.0 { 0.0 } else { log_val.exp() };
        (1.0 - tail).clamp(0.0, 1.0)
    }
}

fn reg_inc_beta_unchecked(x: f64, a: f64, b: f64) -> f64 {
    reg_inc_beta_xy(x, 1.0 - x, a, b)
}

/// Standard normal cumulative distribution function $\Phi(z)$.
pub fn normal_cdf(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(FactorError::non_finite("normal_cdf", 0, 0, z));
    }
    Ok((0.5 * erfc_exact(-z * FRAC_1_SQRT_2)).clamp(0.0, 1.0))
}

/// Standard normal upper-tail survival probability $S(z) = 1 - \Phi(z)$.
pub(crate) fn normal_upper_tail(z: f64) -> f64 {
    (0.5 * erfc_exact(z * FRAC_1_SQRT_2)).clamp(0.0, 1.0)
}

/// Standard normal two-sided $p$-value $2(1 - \Phi(|z|)) = \operatorname{erfc}(|z| / \sqrt{2})$.
pub fn normal_two_sided_pvalue(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(FactorError::non_finite("normal_two_sided_pvalue", 0, 0, z));
    }
    Ok(erfc_exact(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0))
}

/// Standard normal quantile $z \ge 0$ solving $1 - \Phi(z) = q$ for $q \in (0, 0.5]$,
/// preserving full precision even when $q \ll 10^{-16}$.
pub(crate) fn normal_inv_upper_tail(q: f64) -> Result<f64> {
    if !q.is_finite() || q <= 0.0 || q > 0.5 {
        return Err(FactorError::invalid_parameter(
            "q",
            format!("{q}"),
            "upper-tail probability must satisfy 0 < q <= 0.5",
        ));
    }
    if (q - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }

    // Abramowitz & Stegun (26.2.23) initial guess (accurate to < 4.5e-4 on (0, 0.5]).
    let w = (-2.0 * q.ln()).sqrt();
    let mut z = w
        - (2.515_517 + 0.802_853 * w + 0.010_328 * w * w)
            / (1.0 + 1.432_788 * w + 0.189_269 * w * w + 0.001_308 * w * w * w);
    if z < 0.0 {
        z = 0.0;
    }

    let ln_q = q.ln();
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();

    // Halley refinement on g(z) = ln S(z) - ln q = 0.
    for _ in 0..8 {
        let s = normal_upper_tail(z);
        if s <= 0.0 {
            z *= 0.95;
            continue;
        }
        let g = s.ln() - ln_q;
        if g.abs() <= 1e-14 {
            break;
        }
        let ln_phi = -half_ln_2pi - 0.5 * z * z;
        let hazard = (ln_phi - s.ln()).exp();
        let denom = hazard + 0.5 * g * (hazard - z);
        let step = if denom.is_finite() && denom > 0.0 {
            g / denom
        } else {
            g / hazard
        };
        z = (z + step).max(0.0);
        if step.abs() <= 1e-14 * z.max(1.0) {
            break;
        }
    }
    Ok(z)
}

/// Standard normal quantile function $\Phi^{-1}(p)$ for $p \in (0, 1)$.
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(FactorError::invalid_parameter(
            "p",
            format!("{p}"),
            "probability must satisfy 0 < p < 1",
        ));
    }
    if p == 0.5 {
        return Ok(0.0);
    }
    if p < 0.5 {
        Ok(-normal_inv_upper_tail(p)?)
    } else {
        normal_inv_upper_tail(1.0 - p)
    }
}

/// Student-$t$ two-sided $p$-value $P(|T_\nu| \ge |t|)$ for $\nu > 0$.
pub fn student_t_two_sided_pvalue(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() {
        return Err(FactorError::non_finite(
            "student_t_two_sided_pvalue",
            0,
            0,
            t,
        ));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df",
            format!("{df}"),
            "degrees of freedom must be finite and strictly positive",
        ));
    }
    let t2 = t * t;
    if !t2.is_finite() {
        return Ok(0.0);
    }
    let denom = df + t2;
    let x = df / denom;
    let y = t2 / denom;
    Ok(reg_inc_beta_xy(x, y, 0.5 * df, 0.5))
}

/// Student-$t$ upper-tail probability $P(T_\nu \ge t)$ for $t \in \mathbb{R}, \nu > 0$.
pub(crate) fn student_t_upper_tail(t: f64, df: f64) -> f64 {
    let t2 = t * t;
    if !t2.is_finite() {
        return if t > 0.0 { 0.0 } else { 1.0 };
    }
    let denom = df + t2;
    let x = df / denom;
    let y = t2 / denom;
    if t <= 0.0 {
        (1.0 - 0.5 * reg_inc_beta_xy(x, y, 0.5 * df, 0.5)).clamp(0.5, 1.0)
    } else {
        (0.5 * reg_inc_beta_xy(x, y, 0.5 * df, 0.5)).clamp(0.0, 0.5)
    }
}

/// Student-$t$ upper-tail quantile $t \ge 0$ solving $P(T_\nu \ge t) = q$ for
/// $q \in (0, 0.5]$ and $\nu > 0$, without precision loss when $q \ll 10^{-16}$.
pub(crate) fn student_t_inv_upper_tail(q: f64, df: f64) -> Result<f64> {
    if !q.is_finite() || q <= 0.0 || q > 0.5 {
        return Err(FactorError::invalid_parameter(
            "q",
            format!("{q}"),
            "upper-tail probability must satisfy 0 < q <= 0.5",
        ));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df",
            format!("{df}"),
            "degrees of freedom must be finite and strictly positive",
        ));
    }
    if (q - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }
    if (df - 1.0).abs() <= 1e-14 {
        return Ok(1.0 / (PI * q).tan());
    }
    if (df - 2.0).abs() <= 1e-14 {
        return Ok((2.0_f64.sqrt() * (1.0 - 2.0 * q)) / (2.0 * (q * (1.0 - q)).sqrt()));
    }

    let z = normal_inv_upper_tail(q)?;
    let mut t = if df >= 2.0 {
        let z2 = z * z;
        let z3 = z2 * z;
        let z5 = z3 * z2;
        let z7 = z5 * z2;
        let g1 = (z3 + z) / (4.0 * df);
        let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df);
        let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * df * df * df);
        (z + g1 + g2 + g3).max(z)
    } else {
        // Tail asymptotic for small df: S(t) ~ C / (df * t^df).
        let log_c = ln_gamma_unchecked(0.5 * (df + 1.0))
            - ln_gamma_unchecked(0.5 * df)
            - 0.5 * (df * PI).ln()
            + 0.5 * df * df.ln();
        ((log_c - (df * q).ln()) / df).exp().max(z)
    };
    if !t.is_finite() || t <= 0.0 {
        t = z.max(1.0);
    }

    // Establish guaranteed bracket [lo, hi] where S(lo) >= q >= S(hi).
    let mut lo = 0.0_f64;
    let mut hi = t.max(1.0);
    while student_t_upper_tail(hi, df) > q && hi < 1e150 {
        lo = hi;
        hi *= 2.0;
    }
    if student_t_upper_tail(t, df) < q {
        hi = t;
    } else {
        lo = t;
    }

    let ln_q = q.ln();
    let log_pdf_const =
        ln_gamma_unchecked(0.5 * (df + 1.0)) - ln_gamma_unchecked(0.5 * df) - 0.5 * (df * PI).ln();

    // Safeguarded log-scale Newton-Raphson.
    for _ in 0..80 {
        let s = student_t_upper_tail(t, df);
        if s > q {
            lo = lo.max(t);
        } else if s < q {
            hi = hi.min(t);
        } else {
            return Ok(t);
        }

        if (hi - lo) <= 1e-14 * t.max(1.0) {
            return Ok(0.5 * (lo + hi));
        }

        let next_t = if s > 0.0 {
            let g = s.ln() - ln_q;
            if g.abs() <= 1e-14 {
                return Ok(t);
            }
            let ratio_sq = (t / df.sqrt()) * (t / df.sqrt());
            let ln_term = if ratio_sq.is_finite() {
                ratio_sq.ln_1p()
            } else {
                2.0 * t.abs().ln() - df.ln()
            };
            let ln_pdf = log_pdf_const - 0.5 * (df + 1.0) * ln_term;
            let hazard = (ln_pdf - s.ln()).exp();
            if hazard.is_finite() && hazard > 0.0 {
                let cand = t + g / hazard;
                if cand > lo && cand < hi {
                    cand
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };

        if (next_t - t).abs() <= 1e-14 * next_t.max(1.0) {
            return Ok(next_t);
        }
        t = next_t;
    }

    Ok(0.5 * (lo + hi))
}

/// Student-$t$ quantile $F_\nu^{-1}(p)$ for $p \in (0, 1)$ and $\nu > 0$.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(FactorError::invalid_parameter(
            "p",
            format!("{p}"),
            "probability must satisfy 0 < p < 1",
        ));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df",
            format!("{df}"),
            "degrees of freedom must be finite and strictly positive",
        ));
    }
    if p == 0.5 {
        return Ok(0.0);
    }
    if p < 0.5 {
        Ok(-student_t_inv_upper_tail(p, df)?)
    } else {
        student_t_inv_upper_tail(1.0 - p, df)
    }
}

/// Upper-tail $p$-value $P(F_{d_1, d_2} \ge f)$ for $f \ge 0$, $d_1, d_2 > 0$.
pub fn f_dist_upper_tail(f_stat: f64, df1: f64, df2: f64) -> Result<f64> {
    if !f_stat.is_finite() || f_stat < 0.0 {
        return Err(FactorError::invalid_parameter(
            "f_stat",
            format!("{f_stat}"),
            "F statistic must be finite and non-negative",
        ));
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df1,df2",
            format!("({df1}, {df2})"),
            "F degrees of freedom must be finite and strictly positive",
        ));
    }
    if f_stat == 0.0 {
        return Ok(1.0);
    }
    let d1f = df1 * f_stat;
    if !d1f.is_finite() {
        return Ok(0.0);
    }
    let denom = d1f + df2;
    if !denom.is_finite() {
        let u = (df1 / denom) * f_stat;
        let v = df2 / denom;
        return Ok(reg_inc_beta_xy(v, u, 0.5 * df2, 0.5 * df1));
    }
    let u = d1f / denom;
    let v = df2 / denom;
    Ok(reg_inc_beta_xy(v, u, 0.5 * df2, 0.5 * df1))
}

/// Upper-tail $p$-value $P(\chi^2_\nu \ge x)$ for $x \ge 0$, $\nu > 0$.
pub fn chi2_upper_tail(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || x < 0.0 {
        return Err(FactorError::invalid_parameter(
            "x",
            format!("{x}"),
            "chi-squared statistic must be finite and non-negative",
        ));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df",
            format!("{df}"),
            "chi-squared degrees of freedom must be finite and strictly positive",
        ));
    }
    Ok(regularized_gamma_q(0.5 * df, 0.5 * x))
}

/// Natural logarithm of the Euler Beta function $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a+b)$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "a,b",
            format!("({a}, {b})"),
            "Beta parameters must be finite and strictly positive",
        ));
    }
    Ok(ln_gamma_unchecked(a) + ln_gamma_unchecked(b) - ln_gamma_unchecked(a + b))
}

/// Euler Beta function $B(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a+b)}$ for $a, b > 0$.
pub fn beta_fn(a: f64, b: f64) -> Result<f64> {
    Ok(ln_beta(a, b)?.exp())
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1}e^{-t}\,dt$.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "a",
            format!("{a}"),
            "shape parameter a must be finite and strictly positive",
        ));
    }
    if !x.is_finite() || x < 0.0 {
        return Err(FactorError::invalid_parameter(
            "x",
            format!("{x}"),
            "argument x must be finite and non-negative",
        ));
    }
    Ok(reg_gamma_p_unchecked(a, x))
}

fn reg_gamma_p_unchecked(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        (1.0 - gamma_q_cf(a, x)).clamp(0.0, 1.0)
    }
}

/// Student-$t$ cumulative distribution function $P(T_\nu \le t)$ for $\nu > 0$.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() {
        return Err(FactorError::non_finite("student_t_cdf", 0, 0, t));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df",
            format!("{df}"),
            "degrees of freedom must be finite and strictly positive",
        ));
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let t2 = t * t;
    if !t2.is_finite() {
        return Ok(if t > 0.0 { 1.0 } else { 0.0 });
    }
    let denom = df + t2;
    let x = df / denom;
    let y = t2 / denom;
    if t < 0.0 {
        if t2 >= df {
            Ok((0.5 * reg_inc_beta_xy(x, y, 0.5 * df, 0.5)).clamp(0.0, 0.5))
        } else {
            Ok((0.5 - 0.5 * reg_inc_beta_xy(y, x, 0.5, 0.5 * df)).clamp(0.0, 0.5))
        }
    } else if t2 <= df {
        Ok((0.5 + 0.5 * reg_inc_beta_xy(y, x, 0.5, 0.5 * df)).clamp(0.5, 1.0))
    } else {
        Ok((1.0 - 0.5 * reg_inc_beta_xy(x, y, 0.5 * df, 0.5)).clamp(0.5, 1.0))
    }
}

/// Chi-squared cumulative distribution function $P(\chi^2_\nu \le x)$ for $x \ge 0, \nu > 0$.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || x < 0.0 {
        return Err(FactorError::invalid_parameter(
            "x",
            format!("{x}"),
            "chi-squared argument must be finite and non-negative",
        ));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df",
            format!("{df}"),
            "chi-squared degrees of freedom must be finite and strictly positive",
        ));
    }
    Ok(reg_gamma_p_unchecked(0.5 * df, 0.5 * x))
}

/// Chi-squared quantile function $F_{\chi^2_\nu}^{-1}(p)$ for $p \in (0, 1), \nu > 0$.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(FactorError::invalid_parameter(
            "p",
            format!("{p}"),
            "probability must satisfy 0 < p < 1",
        ));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df",
            format!("{df}"),
            "chi-squared degrees of freedom must be finite and strictly positive",
        ));
    }
    if (df - 2.0).abs() <= 1e-14 {
        return Ok(-2.0 * (-p).ln_1p());
    }

    let a = 0.5 * df;
    let lg_a = ln_gamma_unchecked(a);

    // Initial guess y0 for Gamma(a, 1) quantile (where chi2 = 2 * y).
    let z = normal_inv_cdf(p)?;
    let h = 1.0 / (9.0 * a);
    let w = 1.0 - h + z * h.sqrt();
    let mut y = if p < 1e-3 && a < 2.0 {
        ((p * a).ln() + lg_a).div_euclid_or_div(a).exp().max(1e-300)
    } else if w > 0.15 {
        a * w * w * w
    } else if p > 0.5 {
        let q = 1.0 - p;
        (a - q.ln()).max(0.5)
    } else {
        (((p * a).ln() + lg_a) / a).exp().max(1e-300)
    };
    if !y.is_finite() || y <= 0.0 {
        y = a.max(0.5);
    }

    // Solve in lower tail (ln P(a, y) = ln p) when p <= 0.5, or upper tail (ln Q(a, y) = ln(1-p)) when p > 0.5.
    if p <= 0.5 {
        let mut lo = 0.0_f64;
        let mut hi = y.max(1.0);
        while reg_gamma_p_unchecked(a, hi) < p && hi < 1e150 {
            lo = hi;
            hi *= 2.0;
        }
        if reg_gamma_p_unchecked(a, y) < p {
            lo = lo.max(y);
        } else {
            hi = hi.min(y);
        }
        let ln_p = p.ln();
        for _ in 0..80 {
            let cdf = reg_gamma_p_unchecked(a, y);
            if cdf < p {
                lo = lo.max(y);
            } else if cdf > p {
                hi = hi.min(y);
            } else {
                return Ok(2.0 * y);
            }
            if (hi - lo) <= 1e-14 * y.max(1e-100) {
                return Ok(lo + hi);
            }
            let next_y = if cdf > 0.0 {
                let g = cdf.ln() - ln_p;
                if g.abs() <= 1e-14 {
                    return Ok(2.0 * y);
                }
                let ln_pdf = (a - 1.0) * y.ln() - y - lg_a;
                let ratio = (ln_pdf - cdf.ln()).exp();
                if ratio.is_finite() && ratio > 0.0 {
                    let cand = y - g / ratio;
                    if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    }
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            };
            if (next_y - y).abs() <= 1e-14 * next_y.max(1e-100) {
                return Ok(2.0 * next_y);
            }
            y = next_y;
        }
        Ok(lo + hi)
    } else {
        let q = 1.0 - p;
        let mut lo = 0.0_f64;
        let mut hi = y.max(a + 1.0);
        while regularized_gamma_q(a, hi) > q && hi < 1e150 {
            lo = hi;
            hi *= 2.0;
        }
        if regularized_gamma_q(a, y) > q {
            lo = lo.max(y);
        } else {
            hi = hi.min(y);
        }
        let ln_q = q.ln();
        for _ in 0..80 {
            let surv = regularized_gamma_q(a, y);
            if surv > q {
                lo = lo.max(y);
            } else if surv < q {
                hi = hi.min(y);
            } else {
                return Ok(2.0 * y);
            }
            if (hi - lo) <= 1e-14 * y.max(1.0) {
                return Ok(lo + hi);
            }
            let next_y = if surv > 0.0 {
                let g = surv.ln() - ln_q;
                if g.abs() <= 1e-14 {
                    return Ok(2.0 * y);
                }
                let ln_pdf = (a - 1.0) * y.ln() - y - lg_a;
                let hazard = (ln_pdf - surv.ln()).exp();
                if hazard.is_finite() && hazard > 0.0 {
                    let cand = y + g / hazard;
                    if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    }
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            };
            if (next_y - y).abs() <= 1e-14 * next_y.max(1.0) {
                return Ok(2.0 * next_y);
            }
            y = next_y;
        }
        Ok(lo + hi)
    }
}

trait FloatDivHelper {
    fn div_euclid_or_div(self, rhs: f64) -> f64;
}

impl FloatDivHelper for f64 {
    #[inline]
    fn div_euclid_or_div(self, rhs: f64) -> f64 {
        self / rhs
    }
}

/// $F$-distribution cumulative distribution function $P(F_{d_1, d_2} \le f)$ for $f \ge 0, d_1, d_2 > 0$.
pub fn f_dist_cdf(f_stat: f64, df1: f64, df2: f64) -> Result<f64> {
    if !f_stat.is_finite() || f_stat < 0.0 {
        return Err(FactorError::invalid_parameter(
            "f_stat",
            format!("{f_stat}"),
            "F statistic must be finite and non-negative",
        ));
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df1,df2",
            format!("({df1}, {df2})"),
            "F degrees of freedom must be finite and strictly positive",
        ));
    }
    if f_stat == 0.0 {
        return Ok(0.0);
    }
    let d1f = df1 * f_stat;
    if !d1f.is_finite() {
        return Ok(1.0);
    }
    let denom = d1f + df2;
    let u = d1f / denom;
    let v = df2 / denom;
    Ok(reg_inc_beta_xy(u, v, 0.5 * df1, 0.5 * df2))
}

/// Invert $I_u(a, b) = p$ for $p \in (0, 0.5]$, returning $u \in (0, 1)$ with full relative precision.
fn inv_reg_inc_beta_lower(p: f64, a: f64, b: f64) -> f64 {
    let ln_b = ln_gamma_unchecked(a) + ln_gamma_unchecked(b) - ln_gamma_unchecked(a + b);
    // Asymptotic small-p guess I_u(a,b) ~ u^a / (a B(a,b)), blended with mean a/(a+b).
    let mut u = (((p * a).ln() + ln_b) / a)
        .exp()
        .clamp(1e-300, 0.999_999_999);
    if p > 0.05 {
        let mean = a / (a + b);
        u = u.clamp(1e-12, 0.95);
        if (p - 0.5).abs() < 0.2 {
            u = mean.clamp(1e-6, 1.0 - 1e-6);
        }
    }

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    if reg_inc_beta_unchecked(u, a, b) < p {
        lo = u;
    } else {
        hi = u;
    }

    let ln_p = p.ln();
    for _ in 0..90 {
        let val = reg_inc_beta_unchecked(u, a, b);
        if val < p {
            lo = lo.max(u);
        } else if val > p {
            hi = hi.min(u);
        } else {
            return u;
        }
        if (hi - lo) <= 1e-15 * u.max(1e-100) {
            return 0.5 * (lo + hi);
        }
        let next_u = if val > 0.0 && u > 0.0 && u < 1.0 {
            let g = val.ln() - ln_p;
            if g.abs() <= 1e-14 {
                return u;
            }
            let ln_pdf = (a - 1.0) * u.ln() + (b - 1.0) * (-u).ln_1p() - ln_b;
            let ratio = (ln_pdf - val.ln()).exp();
            if ratio.is_finite() && ratio > 0.0 {
                let cand = u - g / ratio;
                if cand > lo && cand < hi {
                    cand
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next_u - u).abs() <= 1e-15 * next_u.max(1e-100) {
            return next_u;
        }
        u = next_u;
    }
    0.5 * (lo + hi)
}

/// $F$-distribution quantile function $F_{d_1, d_2}^{-1}(p)$ for $p \in (0, 1), d_1, d_2 > 0$.
pub fn f_dist_inv_cdf(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(FactorError::invalid_parameter(
            "p",
            format!("{p}"),
            "probability must satisfy 0 < p < 1",
        ));
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(FactorError::invalid_parameter(
            "df1,df2",
            format!("({df1}, {df2})"),
            "F degrees of freedom must be finite and strictly positive",
        ));
    }
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    if p <= 0.5 {
        let u = inv_reg_inc_beta_lower(p, a, b);
        Ok((df2 / df1) * (u / (1.0 - u)))
    } else {
        // Solve I_v(b, a) = 1 - p so v = 1 - u avoids 1 - u cancellation near p -> 1.
        let v = inv_reg_inc_beta_lower(1.0 - p, b, a);
        Ok((df2 / df1) * ((1.0 - v) / v))
    }
}

/// Standard bivariate normal cumulative distribution function
/// $\Phi_2(x, y; \rho) = P(X \le x, Y \le y)$ for correlation $\rho \in [-1, 1]$,
/// evaluated to $\le 10^{-13}$ precision via Genz (2004) 20-point Gauss-Legendre quadrature.
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(FactorError::non_finite("bivariate_normal_cdf::x", 0, 0, x));
    }
    if !y.is_finite() {
        return Err(FactorError::non_finite("bivariate_normal_cdf::y", 0, 0, y));
    }
    if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(FactorError::invalid_parameter(
            "rho",
            format!("{rho}"),
            "correlation rho must lie in [-1, 1]",
        ));
    }
    Ok(bvn_cdf_unchecked(x, y, rho))
}

fn bvn_cdf_unchecked(x: f64, y: f64, rho: f64) -> f64 {
    // 10 positive nodes/weights of the symmetric 20-point Gauss-Legendre rule on [-1, 1].
    const GL_X: [f64; 10] = [
        0.076_526_521_133_497_33,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_5,
        0.510_867_001_950_827_1,
        0.636_053_680_726_515,
        0.746_331_906_460_150_8,
        0.839_116_971_822_218_8,
        0.912_234_428_251_326,
        0.963_971_927_277_913_8,
        0.993_128_599_185_094_9,
    ];
    const GL_W: [f64; 10] = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_75,
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_07,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_118,
    ];

    let phi_x = (0.5 * erfc_exact(-x * FRAC_1_SQRT_2)).clamp(0.0, 1.0);
    let phi_y = (0.5 * erfc_exact(-y * FRAC_1_SQRT_2)).clamp(0.0, 1.0);

    if rho == 0.0 {
        return (phi_x * phi_y).clamp(0.0, 1.0);
    }
    if rho >= 1.0 {
        return phi_x.min(phi_y);
    }
    if rho <= -1.0 {
        return (phi_x - (0.5 * erfc_exact(y * FRAC_1_SQRT_2))).max(0.0);
    }

    if rho.abs() < 0.925 {
        let half_asin = 0.5 * rho.asin();
        let hs = 0.5 * (x * x + y * y);
        let xy = x * y;
        let mut acc = 0.0;
        for (&gx, &gw) in GL_X.iter().zip(GL_W.iter()) {
            for &sgn in &[-1.0_f64, 1.0_f64] {
                let theta = half_asin * (1.0 + sgn * gx);
                let sin_t = theta.sin();
                let cos2 = (1.0 - sin_t * sin_t).max(1e-30);
                acc += gw * ((xy * sin_t - hs) / cos2).exp();
            }
        }
        let integral = half_asin * acc / (2.0 * PI);
        return (phi_x * phi_y + integral).clamp(0.0, 1.0);
    }

    // For |rho| >= 0.925, reduce negative rho via Phi_2(x, y; rho) = Phi(x) - Phi_2(x, -y; -rho).
    if rho < 0.0 {
        return (phi_x - bvn_cdf_unchecked(x, -y, -rho)).clamp(0.0, 1.0);
    }

    // Genz (2004) high-correlation transform for rho in [0.925, 1) using combined
    // non-positive exponents so exp() never overflows even when x*y << -1400.
    let a = ((1.0 - rho) * (1.0 + rho)).max(0.0).sqrt();
    if a == 0.0 {
        return phi_x.min(phi_y);
    }
    let b = (x - y).abs();
    let b2_half = 0.5 * b * b;
    let xy = x * y;

    // Analytic leading term:
    // (1 / 2pi) * exp(-b^2/(2 a^2) - xy/2) * [a - sqrt(pi/2) * b * erfcx(b / (sqrt(2) * a))].
    let u_lead = b / (2.0_f64.sqrt() * a);
    let exp_lead_arg = -(u_lead * u_lead) - 0.5 * xy;
    let leading = if exp_lead_arg < -745.0 {
        0.0
    } else if b == 0.0 {
        a * exp_lead_arg.exp() / (2.0 * PI)
    } else {
        let bracket = (a - (0.5 * PI).sqrt() * b * erfcx_nonneg(u_lead)).max(0.0);
        exp_lead_arg.exp() * bracket / (2.0 * PI)
    };

    // Smooth remainder integral on s in [0, a]:
    // (1 / 2pi) int_0^a [ exp(-b^2/(2s^2) - xy/(1+sqrt(1-s^2))) / sqrt(1-s^2)
    //                   - exp(-b^2/(2s^2) - xy/2) ] ds.
    let half_a = 0.5 * a;
    let mut rem_acc = 0.0;
    for (&gx, &gw) in GL_X.iter().zip(GL_W.iter()) {
        for &sgn in &[-1.0_f64, 1.0_f64] {
            let s = half_a * (1.0 + sgn * gx);
            if s <= 0.0 {
                continue;
            }
            let root = (1.0 - s * s).max(1e-30).sqrt();
            let base = if b == 0.0 { 0.0 } else { -b2_half / (s * s) };
            let e1 = base - xy / (1.0 + root);
            let e2 = base - 0.5 * xy;
            let t1 = if e1 < -745.0 { 0.0 } else { e1.exp() / root };
            let t2 = if e2 < -745.0 { 0.0 } else { e2.exp() };
            rem_acc += gw * (t1 - t2);
        }
    }
    let remainder = half_a * rem_acc / (2.0 * PI);
    (phi_x.min(phi_y) - leading - remainder).clamp(0.0, 1.0)
}
