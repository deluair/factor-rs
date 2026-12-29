//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Power Study.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! 1. **Part 1 — Monte Carlo Finite-Sample Size, Power, Bias, RMSE & 95% CI Coverage**:
//!    - Study 1A: Giglio & Xiu (2021) 3-Pass vs. naive single-factor 2-pass Fama-MacBeth,
//!      plus Bai-Ng `IC_p2` and Ahn-Horenstein `ER` factor-count recovery.
//!    - Study 1B: Barillas & Shanken (2017) / GRS (1989) squared Sharpe bias/RMSE,
//!      exact `F`-test vs. Wald `chi2` vs. GMM-HAC Wald size and power.
//!    - Study 1C: Harvey, Liu & Zhu (2016) factor-zoo multiple testing (FWER, FDR, power).
//!    - Study 1D: Kelly, Pruitt & Su (2019) IPCA loading subspace recovery and
//!      wild residual bootstrap size/power for `H_0: Gamma_alpha = 0`.
//! 2. **Part 2 — Worked Empirical-Style Research / Policy Exercise**:
//!    Calibrated synthetic equity panel (explicitly *not* CRSP/Compustat):
//!    *"Does Climate Transition Risk Carry an Independent Equity Risk Premium?"*
//!    plus an optional pure-real NY Fed ACM Treasury term-premia validation block
//!    when `benchmarks/data/real_acm_term_premia.csv` is present locally.
//! 3. **Part 3 — Publication-Ready LaTeX Tables** (`booktabs` + `threeparttable`)
//!    generated directly from the live computed estimates above.
//!
//! Zero external crates; `#![forbid(unsafe_code)]`; zero `unwrap()` / `expect()`.

#![forbid(unsafe_code)]

use std::path::Path;
use std::thread;
use std::time::Instant;

use factor_core::io::{read_csv_file, CsvConfig};
use factor_core::linalg::{available_parallelism_count, matmul, symmetric_eigen};
use factor_core::{
    asymptotic_pca, barillas_shanken_hac_spanning_test, barillas_shanken_non_nested_test,
    barillas_shanken_spanning_test, evaluate_factor_zoo, fit_ipca, giglio_xiu_three_pass,
    hlz_haircut_sharpe, pca_factor_premia_inference, romano_wolf_stepdown_fwer,
    select_factor_count, simulate_benchmark_panel, simulate_factor_zoo, squared_sharpe,
    test_ipca_alpha, test_ipca_characteristic, three_pass_sensitivity_grid, BenchmarkDgpConfig,
    DemeanMode, EigenConfig, EigenSolverMethod, EquityPanel, FactorError, FactorHypothesis,
    FactorZooDgpConfig, HacConfig, IpcaBootstrapConfig, IpcaConfig, Matrix, MultipleTestingConfig,
    PcaConfig, Result, Rng, SharpeTestConfig, ThreePassConfig, WildBootstrapDist,
};

const Z_95: f64 = 1.959_963_984_540_054;
const ALPHA_LEVEL: f64 = 0.05;

/// Slice contiguous rows `start..end` from a row-major `Matrix`.
fn slice_rows(m: &Matrix, start: usize, end: usize) -> Result<Matrix> {
    let rows = m.nrows();
    let cols = m.ncols();
    if start >= end || end > rows {
        return Err(FactorError::invalid_parameter(
            "slice_rows",
            format!("{start}..{end}"),
            format!("must satisfy 0 <= start < end <= {rows}"),
        ));
    }
    let slice = &m.as_slice()[start * cols..end * cols];
    Matrix::from_vec(end - start, cols, slice.to_vec())
}

/// Concatenate two matrices vertically (must have identical column count).
fn vstack(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.ncols() != b.ncols() {
        return Err(FactorError::dimension_mismatch(
            "vstack",
            format!("{} columns", a.ncols()),
            format!("{} columns", b.ncols()),
        ));
    }
    let mut data = Vec::with_capacity(a.as_slice().len() + b.as_slice().len());
    data.extend_from_slice(a.as_slice());
    data.extend_from_slice(b.as_slice());
    Matrix::from_vec(a.nrows() + b.nrows(), a.ncols(), data)
}

/// Frobenius distance between orthonormal projection matrices `P(A) = A A'` and `P(B) = B B'`.
fn projection_frobenius_error(a: &Matrix, b: &Matrix) -> Result<f64> {
    let l = a.nrows();
    let k = a.ncols();
    if b.nrows() != l || b.ncols() != k {
        return Err(FactorError::dimension_mismatch(
            "projection_frobenius_error",
            format!("{l}x{k}"),
            format!("{}x{}", b.nrows(), b.ncols()),
        ));
    }
    let as_ = a.as_slice();
    let bs_ = b.as_slice();
    let mut sq = 0.0;
    for r in 0..l {
        for c in 0..l {
            let mut pa = 0.0;
            let mut pb = 0.0;
            for j in 0..k {
                pa += as_[r * k + j] * as_[c * k + j];
                pb += bs_[r * k + j] * bs_[c * k + j];
            }
            let diff = pa - pb;
            sq += diff * diff;
        }
    }
    Ok(sq.sqrt())
}

/// Parallel map helper over `0..n_items` using `std::thread::scope` and
/// deterministically jumped `Xoshiro256**` child streams (one per replication).
fn parallel_mc<T, F>(n_items: usize, seed: u64, n_threads: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, &mut Rng) -> Result<T> + Sync,
{
    let workers = n_threads.max(1).min(n_items.max(1));
    let mut base_rng = Rng::seed_from_u64(seed);
    let mut item_rngs = Vec::with_capacity(n_items);
    for _ in 0..n_items {
        item_rngs.push(base_rng.fork_jump());
    }

    if workers == 1 {
        let mut out = Vec::with_capacity(n_items);
        for (idx, rng) in item_rngs.iter_mut().enumerate() {
            out.push(f(idx, rng)?);
        }
        return Ok(out);
    }

    let chunk_size = n_items.div_ceil(workers);
    let mut slots: Vec<Option<Result<T>>> = (0..n_items).map(|_| None).collect();
    let mut rng_chunks: Vec<&mut [Rng]> = item_rngs.chunks_mut(chunk_size).collect();
    let mut slot_chunks: Vec<&mut [Option<Result<T>>]> = slots.chunks_mut(chunk_size).collect();

    let f_ref = &f;
    thread::scope(|scope| {
        for (chunk_idx, (rng_chunk, slot_chunk)) in rng_chunks
            .iter_mut()
            .zip(slot_chunks.iter_mut())
            .enumerate()
        {
            let start = chunk_idx * chunk_size;
            scope.spawn(move || {
                for (offset, (rng, slot)) in
                    rng_chunk.iter_mut().zip(slot_chunk.iter_mut()).enumerate()
                {
                    *slot = Some(f_ref(start + offset, rng));
                }
            });
        }
    });

    let mut out = Vec::with_capacity(n_items);
    for opt in slots {
        let item = opt.ok_or_else(|| {
            FactorError::numerical_instability("parallel_mc", "missing worker replication result")
        })??;
        out.push(item);
    }
    Ok(out)
}

/// Summary statistics for a scalar estimator across Monte Carlo replications.
#[derive(Debug, Clone, Copy)]
struct EstSummary {
    bias: f64,
    rmse: f64,
    cov_iid: f64,
    cov_hac: f64,
    reject_rate_iid: f64,
    reject_rate_hac: f64,
}

impl EstSummary {
    fn from_draws(
        true_val: f64,
        ests: &[f64],
        ses_iid: &[f64],
        ses_hac: &[f64],
        ts_iid: &[f64],
        ts_hac: &[f64],
    ) -> Self {
        let r = ests.len() as f64;
        let mut sum_err = 0.0;
        let mut sum_sq = 0.0;
        let mut cov_i = 0usize;
        let mut cov_h = 0usize;
        let mut rej_i = 0usize;
        let mut rej_h = 0usize;

        for idx in 0..ests.len() {
            let err = ests[idx] - true_val;
            sum_err += err;
            sum_sq += err * err;
            if err.abs() <= Z_95 * ses_iid[idx] {
                cov_i += 1;
            }
            if err.abs() <= Z_95 * ses_hac[idx] {
                cov_h += 1;
            }
            if ts_iid[idx].abs() > Z_95 {
                rej_i += 1;
            }
            if ts_hac[idx].abs() > Z_95 {
                rej_h += 1;
            }
        }
        Self {
            bias: sum_err / r,
            rmse: (sum_sq / r).sqrt(),
            cov_iid: (cov_i as f64) / r,
            cov_hac: (cov_h as f64) / r,
            reject_rate_iid: (rej_i as f64) / r,
            reject_rate_hac: (rej_h as f64) / r,
        }
    }
}

/// Naive single-factor 2-pass Fama-MacBeth estimator ignoring omitted factors and EIV.
/// Returns `(lambda_hat, classical_cross_sectional_se, t_stat)`.
fn naive_two_pass_fm(returns: &Matrix, factor_row: &[f64]) -> Result<(f64, f64, f64)> {
    let n = returns.nrows();
    let t = returns.ncols();
    let r_data = returns.as_slice();

    let mean_g = factor_row.iter().sum::<f64>() / (t as f64);
    let mut var_g = 0.0;
    for &g in factor_row {
        let dg = g - mean_g;
        var_g += dg * dg;
    }
    if var_g <= 0.0 {
        return Err(FactorError::numerical_instability(
            "naive_two_pass_fm",
            "factor has zero variance",
        ));
    }

    let mut betas = Vec::with_capacity(n);
    let mut r_bars = Vec::with_capacity(n);
    for i in 0..n {
        let off = i * t;
        let mut mean_r = 0.0;
        for period in 0..t {
            mean_r += r_data[off + period];
        }
        mean_r /= t as f64;
        r_bars.push(mean_r);

        let mut cov_rg = 0.0;
        for period in 0..t {
            cov_rg += (r_data[off + period] - mean_r) * (factor_row[period] - mean_g);
        }
        betas.push(cov_rg / var_g);
    }

    let sum_b2: f64 = betas.iter().map(|b| b * b).sum();
    let sum_br: f64 = betas.iter().zip(r_bars.iter()).map(|(b, r)| b * r).sum();
    if sum_b2 <= 0.0 {
        return Err(FactorError::singular_matrix("naive_two_pass_fm", 0.0));
    }
    let lambda_hat = sum_br / sum_b2;
    let mut rss = 0.0;
    for (b, r) in betas.iter().zip(r_bars.iter()) {
        let e = r - lambda_hat * b;
        rss += e * e;
    }
    let se = ((rss / ((n - 1) as f64)) / sum_b2).sqrt();
    let t_stat = if se > 0.0 { lambda_hat / se } else { 0.0 };
    Ok((lambda_hat, se, t_stat))
}

// ============================================================================
// Study 1A — Giglio & Xiu (2021) 3-Pass vs. Naive 2-Pass Fama-MacBeth
// ============================================================================

#[derive(Debug, Clone)]
struct Study1ACell {
    n: usize,
    t: usize,
    reps: usize,
    gx_priced: EstSummary,
    fm_priced: EstSummary,
    gx_null: EstSummary,
    weak_r2_mean: f64,
    weak_warning_rate: f64,
    ic2_exact_k3_rate: f64,
    er_exact_k3_rate: f64,
}

fn run_study_1a(n_threads: usize) -> Result<Vec<Study1ACell>> {
    const REPS: usize = 200;
    const K_TRUE: usize = 3;
    // Latent factors v_t ~ N(0, I_3), so gamma_true gives monthly factor Sharpe ratios
    // [0.22, 0.14, 0.105] (annualized [0.76, 0.48, 0.36]).
    const GAMMA_TRUE: [f64; 3] = [0.22, 0.14, 0.105];
    const BETA_SCALES: [f64; 3] = [0.055, 0.040, 0.028];
    const ETA: [[f64; 3]; 3] = [
        [0.80, 0.40, 0.00], // G_PRICED: true lambda = 0.04 * (0.80*0.22 + 0.40*0.14) = 92.80 bps
        [0.00, 0.60, -0.80], // G_NULL:   true lambda = 0.04 * (0.60*0.14 - 0.80*0.105) = 0.00 bps
        [0.00, 0.00, 0.00], // G_WEAK:   unspanned pure noise
    ];
    const SIGMA_Z: [f64; 3] = [0.35, 0.35, 1.00];
    const G_SCALE: f64 = 0.04; // rescale candidate factors to realistic ~4% monthly vol
    const LAMBDA_PRICED_TRUE: f64 = G_SCALE * (0.80 * 0.22 + 0.40 * 0.14); // 0.00928 = 92.80 bps

    let grid = [(60usize, 60usize), (120, 120), (240, 240)];
    let mut results = Vec::with_capacity(grid.len());

    let mut tp_cfg = ThreePassConfig::new(K_TRUE);
    tp_cfg.eigen_config.parallel = false;
    tp_cfg.pca_solver = EigenSolverMethod::Auto;
    let ic_eigen = EigenConfig {
        parallel: false,
        ..Default::default()
    };

    for (g_idx, &(n, t)) in grid.iter().enumerate() {
        let seed = 2026_1100_0000_u64 + (g_idx as u64) * 10_000;
        let draws = parallel_mc(REPS, seed, n_threads, |_rep, rng| {
            // Draw cross-sectional loadings Beta (N x K_TRUE).
            let mut betas = vec![0.0_f64; n * K_TRUE];
            for i in 0..n {
                for (k, &sc) in BETA_SCALES.iter().enumerate() {
                    betas[i * K_TRUE + k] = sc * rng.next_normal();
                }
            }
            // Draw latent factor innovations V (K_TRUE x T) ~ N(0, I_3).
            let mut v = vec![0.0_f64; K_TRUE * t];
            for val in &mut v {
                *val = rng.next_normal();
            }
            // Simulate excess returns R (N x T) with heteroskedastic idiosyncratic risk.
            let mut r_data = vec![0.0_f64; n * t];
            for i in 0..n {
                let frac = (i as f64) / ((n - 1) as f64);
                let idio_sd = 0.04 + 0.05 * frac;
                let b_row = &betas[i * K_TRUE..(i + 1) * K_TRUE];
                for period in 0..t {
                    let mut systematic = 0.0;
                    for (k, &bk) in b_row.iter().enumerate() {
                        systematic += bk * (GAMMA_TRUE[k] + v[k * t + period]);
                    }
                    r_data[i * t + period] = systematic + idio_sd * rng.next_normal();
                }
            }
            let r_mat = Matrix::from_vec(n, t, r_data)?;

            // Simulate D = 3 candidate factors G = eta * V + z.
            let mut g_data = vec![0.0_f64; 3 * t];
            for d in 0..3 {
                let sz = SIGMA_Z[d];
                for period in 0..t {
                    let mut sig = 0.0;
                    for k in 0..K_TRUE {
                        sig += ETA[d][k] * v[k * t + period];
                    }
                    g_data[d * t + period] = G_SCALE * (sig + sz * rng.next_normal());
                }
            }
            let g_mat = Matrix::from_vec(3, t, g_data)?;

            let names = vec![
                "G_PRICED".to_string(),
                "G_NULL".to_string(),
                "G_WEAK".to_string(),
            ];
            let gx = giglio_xiu_three_pass(&r_mat, &g_mat, Some(&names), &tp_cfg)?;
            let d0 = &gx.diagnostics[0];
            let d1 = &gx.diagnostics[1];
            let d2 = &gx.diagnostics[2];

            let g0_row = g_mat.row(0)?;
            let (fm_est, fm_se, fm_t) = naive_two_pass_fm(&r_mat, g0_row)?;

            let panel = EquityPanel::from_returns(r_mat)?;
            let ic = select_factor_count(&panel, 6, DemeanMode::TimeSeries, &ic_eigen)?;

            Ok((
                d0.risk_premium,
                d0.std_error_iid,
                d0.std_error_hac,
                d0.t_stat_iid,
                d0.t_stat_hac,
                fm_est,
                fm_se,
                fm_t,
                d1.risk_premium,
                d1.std_error_iid,
                d1.std_error_hac,
                d1.t_stat_iid,
                d1.t_stat_hac,
                d2.r_squared,
                d2.is_weak_warning,
                ic.k_opt_ic2 == K_TRUE,
                ic.k_opt_er == K_TRUE,
            ))
        })?;

        let mut gx0_e = Vec::with_capacity(REPS);
        let mut gx0_si = Vec::with_capacity(REPS);
        let mut gx0_sh = Vec::with_capacity(REPS);
        let mut gx0_ti = Vec::with_capacity(REPS);
        let mut gx0_th = Vec::with_capacity(REPS);
        let mut fm_e = Vec::with_capacity(REPS);
        let mut fm_s = Vec::with_capacity(REPS);
        let mut fm_t = Vec::with_capacity(REPS);
        let mut gx1_e = Vec::with_capacity(REPS);
        let mut gx1_si = Vec::with_capacity(REPS);
        let mut gx1_sh = Vec::with_capacity(REPS);
        let mut gx1_ti = Vec::with_capacity(REPS);
        let mut gx1_th = Vec::with_capacity(REPS);
        let mut weak_r2_sum = 0.0;
        let mut weak_warn = 0usize;
        let mut ic2_ok = 0usize;
        let mut er_ok = 0usize;

        for row in draws {
            gx0_e.push(row.0);
            gx0_si.push(row.1);
            gx0_sh.push(row.2);
            gx0_ti.push(row.3);
            gx0_th.push(row.4);
            fm_e.push(row.5);
            fm_s.push(row.6);
            fm_t.push(row.7);
            gx1_e.push(row.8);
            gx1_si.push(row.9);
            gx1_sh.push(row.10);
            gx1_ti.push(row.11);
            gx1_th.push(row.12);
            weak_r2_sum += row.13;
            if row.14 {
                weak_warn += 1;
            }
            if row.15 {
                ic2_ok += 1;
            }
            if row.16 {
                er_ok += 1;
            }
        }

        let rf = REPS as f64;
        results.push(Study1ACell {
            n,
            t,
            reps: REPS,
            gx_priced: EstSummary::from_draws(
                LAMBDA_PRICED_TRUE,
                &gx0_e,
                &gx0_si,
                &gx0_sh,
                &gx0_ti,
                &gx0_th,
            ),
            fm_priced: EstSummary::from_draws(
                LAMBDA_PRICED_TRUE,
                &fm_e,
                &fm_s,
                &fm_s,
                &fm_t,
                &fm_t,
            ),
            gx_null: EstSummary::from_draws(0.0, &gx1_e, &gx1_si, &gx1_sh, &gx1_ti, &gx1_th),
            weak_r2_mean: weak_r2_sum / rf,
            weak_warning_rate: (weak_warn as f64) / rf,
            ic2_exact_k3_rate: (ic2_ok as f64) / rf,
            er_exact_k3_rate: (er_ok as f64) / rf,
        });
    }

    Ok(results)
}

// ============================================================================
// Study 1B — Barillas & Shanken (2017) / GRS (1989) Squared Sharpe & Spanning
// ============================================================================

#[derive(Debug, Clone)]
struct Study1BCell {
    t: usize,
    reps: usize,
    sh2_mle_bias: f64,
    sh2_mle_rmse: f64,
    sh2_unb_bias: f64,
    sh2_unb_rmse: f64,
    grs_size: f64,
    wald_size: f64,
    hac_size: f64,
    grs_power: f64,
    hac_power: f64,
}

fn run_study_1b(n_threads: usize) -> Result<Vec<Study1BCell>> {
    const REPS: usize = 1000;
    const K1: usize = 3;
    const K2: usize = 2;
    const TARGET_SH2_1: f64 = 0.06;
    const TARGET_DSH2_H1: f64 = 0.04;
    const SIGMA_EPS: f64 = 0.03;

    // Benchmark covariance Sigma_1 with mild cross-factor correlation (0.20).
    let vols = [0.045_f64, 0.032, 0.025];
    let rho = 0.20_f64;
    let mut cov1 = [0.0_f64; K1 * K1];
    for i in 0..K1 {
        for j in 0..K1 {
            cov1[i * K1 + j] = vols[i] * vols[j] * if i == j { 1.0 } else { rho };
        }
    }
    // Lower Cholesky factor L_1 of Sigma_1.
    let mut chol1 = [0.0_f64; K1 * K1];
    for i in 0..K1 {
        for j in 0..=i {
            let mut s = cov1[i * K1 + j];
            for p in 0..j {
                s -= chol1[i * K1 + p] * chol1[j * K1 + p];
            }
            chol1[i * K1 + j] = if i == j {
                s.sqrt()
            } else {
                s / chol1[j * K1 + j]
            };
        }
    }
    // Construct mu_1 = L_1 * u with ||u||_2^2 = TARGET_SH2_1 so mu_1' Sigma_1^{-1} mu_1 = 0.06 exactly.
    let u_raw = [0.65_f64, 0.55, 0.52];
    let u_norm = (u_raw[0] * u_raw[0] + u_raw[1] * u_raw[1] + u_raw[2] * u_raw[2]).sqrt();
    let u_scale = TARGET_SH2_1.sqrt() / u_norm;
    let u = [u_raw[0] * u_scale, u_raw[1] * u_scale, u_raw[2] * u_scale];
    let mut mu1 = [0.0_f64; K1];
    for i in 0..K1 {
        for j in 0..=i {
            mu1[i] += chol1[i * K1 + j] * u[j];
        }
    }

    let b_load: [[f64; K1]; K2] = [[0.60, -0.30, 0.15], [-0.20, 0.45, 0.35]];
    let alpha_h1 = (TARGET_DSH2_H1 / (K2 as f64)).sqrt() * SIGMA_EPS; // alpha' Sigma_e^{-1} alpha = 0.04

    let t_grid = [60usize, 120, 240, 480];
    let sh_cfg = SharpeTestConfig::default();
    let mut results = Vec::with_capacity(t_grid.len());

    for (idx_t, &t) in t_grid.iter().enumerate() {
        let seed = 2026_1200_0000_u64 + (idx_t as u64) * 20_000;
        let draws = parallel_mc(REPS, seed, n_threads, |_rep, rng| {
            let mut f1 = vec![0.0_f64; K1 * t];
            let mut f2_h0 = vec![0.0_f64; K2 * t];
            let mut f2_h1 = vec![0.0_f64; K2 * t];

            for period in 0..t {
                let z = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
                let mut f1_t = [0.0_f64; K1];
                for i in 0..K1 {
                    let mut v = mu1[i];
                    for j in 0..=i {
                        v += chol1[i * K1 + j] * z[j];
                    }
                    f1_t[i] = v;
                    f1[i * t + period] = v;
                }
                for (r, b_row) in b_load.iter().enumerate() {
                    let mut sys = 0.0;
                    for (c, &bc) in b_row.iter().enumerate() {
                        sys += bc * f1_t[c];
                    }
                    let eps = SIGMA_EPS * rng.next_normal();
                    f2_h0[r * t + period] = sys + eps;
                    f2_h1[r * t + period] = alpha_h1 + sys + eps;
                }
            }

            let m_f1 = Matrix::from_vec(K1, t, f1)?;
            let m_f2_h0 = Matrix::from_vec(K2, t, f2_h0)?;
            let m_f2_h1 = Matrix::from_vec(K2, t, f2_h1)?;

            let sh1 = squared_sharpe(&m_f1, &sh_cfg)?;
            let sh1_unb = sh1.sh2_unbiased.ok_or_else(|| {
                FactorError::insufficient_observations(K1 + 3, t, "study_1b sh2_unbiased")
            })?;

            let span_h0 = barillas_shanken_hac_spanning_test(&m_f1, &m_f2_h0, &sh_cfg)?;
            let span_h1 = barillas_shanken_hac_spanning_test(&m_f1, &m_f2_h1, &sh_cfg)?;

            Ok((
                sh1.sh2_sample,
                sh1_unb,
                span_h0.grs.p_value < ALPHA_LEVEL,
                span_h0.grs.wald_chi2_pvalue < ALPHA_LEVEL,
                span_h0.wald_hac_pvalue < ALPHA_LEVEL,
                span_h1.grs.p_value < ALPHA_LEVEL,
                span_h1.wald_hac_pvalue < ALPHA_LEVEL,
            ))
        })?;

        let mut mle_err = 0.0;
        let mut mle_sq = 0.0;
        let mut unb_err = 0.0;
        let mut unb_sq = 0.0;
        let mut grs_s = 0usize;
        let mut wald_s = 0usize;
        let mut hac_s = 0usize;
        let mut grs_p = 0usize;
        let mut hac_p = 0usize;

        for (sh_m, sh_u, gs, ws, hs, gp, hp) in draws {
            let em = sh_m - TARGET_SH2_1;
            let eu = sh_u - TARGET_SH2_1;
            mle_err += em;
            mle_sq += em * em;
            unb_err += eu;
            unb_sq += eu * eu;
            if gs {
                grs_s += 1;
            }
            if ws {
                wald_s += 1;
            }
            if hs {
                hac_s += 1;
            }
            if gp {
                grs_p += 1;
            }
            if hp {
                hac_p += 1;
            }
        }
        let rf = REPS as f64;
        results.push(Study1BCell {
            t,
            reps: REPS,
            sh2_mle_bias: mle_err / rf,
            sh2_mle_rmse: (mle_sq / rf).sqrt(),
            sh2_unb_bias: unb_err / rf,
            sh2_unb_rmse: (unb_sq / rf).sqrt(),
            grs_size: (grs_s as f64) / rf,
            wald_size: (wald_s as f64) / rf,
            hac_size: (hac_s as f64) / rf,
            grs_power: (grs_p as f64) / rf,
            hac_power: (hac_p as f64) / rf,
        });
    }

    Ok(results)
}

// ============================================================================
// Study 1C — Harvey, Liu & Zhu (2016) Factor-Zoo Multiple Testing
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct MtRates {
    fwer: f64,
    fdr: f64,
    power: f64,
}

#[derive(Debug, Clone)]
struct Study1CCell {
    t: usize,
    m: usize,
    m_true: usize,
    reps: usize,
    raw: MtRates,
    bh: MtRates,
    bhy: MtRates,
    holm: MtRates,
    bonf: MtRates,
}

fn run_study_1c(n_threads: usize) -> Result<Vec<Study1CCell>> {
    const M: usize = 200;
    const SIG_FRAC: f64 = 0.10;
    const M_TRUE: usize = 20;
    const REPS: usize = 250;

    let t_grid = [120usize, 240, 360];
    let mt_cfg = MultipleTestingConfig::default();
    let mut results = Vec::with_capacity(t_grid.len());

    for (idx_t, &t) in t_grid.iter().enumerate() {
        let base_seed = 2026_1300_0000_u64 + (idx_t as u64) * 10_000;
        let draws = parallel_mc(REPS, base_seed, n_threads, |rep, _rng| {
            let zoo_cfg = FactorZooDgpConfig {
                n_factors: M,
                n_periods: t,
                signal_fraction: SIG_FRAC,
                pairwise_correlation: 0.25,
                monthly_vol: 0.045,
                seed: base_seed + 1 + (rep as u64) * 9973,
            };
            let zoo = simulate_factor_zoo(&zoo_cfg)?;
            let hyps: Vec<FactorHypothesis> = zoo
                .factor_names
                .iter()
                .zip(zoo.t_stats_ols.iter())
                .map(|(nm, &ts)| FactorHypothesis::new(nm, ts))
                .collect();
            let res = evaluate_factor_zoo(&hyps, &mt_cfg)?;

            let mut v = [0usize; 5]; // false discoveries: raw, bh, bhy, holm, bonf
            let mut s = [0usize; 5]; // true discoveries
            for row in &res.tests {
                let is_true = zoo.is_true_factor[row.original_index];
                let flags = [
                    row.raw_p_value <= ALPHA_LEVEL,
                    row.reject_bh,
                    row.reject_bhy,
                    row.reject_holm,
                    row.reject_bonferroni,
                ];
                for m_idx in 0..5 {
                    if flags[m_idx] {
                        if is_true {
                            s[m_idx] += 1;
                        } else {
                            v[m_idx] += 1;
                        }
                    }
                }
            }
            Ok((v, s))
        })?;

        let mut fwer_cnt = [0usize; 5];
        let mut fdr_sum = [0.0_f64; 5];
        let mut pow_sum = [0.0_f64; 5];
        for (v, s) in draws {
            for m_idx in 0..5 {
                if v[m_idx] > 0 {
                    fwer_cnt[m_idx] += 1;
                }
                let tot = v[m_idx] + s[m_idx];
                if tot > 0 {
                    fdr_sum[m_idx] += (v[m_idx] as f64) / (tot as f64);
                }
                pow_sum[m_idx] += (s[m_idx] as f64) / (M_TRUE as f64);
            }
        }
        let rf = REPS as f64;
        let mk = |idx: usize| MtRates {
            fwer: (fwer_cnt[idx] as f64) / rf,
            fdr: fdr_sum[idx] / rf,
            power: pow_sum[idx] / rf,
        };
        results.push(Study1CCell {
            t,
            m: M,
            m_true: M_TRUE,
            reps: REPS,
            raw: mk(0),
            bh: mk(1),
            bhy: mk(2),
            holm: mk(3),
            bonf: mk(4),
        });
    }

    Ok(results)
}

// ============================================================================
// Study 1D — Kelly, Pruitt & Su (2019) IPCA Subspace Recovery & Wild Bootstrap
// ============================================================================

#[derive(Debug, Clone)]
struct Study1DCell {
    n: usize,
    t: usize,
    reps: usize,
    n_boot: usize,
    subspace_rmse: f64,
    gamma_alpha_rmse: f64,
    alpha_test_size: f64,
    alpha_test_power: f64,
}

fn run_study_1d(n_threads: usize) -> Result<Vec<Study1DCell>> {
    const L: usize = 6;
    const K: usize = 2;
    const REPS: usize = 50;
    const N_BOOT: usize = 99;
    const ALPHA_H1_NORM: f64 = 0.006;

    let grid = [(80usize, 60usize), (160, 120)];
    let mut ipca_u = IpcaConfig::unrestricted(K);
    ipca_u.parallel = false;
    ipca_u.max_iter = 500;
    ipca_u.tol = 1e-8;
    let mut ipca_r = IpcaConfig::restricted(K);
    ipca_r.parallel = false;
    ipca_r.max_iter = 500;
    ipca_r.tol = 1e-8;

    let mut results = Vec::with_capacity(grid.len());
    for (g_idx, &(n, t)) in grid.iter().enumerate() {
        let base_seed = 2026_1400_0000_u64 + (g_idx as u64) * 10_000;
        let draws = parallel_mc(REPS, base_seed, n_threads, |rep, _rng| {
            let dgp_h0 = BenchmarkDgpConfig {
                n_assets: n,
                n_periods: t,
                n_characteristics: L,
                n_factors: K,
                n_candidates: 1,
                include_intercept_char: true,
                alpha_norm: 0.0,
                idio_vol_range: (0.04, 0.09),
                seed: base_seed + 1 + (rep as u64) * 7919,
            };
            let sim_h0 = simulate_benchmark_panel(&dgp_h0)?;
            let fit_r = fit_ipca(&sim_h0.panel, &ipca_r)?;
            let fit_u = fit_ipca(&sim_h0.panel, &ipca_u)?;

            let proj_err = projection_frobenius_error(&fit_r.gamma_beta, &sim_h0.true_gamma_beta)?;
            let ga = fit_u.gamma_alpha.as_ref().ok_or_else(|| {
                FactorError::numerical_instability("study_1d", "unrestricted gamma_alpha missing")
            })?;
            let ga_l2_sq: f64 = ga.iter().map(|x| x * x).sum();

            let boot_cfg = IpcaBootstrapConfig {
                n_bootstraps: N_BOOT,
                seed: base_seed + 500_000 + (rep as u64) * 101,
                wild_dist: WildBootstrapDist::StudentT5,
                parallel: false,
            };
            let t_h0 = test_ipca_alpha(&sim_h0.panel, &ipca_u, &boot_cfg)?;

            let dgp_h1 = BenchmarkDgpConfig {
                alpha_norm: ALPHA_H1_NORM,
                seed: base_seed + 900_000 + (rep as u64) * 7919,
                ..dgp_h0
            };
            let sim_h1 = simulate_benchmark_panel(&dgp_h1)?;
            let t_h1 = test_ipca_alpha(&sim_h1.panel, &ipca_u, &boot_cfg)?;

            Ok((
                proj_err * proj_err,
                ga_l2_sq,
                t_h0.p_value <= ALPHA_LEVEL,
                t_h1.p_value <= ALPHA_LEVEL,
            ))
        })?;

        let mut p_sq = 0.0;
        let mut a_sq = 0.0;
        let mut sz = 0usize;
        let mut pw = 0usize;
        for (pe2, ga2, r0, r1) in draws {
            p_sq += pe2;
            a_sq += ga2;
            if r0 {
                sz += 1;
            }
            if r1 {
                pw += 1;
            }
        }
        let rf = REPS as f64;
        results.push(Study1DCell {
            n,
            t,
            reps: REPS,
            n_boot: N_BOOT,
            subspace_rmse: (p_sq / rf).sqrt(),
            gamma_alpha_rmse: (a_sq / rf).sqrt(),
            alpha_test_size: (sz as f64) / rf,
            alpha_test_power: (pw as f64) / rf,
        });
    }

    Ok(results)
}

// ============================================================================
// Part 2 — Worked Empirical-Style Policy / Research Exercise
// ============================================================================

struct EmpiricalCandidateRow {
    name: String,
    lambda_mo: f64,
    se_iid: f64,
    se_hac: f64,
    t_iid: f64,
    t_hac: f64,
    r2_g: f64,
    weak_f: f64,
    is_weak: bool,
    rw_p: f64,
    bhy_reject: bool,
}

struct EmpiricalResults {
    n: usize,
    t: usize,
    l: usize,
    k: usize,
    pca_total_r2: f64,
    pca_eigs: Vec<f64>,
    pca_cum_var: Vec<f64>,
    k_opt_ic1: usize,
    k_opt_ic2: usize,
    k_opt_er: usize,
    k_opt_gr: usize,
    ipca_r_total_r2: f64,
    ipca_r_pred_r2: f64,
    ipca_u_total_r2: f64,
    ipca_alpha_wald: f64,
    ipca_alpha_p: f64,
    char_tests: Vec<(String, f64, f64)>,
    candidates: Vec<EmpiricalCandidateRow>,
    gx_r2_cs: f64,
    sh2_base: f64,
    sh2_aug: f64,
    delta_sh2: f64,
    grs_f: f64,
    grs_p: f64,
    hac_wald_p: f64,
    nn_diff_sh2: f64,
    nn_p_hac: f64,
    zoo_m_total: usize,
    zoo_rej_raw: usize,
    zoo_rej_bh: usize,
    zoo_rej_bhy: usize,
    zoo_rej_bonf: usize,
    bhy_hurdle_first: f64,
    carbon_sr_raw: f64,
    carbon_sr_bhy: f64,
    carbon_haircut_pct: f64,
}

fn run_empirical_exercise() -> Result<EmpiricalResults> {
    const N: usize = 300;
    const T: usize = 300; // 25 years of monthly data
    const L: usize = 8;
    const K: usize = 4;
    const D: usize = 5;

    let char_names = [
        "Intercept",
        "Size",
        "BookToMarket",
        "Profitability",
        "Investment",
        "Momentum",
        "MarketBeta",
        "CarbonIntensity",
    ];
    let cand_names = vec![
        "Market".to_string(),
        "Value_HML".to_string(),
        "Macro_Inflation".to_string(),
        "Policy_Carbon".to_string(),
        "Spurious_Noise".to_string(),
    ];

    let dgp = BenchmarkDgpConfig {
        n_assets: N,
        n_periods: T,
        n_characteristics: L,
        n_factors: K,
        n_candidates: D,
        include_intercept_char: true,
        alpha_norm: 0.0035,
        idio_vol_range: (0.04, 0.09),
        seed: 2026_0429_0300,
    };
    let sim = simulate_benchmark_panel(&dgp)?;

    // Build custom candidate factor matrix anchored to true latent innovations:
    //   0: Market          (strong exposure to F0)
    //   1: Value_HML       (strong exposure to F1)
    //   2: Macro_Inflation (noisy exposure to F2)
    //   3: Policy_Carbon   (spanned exposure to F2 & F3 with measurement error)
    //   4: Spurious_Noise  (pure unspanned noise — weak-factor warning check)
    let mut rng = Rng::seed_from_u64(2026_0429_9999);
    let f_true = sim.true_factors.as_slice();
    let mut f_means = [0.0_f64; K];
    let mut f_sds = [0.0_f64; K];
    for j in 0..K {
        let row = &f_true[j * T..(j + 1) * T];
        let mu = row.iter().sum::<f64>() / (T as f64);
        let var = row.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / (T as f64);
        f_means[j] = mu;
        f_sds[j] = var.sqrt().max(1e-12);
    }

    let eta_emp: [[f64; K]; D] = [
        [0.045, 0.008, 0.000, 0.000],
        [0.005, 0.036, 0.004, 0.000],
        [0.000, 0.004, 0.020, 0.006],
        [0.006, 0.005, 0.014, 0.024],
        [0.000, 0.000, 0.000, 0.000],
    ];
    let noise_sd: [f64; D] = [0.010, 0.012, 0.018, 0.014, 0.030];

    let mut g_data = vec![0.0_f64; D * T];
    for d in 0..D {
        for period in 0..T {
            let mut val = 0.0;
            for j in 0..K {
                let f_std = (f_true[j * T + period] - f_means[j]) / f_sds[j];
                val += eta_emp[d][j] * f_std;
            }
            // Add true risk-premium component aligned with latent mean-to-sd ratios.
            for j in 0..K {
                val += eta_emp[d][j] * (f_means[j] / f_sds[j]);
            }
            g_data[d * T + period] = val + noise_sd[d] * rng.next_normal();
        }
    }
    let g_mat = Matrix::from_vec(D, T, g_data)?;

    // Stage 1: Connor-Korajczyk Asymptotic PCA + IC
    let mut pca_cfg = PcaConfig::new(K);
    pca_cfg.demean = DemeanMode::TimeSeries;
    pca_cfg.max_factors_ic = Some(8);
    let pca = asymptotic_pca(&sim.panel, &pca_cfg)?;
    let _pca_premia = pca_factor_premia_inference(&pca.factors, &HacConfig::default())?;
    let ic = pca
        .information_criteria
        .as_ref()
        .ok_or_else(|| FactorError::numerical_instability("empirical", "missing IC"))?;

    // Stage 2: Kelly-Pruitt-Su IPCA (Restricted, Unrestricted, Alpha & Char Bootstrap)
    let ipca_r = fit_ipca(&sim.panel, &IpcaConfig::restricted(K))?;
    let ipca_u = fit_ipca(&sim.panel, &IpcaConfig::unrestricted(K))?;
    let boot_alpha = IpcaBootstrapConfig {
        n_bootstraps: 299,
        seed: 2026_0501,
        wild_dist: WildBootstrapDist::StudentT5,
        parallel: true,
    };
    let alpha_test = test_ipca_alpha(&sim.panel, &IpcaConfig::unrestricted(K), &boot_alpha)?;

    let boot_char = IpcaBootstrapConfig {
        n_bootstraps: 199,
        seed: 2026_0502,
        wild_dist: WildBootstrapDist::StudentT5,
        parallel: true,
    };
    let mut char_tests = Vec::new();
    for &c_idx in &[2usize, 5, 7] {
        let ct =
            test_ipca_characteristic(&sim.panel, c_idx, &IpcaConfig::restricted(K), &boot_char)?;
        char_tests.push((char_names[c_idx].to_string(), ct.wald_stat, ct.p_value));
    }

    // Stage 3: Giglio-Xiu 3-Pass + K-sensitivity grid (k = 1..=6)
    let tp_cfg = ThreePassConfig::new(K);
    let gx = giglio_xiu_three_pass(&sim.panel.returns, &g_mat, Some(&cand_names), &tp_cfg)?;
    let grid = three_pass_sensitivity_grid(&sim.panel.returns, &g_mat, 6, &tp_cfg)?;

    println!("\n  [Stage 3b] Giglio-Xiu K-Sensitivity Grid (Policy_Carbon, monthly bps):");
    print!("    k:      ");
    for pt in &grid {
        print!("{:>9}", pt.n_factors);
    }
    println!();
    print!("    lambda: ");
    for pt in &grid {
        print!("{:>9.2}", pt.risk_premia[3] * 10_000.0);
    }
    println!();
    print!("    R2_g:   ");
    for pt in &grid {
        print!("{:>9.3}", pt.candidate_r2[3]);
    }
    println!();

    // Stage 4: Barillas-Shanken / GRS & HAC Spanning + Non-Nested Comparison
    let sh_cfg = SharpeTestConfig::default();
    let f_base = slice_rows(&g_mat, 0, 3)?; // Market, Value_HML, Macro_Inflation
    let f_aug = slice_rows(&g_mat, 3, 5)?; // Policy_Carbon, Spurious_Noise
    let span_hac = barillas_shanken_hac_spanning_test(&f_base, &f_aug, &sh_cfg)?;
    let _span_exact = barillas_shanken_spanning_test(&f_base, &f_aug, &sh_cfg)?;
    let nn = barillas_shanken_non_nested_test(
        "IPCA_4F",
        &ipca_r.factors,
        "PCA_4F",
        &pca.factors,
        &sh_cfg,
    )?;

    // Stage 5: Harvey-Liu-Zhu Multiple Testing (M = 150 zoo + 5 candidate factors)
    let zoo = simulate_factor_zoo(&FactorZooDgpConfig {
        n_factors: 150,
        n_periods: T,
        signal_fraction: 0.12,
        pairwise_correlation: 0.25,
        monthly_vol: 0.045,
        seed: 2026_0503,
    })?;
    let mut hyps: Vec<FactorHypothesis> = cand_names
        .iter()
        .zip(gx.diagnostics.iter())
        .map(|(nm, diag)| FactorHypothesis::new(nm, diag.t_stat_hac))
        .collect();
    for (nm, &ts) in zoo.factor_names.iter().zip(zoo.t_stats_hac.iter()) {
        hyps.push(FactorHypothesis::new(nm, ts));
    }
    let hlz = evaluate_factor_zoo(&hyps, &MultipleTestingConfig::default())?;

    // Romano-Wolf step-down FWER on the 5 candidate factor returns + 20 zoo factors
    let zoo_sub = slice_rows(&zoo.factor_returns, 0, 20)?;
    let rw_panel = vstack(&g_mat, &zoo_sub)?;
    let mut rw_names = cand_names.clone();
    rw_names.extend(zoo.factor_names.iter().take(20).cloned());
    let rw = romano_wolf_stepdown_fwer(
        &rw_panel,
        Some(&rw_names),
        ALPHA_LEVEL,
        299,
        2026_0504,
        true,
    )?;

    // Haircut Sharpe on Policy_Carbon using its rank in the M = 155 zoo
    let carbon_row = g_mat.row(3)?;
    let c_mean = carbon_row.iter().sum::<f64>() / (T as f64);
    let c_sd = (carbon_row
        .iter()
        .map(|x| (x - c_mean) * (x - c_mean))
        .sum::<f64>()
        / ((T - 1) as f64))
        .sqrt();
    let carbon_sr_ann = (c_mean / c_sd).max(0.0) * 12.0_f64.sqrt();
    let carbon_rank = hlz.tests[3].rank;
    let hc = hlz_haircut_sharpe(
        carbon_sr_ann,
        (T as f64) / 12.0,
        hlz.m_effective,
        carbon_rank,
    )?;

    let mut candidates = Vec::with_capacity(D);
    for (d, diag) in gx.diagnostics.iter().enumerate() {
        candidates.push(EmpiricalCandidateRow {
            name: diag.name.clone(),
            lambda_mo: diag.risk_premium,
            se_iid: diag.std_error_iid,
            se_hac: diag.std_error_hac,
            t_iid: diag.t_stat_iid,
            t_hac: diag.t_stat_hac,
            r2_g: diag.r_squared,
            weak_f: diag.weak_f_stat,
            is_weak: diag.is_weak_warning,
            rw_p: rw.p_romano_wolf[d],
            bhy_reject: hlz.tests[d].reject_bhy,
        });
    }

    Ok(EmpiricalResults {
        n: N,
        t: T,
        l: L,
        k: K,
        pca_total_r2: pca.total_r2,
        pca_eigs: pca.eigenvalues.clone(),
        pca_cum_var: pca.cumulative_variance_ratio.clone(),
        k_opt_ic1: ic.k_opt_ic1,
        k_opt_ic2: ic.k_opt_ic2,
        k_opt_er: ic.k_opt_er,
        k_opt_gr: ic.k_opt_gr,
        ipca_r_total_r2: ipca_r.total_r2,
        ipca_r_pred_r2: ipca_r.predictive_r2,
        ipca_u_total_r2: ipca_u.total_r2,
        ipca_alpha_wald: alpha_test.wald_stat,
        ipca_alpha_p: alpha_test.p_value,
        char_tests,
        candidates,
        gx_r2_cs: gx.cross_sectional_r2,
        sh2_base: span_hac.grs.sh2_benchmark,
        sh2_aug: span_hac.grs.sh2_combined,
        delta_sh2: span_hac.grs.delta_sh2,
        grs_f: span_hac.grs.grs_f_stat,
        grs_p: span_hac.grs.p_value,
        hac_wald_p: span_hac.wald_hac_pvalue,
        nn_diff_sh2: nn.diff_sh2,
        nn_p_hac: nn.p_value_hac,
        zoo_m_total: hlz.m_effective,
        zoo_rej_raw: hlz.n_rejected_raw,
        zoo_rej_bh: hlz.n_rejected_bh,
        zoo_rej_bhy: hlz.n_rejected_bhy,
        zoo_rej_bonf: hlz.n_rejected_bonferroni,
        bhy_hurdle_first: hlz.hurdles.bhy_first_t_hurdle,
        carbon_sr_raw: hc.raw_sharpe,
        carbon_sr_bhy: hc.haircut_bhy,
        carbon_haircut_pct: hc.percent_haircut_bhy * 100.0,
    })
}

/// Optional pure-real validation block on NY Fed ACM Treasury term premia (1961–2026).
fn run_optional_real_acm_check() -> Result<()> {
    let acm_path = Path::new("benchmarks/data/real_acm_term_premia.csv");
    if !acm_path.exists() {
        println!(
            "\n  [Real-Data Validation] Skipped: benchmarks/data/real_acm_term_premia.csv not present locally."
        );
        return Ok(());
    }
    let table = read_csv_file(acm_path, CsvConfig::default())?;
    let mat = table.to_numeric_matrix(1)?;
    let panel = EquityPanel::from_returns(mat)?;

    let mut cfg3 = PcaConfig::new(3);
    cfg3.demean = DemeanMode::None;
    cfg3.max_factors_ic = Some(3);
    let pca3 = asymptotic_pca(&panel, &cfg3)?;

    let mut cfg5 = PcaConfig::new(5);
    cfg5.demean = DemeanMode::None;
    let pca5 = asymptotic_pca(&panel, &cfg5)?;

    let mut cfg6 = PcaConfig::new(6);
    cfg6.demean = DemeanMode::None;
    let guard_triggered = asymptotic_pca(&panel, &cfg6).is_err();

    // Inspect the raw dual Gram spectrum directly to reveal the exact affine rank-5 cliff.
    let n = panel.n_assets();
    let t = panel.n_periods();
    let rt = panel.returns.transpose();
    let omega_n = matmul(&panel.returns, &rt, false)?.scale(1.0 / ((n * t) as f64))?;
    let eig = symmetric_eigen(
        &omega_n,
        6,
        EigenSolverMethod::CyclicJacobi,
        &EigenConfig::default(),
    )?;

    println!(
        "\n  [Real-Data Validation] NY Fed ACM Term Premia (pure real, N={n} x T={t} months):"
    );
    println!(
        "    Top-3 cumulative R^2 = {:.6} | lambda_1 = {:.3e}, lambda_5 = {:.3e}, lambda_6 = {:.3e} | PCA k=6 guard triggered = {guard_triggered}",
        pca3.cumulative_variance_ratio[2],
        pca5.eigenvalues[0],
        pca5.eigenvalues[4],
        eig.eigenvalues[5]
    );
    Ok(())
}

// ============================================================================
// Part 3 — Publication-Ready LaTeX Tables
// ============================================================================

fn escape_tex(s: &str) -> String {
    s.replace('_', "\\_")
}

fn print_latex_tables(
    s1a: &[Study1ACell],
    s1b: &[Study1BCell],
    s1c: &[Study1CCell],
    emp: &EmpiricalResults,
) {
    println!("\n================================================================================");
    println!("PART 3 — PUBLICATION-READY LaTeX TABLES (booktabs + threeparttable)");
    println!("================================================================================");

    // Table 1: Giglio-Xiu 3-Pass vs. Naive 2-Pass Fama-MacBeth
    println!(
        "\n% Table 1: Monte Carlo Finite-Sample Performance — Giglio-Xiu 3-Pass vs. Naive 2-Pass FM"
    );
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Monte Carlo Finite-Sample Properties: Giglio--Xiu (2021) 3-Pass vs.\\ Naive 2-Pass Fama--MacBeth}}");
    println!("\\label{{tab:mc_giglio_xiu}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{@{{}}rr rrrr rrrr cc@{{}}}}");
    println!("\\toprule");
    println!(
        " & & \\multicolumn{{4}}{{c}}{{3-Pass $G_{{\\text{{priced}}}}$ ($\\lambda=92.8$ bps)}} & \\multicolumn{{4}}{{c}}{{Naive 2-Pass FM ($G_{{\\text{{priced}}}}$)}} & \\multicolumn{{2}}{{c}}{{$K=3$ Recovery}} \\\\"
    );
    println!("\\cmidrule(lr){{3-6}} \\cmidrule(lr){{7-10}} \\cmidrule(l){{11-12}}");
    println!(
        "$N$ & $T$ & Bias & RMSE & Cov$_{{95}}$ & Power & Bias & RMSE & Cov$_{{95}}$ & Power & IC$_{{p2}}$ & ER \\\\"
    );
    println!("\\midrule");
    for c in s1a {
        println!(
            "{} & {} & {:+.2} & {:.2} & {:.3} & {:.3} & {:+.2} & {:.2} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            c.n,
            c.t,
            c.gx_priced.bias * 10_000.0,
            c.gx_priced.rmse * 10_000.0,
            c.gx_priced.cov_hac,
            c.gx_priced.reject_rate_hac,
            c.fm_priced.bias * 10_000.0,
            c.fm_priced.rmse * 10_000.0,
            c.fm_priced.cov_iid,
            c.fm_priced.reject_rate_iid,
            c.ic2_exact_k3_rate,
            c.er_exact_k3_rate,
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]");
    println!("\\footnotesize");
    println!(
        "\\item \\textit{{Notes:}} {} Monte Carlo replications per $(N,T)$ cell. Bias and RMSE are reported in monthly basis points (bps). Cov$_{{95}}$ and Power for 3-Pass use Giglio--Xiu Theorem~3 Newey--West HAC standard errors at $\\alpha=0.05$. Naive 2-Pass FM omits the remaining latent factors and ignores errors-in-variables attenuation. Exact $K=3$ recovery rates report Bai--Ng (2002) $IC_{{p2}}$ and Ahn--Horenstein (2013) $ER$ selection frequencies.",
        s1a[0].reps
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");

    // Table 2: Barillas-Shanken / GRS Spanning & HLZ Multiple Testing
    println!(
        "\n% Table 2: Monte Carlo — Barillas-Shanken/GRS Spanning & HLZ Factor-Zoo Multiple Testing"
    );
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Monte Carlo Finite-Sample Size, Power, and False Discovery Control}}");
    println!("\\label{{tab:mc_sharpe_hlz}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{@{{}}r rrrr rrr@{{}}}}");
    println!("\\toprule");
    println!("\\multicolumn{{8}}{{l}}{{\\textit{{Panel A: Barillas--Shanken (2017) Squared Sharpe \\& GRS Spanning ($K_1=3, K_2=2, R={}$) }}}} \\\\", s1b[0].reps);
    println!("\\midrule");
    println!("$T$ & MLE Bias & Unb.\\ Bias & GRS Size & Wald Size & HAC Size & GRS Power & HAC Power \\\\");
    println!("\\midrule");
    for c in s1b {
        println!(
            "{} & {:+.4} & {:+.4} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            c.t,
            c.sh2_mle_bias,
            c.sh2_unb_bias,
            c.grs_size,
            c.wald_size,
            c.hac_size,
            c.grs_power,
            c.hac_power,
        );
    }
    println!("\\midrule");
    println!(
        "\\multicolumn{{8}}{{l}}{{\\textit{{Panel B: Harvey--Liu--Zhu (2016) Factor Zoo ($M={}, M_1={}, \\rho=0.25, R={}$)}}}} \\\\",
        s1c[0].m, s1c[0].m_true, s1c[0].reps
    );
    println!("\\midrule");
    println!(
        "$T$ & Raw FWER & Raw FDR & BH FDR & BHY FDR & BHY Power & Holm FWER & Bonf.\\ Power \\\\"
    );
    println!("\\midrule");
    for c in s1c {
        println!(
            "{} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            c.t, c.raw.fwer, c.raw.fdr, c.bh.fdr, c.bhy.fdr, c.bhy.power, c.holm.fwer, c.bonf.power,
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]");
    println!("\\footnotesize");
    println!("\\item \\textit{{Notes:}} All tests evaluated at nominal $\\alpha = 0.05$. Panel A compares exact finite-sample GRS $F(K_2, T-K_1-K_2)$ against asymptotic Wald $\\chi^2_{{K_2}}$ and GMM-HAC Wald $\\chi^2_{{K_2}}$ under $H_0$ ($\\Delta\\mathrm{{Sh}}^2=0$) and $H_1$ ($\\Delta\\mathrm{{Sh}}^2=0.04$), with true benchmark $\\mathrm{{Sh}}^2(F_1)=0.06$. Panel B reports empirical FWER $\\Pr(V\\ge 1)$, empirical FDR $\\mathbb{{E}}[V/\\max(R,1)]$, and true-discovery power $\\mathbb{{E}}[S/M_1]$.");
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");

    // Table 3: Worked Empirical-Style Policy Exercise
    println!("\n% Table 3: Worked Empirical-Style Policy Exercise — Climate Transition Risk");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Empirical-Style Asset Pricing Exercise: Climate Transition Risk Premia (Calibrated Synthetic Panel, $N={}$, $T={}$, $L={}$)}}", emp.n, emp.t, emp.l);
    println!("\\label{{tab:empirical_policy}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{@{{}}l rrr rrr cc@{{}}}}");
    println!("\\toprule");
    println!("Factor & $\\hat{{\\lambda}}_g$ (bps) & SE$_{{\\text{{HAC}}}}$ & $t_{{\\text{{HAC}}}}$ & $R^2_g$ & Weak $F$ & RW $p$ & Weak? & BHY \\\\");
    println!("\\midrule");
    for r in &emp.candidates {
        println!(
            "{} & {:+.2} & {:.2} & {:+.2} & {:.3} & {:.1} & {:.3} & {} & {} \\\\",
            escape_tex(&r.name),
            r.lambda_mo * 10_000.0,
            r.se_hac * 10_000.0,
            r.t_hac,
            r.r2_g,
            r.weak_f,
            r.rw_p,
            if r.is_weak { "Yes" } else { "No" },
            if r.bhy_reject { "Rej." } else { "--" },
        );
    }
    println!("\\midrule");
    println!(
        "\\multicolumn{{9}}{{l}}{{\\textit{{Diagnostics:}} PCA $R^2={:.3}$ ($K={}$); IPCA $R^2_{{\\text{{tot}}}}={:.3}$, $R^2_{{\\text{{pred}}}}={:.3}$, $\\Gamma_\\alpha$ boot $p={:.3}$; GX $R^2_{{\\text{{CS}}}}={:.3}$.}} \\\\",
        emp.pca_total_r2,
        emp.k,
        emp.ipca_r_total_r2,
        emp.ipca_r_pred_r2,
        emp.ipca_alpha_p,
        emp.gx_r2_cs
    );
    println!(
        "\\multicolumn{{9}}{{l}}{{\\textit{{Spanning \\& Zoo:}} $\\Delta\\widehat{{\\mathrm{{Sh}}}}^2={:.4}$ (GRS $F={:.2}$, $p={:.4}$); BHY hurdle $|t|>{:.2}$ ($M_{{\\text{{eff}}}}={}$); Policy\\_Carbon SR: {:.2} $\\to$ {:.2} ($-{:.1}\\%$).}} \\\\",
        emp.delta_sh2,
        emp.grs_f,
        emp.grs_p,
        emp.bhy_hurdle_first,
        emp.zoo_m_total,
        emp.carbon_sr_raw,
        emp.carbon_sr_bhy,
        emp.carbon_haircut_pct
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]");
    println!("\\footnotesize");
    println!("\\item \\textit{{Notes:}} Calibrated synthetic empirical-style equity panel (not CRSP/Compustat). Risk premia $\\hat{{\\lambda}}_g$ and Newey--West HAC standard errors are monthly basis points. RW $p$ denotes Romano--Wolf (2005) correlation-preserving sign-permutation FWER-adjusted $p$-value (299 permutations). BHY denotes Benjamini--Hochberg--Yekutieli (2001) rejection at $\\alpha=0.05$ across $M_{{\\text{{eff}}}}={}$ tests.", emp.zoo_m_total);
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let n_threads = available_parallelism_count();

    println!("================================================================================");
    println!("factor-rs — Deepening Pass 3: PhD Empirical Replication & Monte Carlo Study");
    println!(
        "Workers: {n_threads} threads | PRNG: Xoshiro256** (jumped streams) | Zero external crates"
    );
    println!("================================================================================");

    // Study 1A
    let t1a = Instant::now();
    let s1a = run_study_1a(n_threads)?;
    println!(
        "\n[Study 1A] Giglio-Xiu (2021) 3-Pass vs. Naive 2-Pass FM ({:.2}s)",
        t1a.elapsed().as_secs_f64()
    );
    println!(
        "  {:>4} {:>4} | {:>8} {:>7} {:>6} {:>6} {:>6} | {:>8} {:>7} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6}",
        "N", "T", "GX_Bias", "GX_RMSE", "CovI", "CovH", "PwrH", "FM_Bias", "FM_RMSE", "FM_Cov", "NulSzH", "WkR2", "WkWrn", "IC2=3", "ER=3"
    );
    for c in &s1a {
        println!(
            "  {:>4} {:>4} | {:>+8.2} {:>7.2} {:>6.3} {:>6.3} {:>6.3} | {:>+8.2} {:>7.2} {:>6.3} | {:>6.3} {:>6.3} {:>6.3} | {:>6.3} {:>6.3}",
            c.n,
            c.t,
            c.gx_priced.bias * 10_000.0,
            c.gx_priced.rmse * 10_000.0,
            c.gx_priced.cov_iid,
            c.gx_priced.cov_hac,
            c.gx_priced.reject_rate_hac,
            c.fm_priced.bias * 10_000.0,
            c.fm_priced.rmse * 10_000.0,
            c.fm_priced.cov_iid,
            c.gx_null.reject_rate_hac,
            c.weak_r2_mean,
            c.weak_warning_rate,
            c.ic2_exact_k3_rate,
            c.er_exact_k3_rate,
        );
    }

    // Study 1B
    let t1b = Instant::now();
    let s1b = run_study_1b(n_threads)?;
    println!(
        "\n[Study 1B] Barillas-Shanken (2017) / GRS (1989) Squared Sharpe & Spanning ({:.2}s)",
        t1b.elapsed().as_secs_f64()
    );
    println!(
        "  {:>4} | {:>9} {:>9} {:>9} {:>9} | {:>7} {:>7} {:>7} | {:>7} {:>7}",
        "T",
        "MLE_Bias",
        "MLE_RMSE",
        "Unb_Bias",
        "Unb_RMSE",
        "GRS_Sz",
        "Wald_Sz",
        "HAC_Sz",
        "GRS_Pw",
        "HAC_Pw"
    );
    for c in &s1b {
        println!(
            "  {:>4} | {:>+9.4} {:>9.4} {:>+9.4} {:>9.4} | {:>7.3} {:>7.3} {:>7.3} | {:>7.3} {:>7.3}",
            c.t,
            c.sh2_mle_bias,
            c.sh2_mle_rmse,
            c.sh2_unb_bias,
            c.sh2_unb_rmse,
            c.grs_size,
            c.wald_size,
            c.hac_size,
            c.grs_power,
            c.hac_power,
        );
    }

    // Study 1C
    let t1c = Instant::now();
    let s1c = run_study_1c(n_threads)?;
    println!(
        "\n[Study 1C] Harvey-Liu-Zhu (2016) Factor Zoo Multiple Testing ({:.2}s)",
        t1c.elapsed().as_secs_f64()
    );
    println!(
        "  {:>4} | {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6}",
        "T",
        "RawFW",
        "RawFD",
        "RawPw",
        "BH_FD",
        "BH_Pw",
        "BHY_FW",
        "BHY_FD",
        "BHY_Pw",
        "HlmFW",
        "BnfPw"
    );
    for c in &s1c {
        println!(
            "  {:>4} | {:>6.3} {:>6.3} {:>6.3} | {:>6.3} {:>6.3} | {:>6.3} {:>6.3} {:>6.3} | {:>6.3} {:>6.3}",
            c.t,
            c.raw.fwer,
            c.raw.fdr,
            c.raw.power,
            c.bh.fdr,
            c.bh.power,
            c.bhy.fwer,
            c.bhy.fdr,
            c.bhy.power,
            c.holm.fwer,
            c.bonf.power,
        );
    }

    // Study 1D
    let t1d = Instant::now();
    let s1d = run_study_1d(n_threads)?;
    println!(
        "\n[Study 1D] Kelly-Pruitt-Su (2019) IPCA Subspace & Wild Bootstrap ({:.2}s)",
        t1d.elapsed().as_secs_f64()
    );
    println!(
        "  {:>4} {:>4} {:>5} {:>5} | {:>12} {:>12} | {:>9} {:>9}",
        "N", "T", "Reps", "Boot", "Subsp_RMSE", "Alpha_RMSE", "Size(H0)", "Power(H1)"
    );
    for c in &s1d {
        println!(
            "  {:>4} {:>4} {:>5} {:>5} | {:>12.4} {:>12.4} | {:>9.3} {:>9.3}",
            c.n,
            c.t,
            c.reps,
            c.n_boot,
            c.subspace_rmse,
            c.gamma_alpha_rmse,
            c.alpha_test_size,
            c.alpha_test_power,
        );
    }

    // Part 2 — Empirical-Style Exercise
    println!("\n================================================================================");
    println!("PART 2 — WORKED EMPIRICAL-STYLE EXERCISE (CALIBRATED SYNTHETIC PANEL)");
    println!("  Question: Does Climate Transition Risk Carry an Independent Risk Premium?");
    println!("  Label:    Synthetic panel (N=300, T=300 months, L=8, K=4) — NOT CRSP/Compustat");
    println!("================================================================================");
    let t2 = Instant::now();
    let emp = run_empirical_exercise()?;

    println!(
        "\n  [Stage 1] PCA (K={}): total R^2 = {:.4} | eigs = [{:.4}, {:.4}, {:.4}, {:.4}] | cum = [{:.3}, {:.3}, {:.3}, {:.3}]",
        emp.k,
        emp.pca_total_r2,
        emp.pca_eigs[0],
        emp.pca_eigs[1],
        emp.pca_eigs[2],
        emp.pca_eigs[3],
        emp.pca_cum_var[0],
        emp.pca_cum_var[1],
        emp.pca_cum_var[2],
        emp.pca_cum_var[3]
    );
    println!(
        "            Factor selection: IC_p1={}, IC_p2={}, ER={}, GR={}",
        emp.k_opt_ic1, emp.k_opt_ic2, emp.k_opt_er, emp.k_opt_gr
    );
    println!(
        "  [Stage 2] IPCA: restricted R^2_tot={:.4} (pred={:.4}) | unrestricted R^2_tot={:.4}",
        emp.ipca_r_total_r2, emp.ipca_r_pred_r2, emp.ipca_u_total_r2
    );
    println!(
        "            Wild bootstrap H0: Gamma_alpha=0 -> Wald={:.6}, p={:.4}",
        emp.ipca_alpha_wald, emp.ipca_alpha_p
    );
    for (nm, w, p) in &emp.char_tests {
        println!("            Char test H0: {nm}=0 -> Wald={w:.4}, p={p:.4}");
    }
    println!(
        "  [Stage 3a] Giglio-Xiu 3-Pass (R^2_CS = {:.4}):",
        emp.gx_r2_cs
    );
    for r in &emp.candidates {
        println!(
            "    {:<16} lam={:+7.2} bps  se_iid={:5.2}  se_hac={:5.2}  t_iid={:+6.2}  t_hac={:+6.2}  R2_g={:.3}  F={:6.1}  weak={}  RW_p={:.3}  BHY={}",
            r.name,
            r.lambda_mo * 10_000.0,
            r.se_iid * 10_000.0,
            r.se_hac * 10_000.0,
            r.t_iid,
            r.t_hac,
            r.r2_g,
            r.weak_f,
            if r.is_weak { "YES" } else { "no " },
            r.rw_p,
            if r.bhy_reject { "REJ" } else { "---" }
        );
    }
    println!(
        "  [Stage 4] Barillas-Shanken / GRS Spanning (3F baseline vs +Policy_Carbon, +Spurious_Noise):"
    );
    println!(
        "            Sh^2(base)={:.4}, Sh^2(aug)={:.4}, Delta Sh^2={:.4}, GRS F={:.3} (p={:.4}), HAC Wald p={:.4}",
        emp.sh2_base, emp.sh2_aug, emp.delta_sh2, emp.grs_f, emp.grs_p, emp.hac_wald_p
    );
    println!(
        "            Non-nested BKRS (IPCA_4F vs PCA_4F): diff Sh^2={:+.4}, HAC p={:.4}",
        emp.nn_diff_sh2, emp.nn_p_hac
    );
    println!(
        "  [Stage 5] HLZ Multiple Testing (M_eff={}): rej raw={}, BH={}, BHY={}, Bonf={} | BHY rank-1 hurdle |t|>{:.2}",
        emp.zoo_m_total, emp.zoo_rej_raw, emp.zoo_rej_bh, emp.zoo_rej_bhy, emp.zoo_rej_bonf, emp.bhy_hurdle_first
    );
    println!(
        "            Haircut Sharpe (Policy_Carbon): raw SR={:.3} -> BHY SR={:.3} (-{:.1}% haircut)",
        emp.carbon_sr_raw, emp.carbon_sr_bhy, emp.carbon_haircut_pct
    );

    run_optional_real_acm_check()?;
    println!("  (Part 2 elapsed: {:.2}s)", t2.elapsed().as_secs_f64());

    // Part 3 — LaTeX Tables
    print_latex_tables(&s1a, &s1b, &s1c, &emp);

    println!(
        "\nCompleted full PhD replication & Monte Carlo power study in {:.2}s.",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
