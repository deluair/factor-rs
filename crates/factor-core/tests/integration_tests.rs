use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};

use factor_core::io::{parse_csv, read_csv_reader, CsvConfig, CsvStreamReader};
use factor_core::linalg::{
    bfgs_minimize, cholesky, cholesky_inverse, cholesky_log_det, log_sum_exp, lu_decompose,
    lu_solve, matmul, matrix_inverse, neumaier_sum, ols_solve, qr_decompose, ridge_solve,
    symmetric_eigen, symmetric_eigen_jacobi, symmetric_eigen_lanczos, BfgsConfig, WelfordStats,
};
use factor_core::pca::DemeanMode;
use factor_core::stats::{
    beta_fn, bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, chi2_upper_tail, f_dist_cdf,
    f_dist_inv_cdf, f_dist_upper_tail, ln_gamma, newey_west_cov, normal_cdf, normal_inv_cdf,
    normal_two_sided_pvalue, regularized_gamma_p, student_t_cdf, student_t_inv_cdf,
    student_t_two_sided_pvalue, HacKernel,
};
use factor_core::*;

fn max_abs_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "slice lengths must match");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

/// Orthogonal projection matrix P_A = A (A' A)^(-1) A' for full-column-rank A (m x k).
fn projection_matrix(a: &Matrix) -> Matrix {
    let ata = matmul(&a.transpose(), a, false).expect("A'A");
    let ata_inv = matrix_inverse(&ata).expect("(A'A)^(-1)");
    let a_ata_inv = matmul(a, &ata_inv, false).expect("A (A'A)^(-1)");
    matmul(&a_ata_inv, &a.transpose(), false).expect("P_A")
}

/// Central finite-difference gradient of scalar function `f` at `x`.
fn finite_diff_gradient<F>(x: &[f64], h: f64, mut f: F) -> Vec<f64>
where
    F: FnMut(&[f64]) -> f64,
{
    let mut grad = vec![0.0_f64; x.len()];
    let mut x_plus = x.to_vec();
    let mut x_minus = x.to_vec();
    for i in 0..x.len() {
        x_plus[i] = x[i] + h;
        x_minus[i] = x[i] - h;
        grad[i] = (f(&x_plus) - f(&x_minus)) / (2.0 * h);
        x_plus[i] = x[i];
        x_minus[i] = x[i];
    }
    grad
}

/// Build an orthonormal matrix Q (m x k) with Q'Q = I_k from deterministic RNG draws.
fn random_orthonormal(m: usize, k: usize, seed: u64) -> Matrix {
    let mut rng = Rng::seed_from_u64(seed);
    let raw: Vec<f64> = (0..m * k).map(|_| rng.next_normal()).collect();
    qr_decompose(&Matrix::from_vec(m, k, raw).expect("raw"))
        .expect("qr")
        .q
}

/// Permute rows of a matrix by `perm` (`out[i, j] = m[perm[i], j]`).
fn permute_rows(m: &Matrix, perm: &[usize]) -> Matrix {
    let ncols = m.ncols();
    let mut data = Vec::with_capacity(perm.len() * ncols);
    for &r in perm {
        data.extend_from_slice(m.row(r).expect("row"));
    }
    Matrix::from_vec(perm.len(), ncols, data).expect("permuted")
}

// ============================================================================
// 1. EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (<= 1e-10)
// ============================================================================

#[test]
fn closed_form_pca_noiseless_rank_k_small_n_and_small_t() {
    // R = Lambda * F where (1/T) F F' = I_K and (1/N) Lambda' Lambda = diag(mu).
    let n = 12;
    let t = 20;
    let k = 3;
    let true_mu = [4.0_f64, 1.5, 0.4];

    let q_f = random_orthonormal(t, k, 101);
    let f_true = q_f.transpose().scale((t as f64).sqrt()).expect("F");

    let q_l = random_orthonormal(n, k, 202);
    let mut lam_data = vec![0.0_f64; n * k];
    for i in 0..n {
        for j in 0..k {
            lam_data[i * k + j] = q_l.get(i, j).expect("q") * ((n as f64) * true_mu[j]).sqrt();
        }
    }
    let lam_true = Matrix::from_vec(n, k, lam_data).expect("Lambda");
    let r_exact = matmul(&lam_true, &f_true, false).expect("R");
    let panel = EquityPanel::from_returns(r_exact.clone()).expect("panel");

    // SmallN path (N = 12 < T = 20).
    let mut cfg = PcaConfig::new(k);
    cfg.solver = EigenSolverMethod::CyclicJacobi;
    let res_n = asymptotic_pca(&panel, &cfg).expect("pca SmallN");
    assert_eq!(res_n.dual_form, PcaDualForm::SmallN);
    assert!(max_abs_err(&res_n.eigenvalues, &true_mu) < 1e-12);
    assert!((res_n.total_r2 - 1.0).abs() < 1e-13);
    assert!(res_n.sigma_sq_hat.abs() < 1e-13);

    // Subspace projections match ground truth identically.
    let p_lam_true = projection_matrix(&lam_true);
    let p_lam_est = projection_matrix(&res_n.loadings);
    assert!(p_lam_true.max_abs_diff(&p_lam_est).expect("P_Lambda") < 1e-12);

    let p_f_true = projection_matrix(&f_true.transpose());
    let p_f_est = projection_matrix(&res_n.factors.transpose());
    assert!(p_f_true.max_abs_diff(&p_f_est).expect("P_F") < 1e-12);

    // SmallT path via transposed panel (N = 20 > T = 12) yields identical eigenvalues.
    let panel_t = EquityPanel::from_returns(r_exact.transpose()).expect("panel_t");
    let res_t = asymptotic_pca(&panel_t, &cfg).expect("pca SmallT");
    assert_eq!(res_t.dual_form, PcaDualForm::SmallT);
    assert!(max_abs_err(&res_t.eigenvalues, &true_mu) < 1e-12);

    // LoadingsOrthogonal normalization recovers exact (1/N) L'L = I_K and (1/T) F F' = diag(mu).
    let mut cfg_lo = cfg;
    cfg_lo.normalization = PcaNormalization::LoadingsOrthogonal;
    let res_lo = asymptotic_pca(&panel, &cfg_lo).expect("pca LO");
    let ltl = matmul(&res_lo.loadings.transpose(), &res_lo.loadings, false)
        .expect("L'L")
        .scale(1.0 / (n as f64))
        .expect("scale");
    assert!(ltl.max_abs_diff(&Matrix::identity(k)).expect("I_K") < 1e-12);
    let fft = matmul(&res_lo.factors, &res_lo.factors.transpose(), false)
        .expect("F F'")
        .scale(1.0 / (t as f64))
        .expect("scale");
    for (j, &mu_j) in true_mu.iter().enumerate() {
        assert!((fft.get(j, j).expect("diag") - mu_j).abs() < 1e-12);
    }
}

#[test]
fn closed_form_pca_bai_ng_and_ahn_horenstein_formulas() {
    // Panel with 3 exact orthogonal spikes plus small orthogonal rank-6 residual floor
    // so V(k) > 0 for k <= 5 and every Bai-Ng / Ahn-Horenstein formula is exact for k_max = 4.
    let n = 30;
    let t = 40;
    let k_max = 4;
    let spikes = [10.0_f64, 5.0, 2.0, 0.05, 0.04, 0.03];

    let q_l = random_orthonormal(n, 6, 303);
    let q_f = random_orthonormal(t, 6, 404);
    let mut r_mat = Matrix::zeros(n, t);
    for (j, &mu) in spikes.iter().enumerate() {
        let scale = ((n as f64) * (t as f64) * mu).sqrt();
        for i in 0..n {
            for p in 0..t {
                let val = r_mat.get(i, p).expect("get")
                    + scale * q_l.get(i, j).expect("ql") * q_f.get(p, j).expect("qf");
                r_mat.set(i, p, val).expect("set");
            }
        }
    }
    let panel = EquityPanel::from_returns(r_mat).expect("panel");
    let ic =
        select_factor_count(&panel, k_max, DemeanMode::None, &EigenConfig::default()).expect("ic");

    // Exact closed-form MSE V(k) = sum_{j >= k} spikes[j] for k = 0..=k_max+1.
    let expected_v_all: Vec<f64> = (0..=(k_max + 1))
        .map(|k| spikes[k..].iter().sum::<f64>())
        .collect();
    let expected_v = &expected_v_all[..=k_max];
    assert!(max_abs_err(&ic.mse_by_k, expected_v) < 1e-12);

    // Exact Bai-Ng (2002) penalties against V(k_max).
    let v_kmax = expected_v[k_max];
    let nf = n as f64;
    let tf = t as f64;
    let c2 = nf.min(tf);
    let nt_sum = nf + tf;
    let nt_prod = nf * tf;
    for (k, &v_k) in expected_v.iter().enumerate() {
        let kf = k as f64;
        let g1 = nt_sum / nt_prod * (nt_prod / nt_sum).ln();
        let g2 = nt_sum / nt_prod * c2.ln();
        let g3 = c2.ln() / c2;
        assert!((ic.ic_p1[k] - (v_k.ln() + kf * g1)).abs() < 1e-12);
        assert!((ic.ic_p2[k] - (v_k.ln() + kf * g2)).abs() < 1e-12);
        assert!((ic.ic_p3[k] - (v_k.ln() + kf * g3)).abs() < 1e-12);
        assert!((ic.pc_p1[k] - (v_k + kf * v_kmax * g1)).abs() < 1e-12);
        assert!((ic.pc_p2[k] - (v_k + kf * v_kmax * g2)).abs() < 1e-12);
        assert!((ic.pc_p3[k] - (v_k + kf * v_kmax * g3)).abs() < 1e-12);
    }

    // Exact Ahn-Horenstein ER(k) = mu_k / mu_{k+1} and GR(k).
    for k in 1..=k_max {
        let expected_er = spikes[k - 1] / spikes[k];
        assert!((ic.er_ratio[k - 1] - expected_er).abs() < 1e-10);
        let expected_gr = (expected_v_all[k - 1] / expected_v_all[k]).ln()
            / (expected_v_all[k] / expected_v_all[k + 1]).ln();
        assert!((ic.gr_ratio[k - 1] - expected_gr).abs() < 1e-10);
    }
    assert_eq!(ic.k_opt_er, 3);
    assert_eq!(ic.k_opt_gr, 3);
}

#[test]
fn closed_form_ipca_noiseless_restricted_and_unrestricted() {
    // Exact noiseless panel: r_{i,t} = z_{i,t}' (Gamma_alpha + Gamma_beta * f_t).
    let n = 30;
    let t = 25;
    let l = 5;
    let k = 2;
    let mut rng = Rng::seed_from_u64(505);

    let g_all = random_orthonormal(l, k + 1, 606);
    let mut gb_data = vec![0.0_f64; l * k];
    let mut ga_true = vec![0.0_f64; l];
    for row in 0..l {
        for col in 0..k {
            gb_data[row * k + col] = g_all.get(row, col).expect("gb");
        }
        ga_true[row] = 0.02 * g_all.get(row, k).expect("ga");
    }
    let gb_true = Matrix::from_vec(l, k, gb_data).expect("gb_true");

    // Factors with distinct non-zero means & variances.
    let mut f_data = vec![0.0_f64; k * t];
    for p in 0..t {
        f_data[p] = 0.015 + 0.06 * rng.next_normal();
        f_data[t + p] = 0.008 + 0.03 * rng.next_normal();
    }
    let f_true = Matrix::from_vec(k, t, f_data).expect("f_true");

    let mut chars = Vec::with_capacity(t);
    let mut r_data = vec![0.0_f64; n * t];
    for p in 0..t {
        let z_t =
            Matrix::from_vec(n, l, (0..n * l).map(|_| rng.next_normal()).collect()).expect("z_t");
        let f_col = f_true.col(p).expect("f_col");
        let theta_t = gb_true.matvec(&f_col).expect("theta");
        let r_t = z_t.matvec(&theta_t).expect("Z theta");
        for (i, &r_it) in r_t.iter().enumerate() {
            r_data[i * t + p] = r_it;
        }
        chars.push(z_t);
    }

    // 1. Restricted IPCA recovers exact zero residual and exact subspace P_{Gamma_beta}.
    let panel_r = EquityPanel::with_characteristics(
        Matrix::from_vec(n, t, r_data.clone()).expect("R"),
        chars.clone(),
    )
    .expect("panel_r");
    let mut cfg_r = IpcaConfig::restricted(k);
    cfg_r.tol = 1e-13;
    let res_r = fit_ipca(&panel_r, &cfg_r).expect("fit restricted");
    assert!(res_r.converged);
    assert!((res_r.total_r2 - 1.0).abs() < 1e-12);
    assert!((res_r.managed_total_r2 - 1.0).abs() < 1e-12);
    let p_gb_true = projection_matrix(&gb_true);
    let p_gb_est = projection_matrix(&res_r.gamma_beta);
    assert!(p_gb_true.max_abs_diff(&p_gb_est).expect("P_Gb") < 1e-10);

    // 2. Add orthogonal Gamma_alpha: restricted misses alpha, unrestricted recovers total_r2 == 1.0 and exact Gamma_alpha.
    for (p, z_t) in chars.iter().enumerate() {
        let alpha_i = z_t.matvec(&ga_true).expect("z ga");
        for i in 0..n {
            r_data[i * t + p] += alpha_i[i];
        }
    }
    let panel_u =
        EquityPanel::with_characteristics(Matrix::from_vec(n, t, r_data).expect("R_u"), chars)
            .expect("panel_u");
    let res_r_miss = fit_ipca(&panel_u, &cfg_r).expect("restricted with alpha");
    assert!(res_r_miss.total_r2 < 1.0 - 1e-4);

    let mut cfg_u = IpcaConfig::unrestricted(k);
    cfg_u.tol = 1e-13;
    let res_u = fit_ipca(&panel_u, &cfg_u).expect("unrestricted");
    assert!(res_u.converged);
    assert!((res_u.total_r2 - 1.0).abs() < 1e-11);
    let ga_est = res_u.gamma_alpha.as_ref().expect("ga_est");
    assert!(max_abs_err(ga_est, &ga_true) < 1e-10);
}

#[test]
fn closed_form_giglio_xiu_omitted_factor_and_zero_beta_exact() {
    // Noiseless 3-factor economy where candidate G observes linear combinations
    // of factors 0 and 1, while factor 2 is completely omitted from G.
    let n = 40;
    let t = 50;
    let k = 3;
    let mut rng = Rng::seed_from_u64(707);

    let q_f = random_orthonormal(t, k, 808);
    // Construct zero-mean V with exact sample mean 0? No: add sample mean zero via centering.
    let mut v_rows = vec![0.0_f64; k * t];
    for j in 0..k {
        let col = q_f.col(j).expect("col");
        let mean = col.iter().sum::<f64>() / (t as f64);
        for p in 0..t {
            v_rows[j * t + p] = 0.05 * (col[p] - mean);
        }
    }
    let true_gamma = [0.009, -0.004, 0.007];
    let gamma0_true = 0.0025;
    let beta_data: Vec<f64> = (0..n * k).map(|_| rng.next_normal()).collect();
    let beta = Matrix::from_vec(n, k, beta_data).expect("beta");

    let mut r_data = vec![0.0_f64; n * t];
    for i in 0..n {
        for p in 0..t {
            let mut val = gamma0_true;
            for j in 0..k {
                val += beta.get(i, j).expect("b") * (true_gamma[j] + v_rows[j * t + p]);
            }
            r_data[i * t + p] = val;
        }
    }
    let returns = Matrix::from_vec(n, t, r_data).expect("R");

    // G = mu_g + eta * V where factor 2 has eta = 0 in G_1, and G_2 loads on factor 2.
    let eta = [[1.2, -0.5, 0.0], [0.3, 0.8, 1.5]];
    let true_lambda_g = [
        eta[0][0] * true_gamma[0] + eta[0][1] * true_gamma[1],
        eta[1][0] * true_gamma[0] + eta[1][1] * true_gamma[1] + eta[1][2] * true_gamma[2],
    ];
    let mut g_data = vec![0.0_f64; 2 * t];
    for c in 0..2 {
        for p in 0..t {
            let mut val = 0.01 * ((c + 1) as f64);
            for j in 0..k {
                val += eta[c][j] * v_rows[j * t + p];
            }
            g_data[c * t + p] = val;
        }
    }
    let g_both = Matrix::from_vec(2, t, g_data.clone()).expect("G_both");
    let g_only_first = Matrix::from_vec(1, t, g_data[..t].to_vec()).expect("G_1");

    let mut cfg = ThreePassConfig::new(k);
    cfg.include_zero_beta = true;
    let res_both = giglio_xiu_three_pass(&returns, &g_both, None, &cfg).expect("gx both");
    assert!(max_abs_err(&res_both.risk_premia, &true_lambda_g) < 1e-11);
    assert!((res_both.zero_beta_rate.expect("g0") - gamma0_true).abs() < 1e-11);
    assert!((res_both.cross_sectional_r2 - 1.0).abs() < 1e-12);
    for d in &res_both.diagnostics {
        assert!((d.r_squared - 1.0).abs() < 1e-12);
    }

    // Omitted-factor invariance: dropping G_2 leaves lambda_{G_1} untouched to < 1e-12!
    let res_one = giglio_xiu_three_pass(&returns, &g_only_first, None, &cfg).expect("gx one");
    assert!((res_one.risk_premia[0] - res_both.risk_premia[0]).abs() < 1e-12);
}

#[test]
fn closed_form_hlz_multiple_testing_and_haircut_sharpe() {
    // Exact hand-derived adjusted p-values for raw p = [0.001, 0.015, 0.04, 0.25], M = 4.
    let raw_p = [0.001, 0.015, 0.04, 0.25];
    let m = 4;
    let c_4 = 1.0 + 0.5 + 1.0 / 3.0 + 0.25;
    assert!((harmonic_number(m).expect("c4") - c_4).abs() < 1e-15);

    let bonf = adjust_p_values(&raw_p, MultipleTestingMethod::Bonferroni, None).expect("bonf");
    let holm = adjust_p_values(&raw_p, MultipleTestingMethod::Holm, None).expect("holm");
    let bh = adjust_p_values(&raw_p, MultipleTestingMethod::BenjaminiHochberg, None).expect("bh");
    let bhy = adjust_p_values(
        &raw_p,
        MultipleTestingMethod::BenjaminiHochbergYekutieli,
        None,
    )
    .expect("bhy");

    let exp_bonf = [0.004, 0.06, 0.16, 1.0];
    let exp_holm = [0.004, 0.045, 0.08, 0.25];
    // BH step-up from rank 4 down:
    // r4: 0.25*4/4 = 0.25; r3: min(0.25, 0.04*4/3=0.053333...); r2: min(..., 0.015*4/2=0.03); r1: 0.004
    let exp_bh = [0.004, 0.03, 0.04 * 4.0 / 3.0, 0.25];
    let exp_bhy: Vec<f64> = exp_bh.iter().map(|&p| (p * c_4).min(1.0)).collect();

    assert!(max_abs_err(&bonf, &exp_bonf) < 1e-14);
    assert!(max_abs_err(&holm, &exp_holm) < 1e-14);
    assert!(max_abs_err(&bh, &exp_bh) < 1e-14);
    assert!(max_abs_err(&bhy, &exp_bhy) < 1e-14);

    // Closed-form evaluate_factor_zoo from t-statistics matching raw_p exactly.
    let hyps: Vec<FactorHypothesis> = raw_p
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let t = -normal_inv_cdf(0.5 * p).expect("inv");
            FactorHypothesis::new(format!("F{i}"), t)
        })
        .collect();
    let zoo = evaluate_factor_zoo(&hyps, &MultipleTestingConfig::default()).expect("zoo");
    for (i, t) in zoo.tests.iter().enumerate() {
        assert!((t.raw_p_value - raw_p[i]).abs() < 1e-12);
        assert!((t.p_bonferroni - exp_bonf[i]).abs() < 1e-12);
        assert!((t.p_holm - exp_holm[i]).abs() < 1e-12);
        assert!((t.p_bh - exp_bh[i]).abs() < 1e-12);
        assert!((t.p_bhy - exp_bhy[i]).abs() < 1e-12);
    }

    // Closed-form BHY t-hurdles for M = 100, alpha = 0.05.
    let c_100 = harmonic_number(100).expect("c100");
    let hurdles =
        compute_t_hurdles(100, 0.05, TestDistribution::StandardNormal, true).expect("hurdles");
    let expected_bhy_first = -normal_inv_cdf(0.05 / (2.0 * 100.0 * c_100)).expect("inv1");
    let expected_bhy_last = -normal_inv_cdf(0.05 / (2.0 * c_100)).expect("inv_last");
    assert!((hurdles.bhy_first_t_hurdle - expected_bhy_first).abs() < 1e-12);
    assert!((hurdles.bhy_last_t_hurdle - expected_bhy_last).abs() < 1e-12);

    // Closed-form haircut Sharpe formula.
    let sr = 1.0_f64;
    let years = 25.0_f64;
    let rank = 2usize;
    let m_tests = 20usize;
    let hs = hlz_haircut_sharpe(sr, years, m_tests, rank).expect("hs");
    let t_obs = sr * years.sqrt(); // 5.0
    let p_raw = normal_two_sided_pvalue(t_obs).expect("p_raw");
    let c_20 = harmonic_number(m_tests).expect("c20");
    let p_bhy_expected = (p_raw * (m_tests as f64) * c_20 / (rank as f64)).min(1.0);
    let expected_sr_bhy = -normal_inv_cdf(0.5 * p_bhy_expected).expect("inv") / years.sqrt();
    assert!((hs.implied_t_stat - t_obs).abs() < 1e-14);
    assert!((hs.haircut_bhy - expected_sr_bhy).abs() < 1e-12);
}

#[test]
fn closed_form_barillas_shanken_schur_and_grs_formulas() {
    // Construct two orthogonal factors f1, f2 with exact known sample means and sample variances
    // using an orthonormal basis in R^T.
    let t = 40;
    let q = random_orthonormal(t, 4, 909);
    // Construct f1 (2 x T) and f2 (1 x T) with exact zero-mean orthonormal deviations + constant shifts.
    let center = |col_idx: usize| -> Vec<f64> {
        let col = q.col(col_idx).expect("col");
        let m = col.iter().sum::<f64>() / (t as f64);
        let centered: Vec<f64> = col.iter().map(|&v| v - m).collect();
        let norm = centered.iter().map(|v| v * v).sum::<f64>().sqrt();
        centered.into_iter().map(|v| v / norm).collect()
    };
    let u0 = center(0);
    let u1 = center(1);
    let u2 = center(2);

    // Note u0, u1, u2 have mean 0 and sum of squares 1, but re-orthonormalize via QR on [u0, u1, u2] for exact orthogonality.
    let u_mat = Matrix::from_vec(t, 3, {
        let mut d = vec![0.0_f64; t * 3];
        for p in 0..t {
            d[p * 3] = u0[p];
            d[p * 3 + 1] = u1[p];
            d[p * 3 + 2] = u2[p];
        }
        d
    })
    .expect("u_mat");
    let u_orth = qr_decompose(&u_mat).expect("qr").q;

    let mu = [0.006_f64, 0.004, 0.005];
    let sd = [0.04_f64, 0.03, 0.05];
    let build_row = |idx: usize| -> Vec<f64> {
        (0..t)
            .map(|p| mu[idx] + sd[idx] * (t as f64).sqrt() * u_orth.get(p, idx).expect("u"))
            .collect()
    };
    let r0 = build_row(0);
    let r1 = build_row(1);
    let r2 = build_row(2);

    let mut f1_data = Vec::with_capacity(2 * t);
    f1_data.extend_from_slice(&r0);
    f1_data.extend_from_slice(&r1);
    let f1 = Matrix::from_vec(2, t, f1_data).expect("f1");
    let f2 = Matrix::from_vec(1, t, r2).expect("f2");

    let cfg = SharpeTestConfig::default();
    let sh1 = squared_sharpe(&f1, &cfg).expect("sh1");
    let span = barillas_shanken_spanning_test(&f1, &f2, &cfg).expect("span");

    // Exact closed-form Sh^2(F1) = (mu0/sd0)^2 + (mu1/sd1)^2 (since orthogonal).
    let expected_sh1 = (mu[0] / sd[0]).powi(2) + (mu[1] / sd[1]).powi(2);
    let expected_delta = (mu[2] / sd[2]).powi(2);
    let expected_sh_comb = expected_sh1 + expected_delta;
    let expected_unbiased = ((t as f64 - 2.0 - 2.0) / (t as f64)) * expected_sh1 - 2.0 / (t as f64);
    let expected_grs = ((t as f64 - 2.0 - 1.0) / 1.0) * expected_delta / (1.0 + expected_sh1);

    assert!((sh1.sh2_sample - expected_sh1).abs() < 1e-12);
    assert!((sh1.sh2_unbiased.expect("unbiased") - expected_unbiased).abs() < 1e-12);
    assert!((span.sh2_benchmark - expected_sh1).abs() < 1e-12);
    assert!((span.sh2_combined - expected_sh_comb).abs() < 1e-12);
    assert!((span.delta_sh2 - expected_delta).abs() < 1e-12);
    assert!((span.grs_f_stat - expected_grs).abs() < 1e-11);
    assert!((span.grs_f_stat - span.alpha_t_ols[0].powi(2)).abs() < 1e-12);
    assert!(
        (span.wald_chi2_stat - (t as f64) * expected_delta / (1.0 + expected_sh1)).abs() < 1e-11
    );
}

#[test]
fn closed_form_special_functions_and_newey_west_weights() {
    // Gamma & Beta exact identities.
    assert!((ln_gamma(0.5).expect("g0.5") - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-14);
    assert!((beta_fn(2.0, 3.0).expect("B(2,3)") - 1.0 / 12.0).abs() < 1e-14);
    assert!(
        (regularized_gamma_p(1.0, 3.0).expect("P(1,3)") - (1.0 - (-3.0_f64).exp())).abs() < 1e-14
    );

    // Cauchy (Student-t df=1) closed-form CDF and inverse CDF.
    for &t_val in &[-4.0_f64, -1.0, 0.0, 0.5, 3.0] {
        let exact_cdf = 0.5 + t_val.atan() / std::f64::consts::PI;
        assert!((student_t_cdf(t_val, 1.0).expect("t1 cdf") - exact_cdf).abs() < 1e-13);
        let t_back = student_t_inv_cdf(exact_cdf, 1.0).expect("t1 inv");
        assert!((t_back - t_val).abs() < 1e-11);
    }

    // F(2, 2) closed-form CDF: x / (1 + x).
    for &x in &[0.1_f64, 1.0, 3.5, 12.0] {
        let exact_f = x / (1.0 + x);
        assert!((f_dist_cdf(x, 2.0, 2.0).expect("F(2,2)") - exact_f).abs() < 1e-13);
        assert!((f_dist_upper_tail(x, 2.0, 2.0).expect("F surv") - 1.0 / (1.0 + x)).abs() < 1e-13);
        let x_back = f_dist_inv_cdf(exact_f, 2.0, 2.0).expect("F inv");
        assert!((x_back - x).abs() < 1e-11);
    }

    // Chi2(2) exact CDF 1 - exp(-x/2) and inverse -2 ln(1 - p).
    for &p in &[0.05_f64, 0.5, 0.95, 0.999] {
        let exact_q = -2.0 * (1.0 - p).ln();
        assert!((chi2_inv_cdf(p, 2.0).expect("chi2 inv") - exact_q).abs() < 1e-12);
        assert!((chi2_cdf(exact_q, 2.0).expect("chi2 cdf") - p).abs() < 1e-13);
    }

    // Sheppard's bivariate normal orthant formula.
    for &rho in &[-0.99_f64, -0.5, 0.0, 0.5, 0.99] {
        let exact = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        assert!((bivariate_normal_cdf(0.0, 0.0, rho).expect("bvn") - exact).abs() < 1e-13);
    }

    // Closed-form Newey-West Bartlett covariance on deterministic 4-point series [-1, 1, -1, 1] with L=1.
    // gamma_0 = 1, gamma_1 = (1*(-1) + (-1)*1 + 1*(-1))/4 = -3/4, w_1 = 1 - 1/2 = 0.5 -> lrv = 1 + 2*0.5*(-3/4) = 0.25.
    let psi = Matrix::from_vec(1, 4, vec![-1.0, 1.0, -1.0, 1.0]).expect("psi");
    let nw = newey_west_cov(
        &psi,
        false,
        &HacConfig {
            kernel: HacKernel::Bartlett,
            max_lags: Some(1),
            small_sample_dof: false,
            dof_adjustment: 0,
        },
    )
    .expect("nw");
    assert!((nw.get(0, 0).expect("00") - 0.25).abs() < 1e-14);
}

#[test]
fn closed_form_linalg_tridiagonal_eigen_and_solvers() {
    // 3x3 symmetric tridiagonal matrix with diagonal 2 and off-diagonal -1:
    // eigenvalues = [2 + sqrt(2), 2, 2 - sqrt(2)].
    let a = Matrix::from_vec(
        3,
        3,
        vec![
            2.0, -1.0, 0.0, //
            -1.0, 2.0, -1.0, //
            0.0, -1.0, 2.0,
        ],
    )
    .expect("A");
    let expected_eigs = [
        2.0 + std::f64::consts::SQRT_2,
        2.0,
        2.0 - std::f64::consts::SQRT_2,
    ];
    let cfg = EigenConfig::default();
    let eig_j = symmetric_eigen_jacobi(&a, &cfg).expect("jacobi");
    let eig_l = symmetric_eigen_lanczos(&a, 3, &cfg).expect("lanczos");
    assert!(max_abs_err(&eig_j.eigenvalues, &expected_eigs) < 1e-13);
    assert!(max_abs_err(&eig_l.eigenvalues, &expected_eigs) < 1e-12);

    // Closed-form determinant = 4 -> log_det = ln(4).
    let chol = cholesky(&a).expect("chol");
    assert!((cholesky_log_det(&chol).expect("log_det") - 4.0_f64.ln()).abs() < 1e-13);

    // Closed-form inverse of tridiagonal [2,-1,0; -1,2,-1; 0,-1,2] is (1/4) * [3,2,1; 2,4,2; 1,2,3].
    let expected_inv = Matrix::from_vec(
        3,
        3,
        vec![
            0.75, 0.5, 0.25, //
            0.5, 1.0, 0.5, //
            0.25, 0.5, 0.75,
        ],
    )
    .expect("exp_inv");
    let inv_c = cholesky_inverse(&chol).expect("chol inv");
    let inv_lu = matrix_inverse(&a).expect("lu inv");
    assert!(inv_c.max_abs_diff(&expected_inv).expect("diff") < 1e-13);
    assert!(inv_lu.max_abs_diff(&expected_inv).expect("diff") < 1e-13);

    // Closed-form Ridge solution: (X'X + lambda I)^{-1} X' y for X = I_2, y = [3, -6].
    let x_id = Matrix::identity(2);
    let y_vec = Matrix::from_col_vec(vec![3.0, -6.0]).expect("y");
    let b_ridge_all = ridge_solve(&x_id, &y_vec, 2.0, false).expect("ridge all");
    assert!((b_ridge_all.get(0, 0).expect("0") - 1.0).abs() < 1e-13);
    assert!((b_ridge_all.get(1, 0).expect("1") + 2.0).abs() < 1e-13);
    let b_ridge_unpen0 = ridge_solve(&x_id, &y_vec, 2.0, true).expect("ridge unpen0");
    assert!((b_ridge_unpen0.get(0, 0).expect("0") - 3.0).abs() < 1e-13);
    assert!((b_ridge_unpen0.get(1, 0).expect("1") + 2.0).abs() < 1e-13);
}

#[test]
fn closed_form_neumaier_welford_and_log_sum_exp() {
    // Classic Kahan/Neumaier cancellation: 1 + 1e16 - 1e16 + 2 = 3.0.
    let vals = [1.0, 1e16, -1e16, 2.0];
    assert!((neumaier_sum(&vals) - 3.0).abs() < 1e-14);

    // Shifted Welford variance invariance: 1e9 + {1, 2, 3, 4, 5}.
    let mut w = WelfordStats::new();
    for x in [1.0, 2.0, 3.0, 4.0, 5.0] {
        w.update(1e9 + x).expect("update");
    }
    assert!((w.mean().expect("mean") - (1e9 + 3.0)).abs() < 1e-12);
    assert!((w.variance_mle().expect("var_mle") - 2.0).abs() < 1e-12);
    assert!((w.variance_unbiased().expect("var_u") - 2.5).abs() < 1e-12);

    // log_sum_exp avoids underflow at -1000 and overflow at +1000.
    let lse_low = log_sum_exp(&[-1000.0, -1000.0]).expect("lse_low");
    assert!((lse_low - (-1000.0 + 2.0_f64.ln())).abs() < 1e-13);
    let lse_mid = log_sum_exp(&[-100.0, -100.0 + 2.0_f64.ln()]).expect("lse_mid");
    assert!((lse_mid - (-100.0 + 3.0_f64.ln())).abs() < 1e-13);
    let lse_high = log_sum_exp(&[1000.0, 1000.0]).expect("lse_high");
    assert!((lse_high - (1000.0 + 2.0_f64.ln())).abs() < 1e-13);
}

// ============================================================================
// 2. FINITE-DIFFERENCE GRADIENT / JACOBIAN / HESSIAN VERIFICATION
// ============================================================================

#[test]
fn finite_diff_bfgs_quadratic_gradient_and_hessian() {
    // f(x) = 0.5 x' A x - b' x with SPD A and known exact minimizer x* = A^{-1} b.
    let a = Matrix::from_vec(
        3,
        3,
        vec![
            4.0, 1.0, -0.5, //
            1.0, 3.0, 0.5, //
            -0.5, 0.5, 2.5,
        ],
    )
    .expect("A");
    let b = [1.5_f64, -2.0, 3.25];
    let x_true = lu_solve(&a, &Matrix::from_col_vec(b.to_vec()).expect("b"))
        .expect("solve")
        .as_slice()
        .to_vec();

    let eval_f = |x: &[f64]| -> f64 {
        let ax = a.matvec(x).expect("Ax");
        let xax: f64 = x.iter().zip(ax.iter()).map(|(xi, axi)| xi * axi).sum();
        let bx: f64 = x.iter().zip(b.iter()).map(|(xi, bi)| xi * bi).sum();
        0.5 * xax - bx
    };
    let eval_grad = |x: &[f64]| -> Vec<f64> {
        let ax = a.matvec(x).expect("Ax");
        ax.iter().zip(b.iter()).map(|(axi, bi)| axi - bi).collect()
    };

    // Verify analytical gradient at arbitrary point via central finite differences.
    let probe = [0.7, -1.1, 0.4];
    let fd_grad = finite_diff_gradient(&probe, 1e-6, eval_f);
    assert!(max_abs_err(&eval_grad(&probe), &fd_grad) < 1e-9);

    // Verify analytical Hessian A via central finite differences of gradient.
    let h = 1e-6;
    for j in 0..3 {
        let mut xp = probe;
        let mut xm = probe;
        xp[j] += h;
        xm[j] -= h;
        let gp = eval_grad(&xp);
        let gm = eval_grad(&xm);
        for i in 0..3 {
            let hess_ij = (gp[i] - gm[i]) / (2.0 * h);
            assert!((hess_ij - a.get(i, j).expect("A_ij")).abs() < 1e-9);
        }
    }

    // Run bfgs_minimize and verify exact solution + zero FD gradient at minimizer.
    let res = bfgs_minimize(
        &[2.0, 2.0, -2.0],
        &BfgsConfig {
            grad_tol: 1e-12,
            max_iter: 100,
        },
        |x| Ok((eval_f(x), eval_grad(x))),
    )
    .expect("bfgs");
    assert!(res.converged);
    assert!(max_abs_err(&res.minimizer, &x_true) < 1e-10);
    let fd_opt = finite_diff_gradient(&res.minimizer, 1e-6, eval_f);
    assert!(fd_opt.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-9);
}

#[test]
fn finite_diff_bfgs_gaussian_mle_and_logit_gradients() {
    // 1. Gaussian MLE parameterized by (mu, log_sigma):
    // nll(mu, log_s) = n * log_s + 0.5 * exp(-2*log_s) * sum (x_i - mu)^2.
    let data = [1.2, 2.5, 1.8, 3.1, 2.0, 2.7, 1.4, 2.9];
    let n = data.len() as f64;
    let exact_mu = data.iter().sum::<f64>() / n;
    let exact_var = data.iter().map(|&x| (x - exact_mu).powi(2)).sum::<f64>() / n;

    let nll_gauss = |theta: &[f64]| -> f64 {
        let mu = theta[0];
        let ls = theta[1];
        let inv_var = (-2.0 * ls).exp();
        let ss: f64 = data.iter().map(|&x| (x - mu).powi(2)).sum();
        n * ls + 0.5 * inv_var * ss
    };
    let grad_gauss = |theta: &[f64]| -> Vec<f64> {
        let mu = theta[0];
        let ls = theta[1];
        let inv_var = (-2.0 * ls).exp();
        let sum_diff: f64 = data.iter().map(|&x| x - mu).sum();
        let ss: f64 = data.iter().map(|&x| (x - mu).powi(2)).sum();
        vec![-inv_var * sum_diff, n - inv_var * ss]
    };

    let probe = [exact_mu + 0.5, 0.3];
    let fd_g = finite_diff_gradient(&probe, 1e-6, nll_gauss);
    assert!(max_abs_err(&grad_gauss(&probe), &fd_g) < 1e-9);

    let mle = bfgs_minimize(
        &probe,
        &BfgsConfig {
            grad_tol: 1e-10,
            max_iter: 300,
        },
        |th| Ok((nll_gauss(th), grad_gauss(th))),
    )
    .expect("gauss mle");
    assert!(mle.converged, "grad_inf_norm={}", mle.grad_inf_norm);
    assert!((mle.minimizer[0] - exact_mu).abs() < 1e-10);
    assert!(((2.0 * mle.minimizer[1]).exp() - exact_var).abs() < 1e-10);

    // 2. Logistic regression ridge-regularized negative log-likelihood in 3D.
    let x_mat = Matrix::from_vec(
        6,
        3,
        vec![
            1.0, -1.2, 0.5, //
            1.0, -0.4, -0.8, //
            1.0, 0.2, 1.1, //
            1.0, 0.9, -0.3, //
            1.0, 1.5, 0.7, //
            1.0, -0.9, 1.4,
        ],
    )
    .expect("X");
    let y_bin = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
    let lam = 0.1_f64;

    let logit_nll = |w: &[f64]| -> f64 {
        let mut loss = 0.5 * lam * w.iter().map(|v| v * v).sum::<f64>();
        for (i, &y_i) in y_bin.iter().enumerate() {
            let row = x_mat.row(i).expect("row");
            let eta: f64 = row.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
            let log1p_exp = if eta > 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            loss += log1p_exp - y_i * eta;
        }
        loss
    };
    let logit_grad = |w: &[f64]| -> Vec<f64> {
        let mut g: Vec<f64> = w.iter().map(|v| lam * v).collect();
        for (i, &y_i) in y_bin.iter().enumerate() {
            let row = x_mat.row(i).expect("row");
            let eta: f64 = row.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
            let prob = 1.0 / (1.0 + (-eta).exp());
            let err = prob - y_i;
            for j in 0..3 {
                g[j] += err * row[j];
            }
        }
        g
    };

    let w_probe = [0.25, -0.4, 0.6];
    let fd_logit = finite_diff_gradient(&w_probe, 1e-6, logit_nll);
    assert!(max_abs_err(&logit_grad(&w_probe), &fd_logit) < 1e-9);

    let logit_res = bfgs_minimize(
        &[0.0, 0.0, 0.0],
        &BfgsConfig {
            grad_tol: 1e-10,
            max_iter: 400,
        },
        |w| Ok((logit_nll(w), logit_grad(w))),
    )
    .expect("logit bfgs");
    assert!(
        logit_res.converged,
        "grad_inf_norm={}",
        logit_res.grad_inf_norm
    );
    let fd_opt = finite_diff_gradient(&logit_res.minimizer, 1e-6, logit_nll);
    assert!(fd_opt.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-9);
}

#[test]
fn finite_diff_ipca_als_first_order_optimality() {
    // Verify analytical gradients of the IPCA panel objective
    // Q(Gamma_alpha, Gamma_beta, F) = sum_{i,t} (r_{i,t} - z_{i,t}' (Gamma_alpha + Gamma_beta f_t))^2
    // against central finite differences AND verify they vanish at the converged ALS solution.
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 25,
        n_periods: 20,
        n_characteristics: 4,
        n_factors: 2,
        seed: 7777,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let panel = &sim.panel;
    let n = panel.n_assets();
    let t = panel.n_periods();
    let l = panel.n_characteristics().expect("L");
    let k = 2;
    let chars = panel.characteristics.as_ref().expect("chars");

    let mut cfg = IpcaConfig::unrestricted(k);
    cfg.tol = 1e-13;
    cfg.max_iter = 5000;
    let res = fit_ipca(panel, &cfg).expect("ipca");
    assert!(res.converged);

    let ipca_obj = |ga: &[f64], gb: &[f64], f: &[f64]| -> f64 {
        let mut ss = 0.0_f64;
        for (p, z_t) in chars.iter().enumerate() {
            let mut theta_t = ga.to_vec();
            for j in 0..k {
                let f_jp = f[j * t + p];
                for c in 0..l {
                    theta_t[c] += gb[c * k + j] * f_jp;
                }
            }
            let r_hat = z_t.matvec(&theta_t).expect("Z theta");
            for (i, &rh) in r_hat.iter().enumerate() {
                let e = panel.returns.get(i, p).expect("r") - rh;
                ss += e * e;
            }
        }
        ss
    };

    let ipca_grads = |ga: &[f64], gb: &[f64], f: &[f64]| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut g_ga = vec![0.0_f64; l];
        let mut g_gb = vec![0.0_f64; l * k];
        let mut g_f = vec![0.0_f64; k * t];
        for (p, z_t) in chars.iter().enumerate() {
            let mut theta_t = ga.to_vec();
            for j in 0..k {
                let f_jp = f[j * t + p];
                for c in 0..l {
                    theta_t[c] += gb[c * k + j] * f_jp;
                }
            }
            let r_hat = z_t.matvec(&theta_t).expect("Z theta");
            let mut resid = vec![0.0_f64; n];
            for i in 0..n {
                resid[i] = r_hat[i] - panel.returns.get(i, p).expect("r");
            }
            // Z_t' * resid
            let ztr = z_t.transpose().matvec(&resid).expect("Z'e");
            for c in 0..l {
                g_ga[c] += 2.0 * ztr[c];
                for j in 0..k {
                    g_gb[c * k + j] += 2.0 * ztr[c] * f[j * t + p];
                    g_f[j * t + p] += 2.0 * ztr[c] * gb[c * k + j];
                }
            }
        }
        (g_ga, g_gb, g_f)
    };

    // 1. Check analytical gradients vs central finite differences at perturbed parameters.
    let ga_opt = res.gamma_alpha.as_ref().expect("ga");
    let gb_opt = res.gamma_beta.as_slice();
    let f_opt = res.factors.as_slice();

    let mut ga_pert = ga_opt.clone();
    ga_pert[0] += 0.05;
    let mut gb_pert = gb_opt.to_vec();
    gb_pert[1] -= 0.03;
    let mut f_pert = f_opt.to_vec();
    f_pert[0] += 0.02;

    let (ana_ga, ana_gb, ana_f) = ipca_grads(&ga_pert, &gb_pert, &f_pert);
    let fd_ga = finite_diff_gradient(&ga_pert, 1e-6, |g| ipca_obj(g, &gb_pert, &f_pert));
    let fd_gb = finite_diff_gradient(&gb_pert, 1e-6, |g| ipca_obj(&ga_pert, g, &f_pert));
    let fd_f = finite_diff_gradient(&f_pert, 1e-6, |fv| ipca_obj(&ga_pert, &gb_pert, fv));
    assert!(max_abs_err(&ana_ga, &fd_ga) < 1e-8);
    assert!(max_abs_err(&ana_gb, &fd_gb) < 1e-8);
    assert!(max_abs_err(&ana_f, &fd_f) < 1e-8);

    // 2. At the converged IPCA optimum, all three gradients vanish!
    let (opt_ga, opt_gb, opt_f) = ipca_grads(ga_opt, gb_opt, f_opt);
    let max_opt_grad = opt_ga
        .iter()
        .chain(opt_gb.iter())
        .chain(opt_f.iter())
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(max_opt_grad < 1e-8, "max_opt_grad={max_opt_grad}");
}

#[test]
fn finite_diff_sharpe_tangency_optimality_and_jacobian() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 20,
        n_periods: 60,
        n_characteristics: 4,
        n_factors: 3,
        seed: 2026,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let sh = squared_sharpe(&sim.true_factors, &SharpeTestConfig::default()).expect("sh");
    let mu = &sh.mean_returns;
    let sigma = &sh.cov_mle;

    let neg_sh2 = |w: &[f64]| -> f64 {
        let wm: f64 = w.iter().zip(mu.iter()).map(|(a, b)| a * b).sum();
        let sw = sigma.matvec(w).expect("Sw");
        let wsw: f64 = w.iter().zip(sw.iter()).map(|(a, b)| a * b).sum();
        -(wm * wm) / wsw
    };
    let grad_neg_sh2 = |w: &[f64]| -> Vec<f64> {
        let wm: f64 = w.iter().zip(mu.iter()).map(|(a, b)| a * b).sum();
        let sw = sigma.matvec(w).expect("Sw");
        let wsw: f64 = w.iter().zip(sw.iter()).map(|(a, b)| a * b).sum();
        (0..w.len())
            .map(|i| -2.0 * wm * (mu[i] * wsw - wm * sw[i]) / (wsw * wsw))
            .collect()
    };

    // Check analytical gradient against finite differences away from optimum.
    let w_probe = [0.5, -0.3, 0.8];
    let fd = finite_diff_gradient(&w_probe, 1e-6, neg_sh2);
    assert!(max_abs_err(&grad_neg_sh2(&w_probe), &fd) < 1e-8);

    // At tangency_weights, objective equals -sh2_sample and gradient vanishes.
    assert!((neg_sh2(&sh.tangency_weights) + sh.sh2_sample).abs() < 1e-12);
    let fd_opt = finite_diff_gradient(&sh.tangency_weights, 1e-6, neg_sh2);
    assert!(fd_opt.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-9);

    // Analytical Jacobian of Sh^2(mu, Sigma) w.r.t. mu is 2 * Sigma^{-1} * mu.
    let sigma_inv = matrix_inverse(sigma).expect("Sigma^-1");
    let jac_exact = sigma_inv
        .matvec(mu)
        .expect("S^-1 mu")
        .into_iter()
        .map(|v| 2.0 * v)
        .collect::<Vec<_>>();
    let jac_fd = finite_diff_gradient(mu, 1e-6, |m| {
        let sm = sigma_inv.matvec(m).expect("S^-1 m");
        m.iter().zip(sm.iter()).map(|(a, b)| a * b).sum()
    });
    assert!(max_abs_err(&jac_exact, &jac_fd) < 1e-8);
}

#[test]
fn finite_diff_distribution_cdfs_equal_analytical_pdfs() {
    let h = 1e-6;
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();

    // 1. Standard normal PDF.
    for &z in &[-2.5, -0.7, 0.0, 1.3, 2.8] {
        let fd = (normal_cdf(z + h).expect("p") - normal_cdf(z - h).expect("m")) / (2.0 * h);
        let pdf = inv_sqrt_2pi * (-0.5 * z * z).exp();
        assert!((fd - pdf).abs() < 1e-9, "normal z={z}: fd={fd}, pdf={pdf}");
    }

    // 2. Student-t PDF.
    for &(t_val, df) in &[(-1.5, 3.0), (0.4, 5.0), (2.2, 12.0)] {
        let fd = (student_t_cdf(t_val + h, df).expect("p")
            - student_t_cdf(t_val - h, df).expect("m"))
            / (2.0 * h);
        let c = (ln_gamma(0.5 * (df + 1.0)).expect("g1")
            - ln_gamma(0.5 * df).expect("g2")
            - 0.5 * (df * std::f64::consts::PI).ln())
        .exp();
        let pdf = c * (1.0 + t_val * t_val / df).powf(-0.5 * (df + 1.0));
        assert!(
            (fd - pdf).abs() < 1e-9,
            "t=({t_val},{df}): fd={fd}, pdf={pdf}"
        );
    }

    // 3. Chi-squared PDF.
    for &(x, df) in &[(0.8, 4.0), (5.0, 5.0), (11.2, 9.0)] {
        let fd = (chi2_cdf(x + h, df).expect("p") - chi2_cdf(x - h, df).expect("m")) / (2.0 * h);
        let half_k = 0.5 * df;
        let ln_pdf = (half_k - 1.0) * x.ln()
            - 0.5 * x
            - half_k * 2.0_f64.ln()
            - ln_gamma(half_k).expect("g");
        let pdf = ln_pdf.exp();
        assert!(
            (fd - pdf).abs() < 1e-9,
            "chi2=({x},{df}): fd={fd}, pdf={pdf}"
        );
    }

    // 4. F-distribution PDF.
    for &(x, d1, d2) in &[(0.6, 3.0, 10.0), (2.4, 5.0, 20.0)] {
        let fd = (f_dist_cdf(x + h, d1, d2).expect("p") - f_dist_cdf(x - h, d1, d2).expect("m"))
            / (2.0 * h);
        let ln_b = ln_gamma(0.5 * d1).expect("g1") + ln_gamma(0.5 * d2).expect("g2")
            - ln_gamma(0.5 * (d1 + d2)).expect("g12");
        let ln_pdf = 0.5 * d1 * (d1 / d2).ln() + (0.5 * d1 - 1.0) * x.ln()
            - 0.5 * (d1 + d2) * (1.0 + d1 * x / d2).ln()
            - ln_b;
        let pdf = ln_pdf.exp();
        assert!(
            (fd - pdf).abs() < 1e-9,
            "F=({x},{d1},{d2}): fd={fd}, pdf={pdf}"
        );
    }

    // 5. Bivariate normal partial derivative d/dx Phi_2(x, y; rho) = phi(x) * Phi((y - rho*x)/sqrt(1-rho^2)).
    for &(x, y, rho) in &[(0.4, -0.3, 0.6), (-1.1, 0.8, -0.75)] {
        let fd = (bivariate_normal_cdf(x + h, y, rho).expect("p")
            - bivariate_normal_cdf(x - h, y, rho).expect("m"))
            / (2.0 * h);
        let cond = normal_cdf((y - rho * x) / (1.0 - rho * rho).sqrt()).expect("cond");
        let exact = inv_sqrt_2pi * (-0.5 * x * x).exp() * cond;
        assert!((fd - exact).abs() < 1e-9);
    }
}

#[test]
fn finite_diff_giglio_xiu_and_pca_gradient_jacobians() {
    // Verify sensitivity of Giglio-Xiu Pass 2 + Pass 3 risk premia w.r.t. a mean shift in test-asset returns
    // matches the exact OLS Jacobian J_lambda = eta * (beta' beta)^{-1} beta' via central finite differences!
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 30,
        n_periods: 40,
        n_characteristics: 4,
        n_factors: 2,
        seed: 5150,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let n = sim.panel.n_assets();
    let t = sim.panel.n_periods();
    let cfg = ThreePassConfig::new(2);
    let base =
        giglio_xiu_three_pass(&sim.panel.returns, &sim.candidate_factors, None, &cfg).expect("gx");

    // Adding delta * e_i to every period t of asset i shifts r_bar by delta * e_i without changing demeaned R - r_bar!
    // Hence Pass 1 loadings beta and Pass 3 eta are invariant, and exact d(lambda_g)/d(r_bar_i) = eta * (beta' beta)^{-1} beta'[i, :].
    let btb_inv = matrix_inverse(
        &matmul(
            &base.latent_loadings.transpose(),
            &base.latent_loadings,
            false,
        )
        .expect("B'B"),
    )
    .expect("(B'B)^-1");
    let eta_btb_inv = matmul(&base.eta_matrix, &btb_inv, false).expect("eta (B'B)^-1");
    let jacobian = matmul(&eta_btb_inv, &base.latent_loadings.transpose(), false).expect("J");

    let h = 1e-6;
    for asset_i in [0, 7, 19] {
        let mut r_plus = sim.panel.returns.clone();
        let mut r_minus = sim.panel.returns.clone();
        for p in 0..t {
            let v = sim.panel.returns.get(asset_i, p).expect("r");
            r_plus.set(asset_i, p, v + h).expect("set+");
            r_minus.set(asset_i, p, v - h).expect("set-");
        }
        let gx_p = giglio_xiu_three_pass(&r_plus, &sim.candidate_factors, None, &cfg).expect("gx+");
        let gx_m =
            giglio_xiu_three_pass(&r_minus, &sim.candidate_factors, None, &cfg).expect("gx-");
        for d in 0..sim.candidate_factors.nrows() {
            let fd_ij = (gx_p.risk_premia[d] - gx_m.risk_premia[d]) / (2.0 * h);
            let exact_ij = jacobian.get(d, asset_i).expect("J_di");
            assert!(
                (fd_ij - exact_ij).abs() < 1e-9,
                "d={d}, i={asset_i}: fd={fd_ij}, exact={exact_ij}"
            );
        }
    }
    let _ = n;
}

// ============================================================================
// 3. MONTE CARLO UNBIASEDNESS & CONFIDENCE-INTERVAL COVERAGE
// ============================================================================

#[test]
fn mc_giglio_xiu_unbiasedness_and_ci_coverage() {
    let n_rep = 80usize;
    let n = 80usize;
    let t = 180usize;
    let k = 3usize;
    let true_gamma = [0.008_f64, 0.005, 0.004];
    let vols = [0.055_f64, 0.042, 0.032];
    let eta = [1.0_f64, 0.4, 0.0]; // factor 2 omitted from observed G!
    let true_lambda = eta[0] * true_gamma[0] + eta[1] * true_gamma[1];

    let mut rng = Rng::seed_from_u64(424_242);
    let mut estimates = Vec::with_capacity(n_rep);
    let mut covered = 0usize;
    let cfg = ThreePassConfig::new(k);

    for _ in 0..n_rep {
        let beta =
            Matrix::from_vec(n, k, (0..n * k).map(|_| rng.next_normal()).collect()).expect("beta");
        let mut v_data = vec![0.0_f64; k * t];
        let mut f_data = vec![0.0_f64; k * t];
        for j in 0..k {
            for p in 0..t {
                let v = vols[j] * rng.next_normal();
                v_data[j * t + p] = v;
                f_data[j * t + p] = true_gamma[j] + v;
            }
        }
        let common = matmul(&beta, &Matrix::from_vec(k, t, f_data).expect("F"), false).expect("BF");
        let r_data: Vec<f64> = common
            .as_slice()
            .iter()
            .map(|&v| v + 0.03 * rng.next_normal())
            .collect();
        let returns = Matrix::from_vec(n, t, r_data).expect("R");

        let g_data: Vec<f64> = (0..t)
            .map(|p| {
                true_lambda
                    + eta[0] * v_data[p]
                    + eta[1] * v_data[t + p]
                    + 0.025 * rng.next_normal()
            })
            .collect();
        let g = Matrix::from_vec(1, t, g_data).expect("G");

        let res = giglio_xiu_three_pass(&returns, &g, None, &cfg).expect("gx");
        let est = res.risk_premia[0];
        let se = res.diagnostics[0].std_error_iid;
        estimates.push(est);
        if (est - true_lambda).abs() <= 1.959_963_984_540_054 * se {
            covered += 1;
        }
    }

    let mean_est = estimates.iter().sum::<f64>() / (n_rep as f64);
    let var_est = estimates
        .iter()
        .map(|&e| (e - mean_est).powi(2))
        .sum::<f64>()
        / ((n_rep - 1) as f64);
    let mc_se = (var_est / (n_rep as f64)).sqrt();
    let coverage = (covered as f64) / (n_rep as f64);

    assert!(
        (mean_est - true_lambda).abs() < 3.5 * mc_se,
        "bias check failed: mean={mean_est}, true={true_lambda}, mc_se={mc_se}"
    );
    assert!(
        (0.87..=1.0).contains(&coverage),
        "95% CI coverage out of expected Monte Carlo band: {coverage}"
    );
}

#[test]
fn mc_barillas_shanken_unbiased_sh2_and_grs_size() {
    let n_rep = 200usize;
    let t = 60usize;
    let k1 = 2usize;
    let k2 = 2usize;
    let mu1 = [0.006_f64, 0.004];
    let sd1 = [0.04_f64, 0.03];
    let true_sh2 = (mu1[0] / sd1[0]).powi(2) + (mu1[1] / sd1[1]).powi(2);

    let mut rng = Rng::seed_from_u64(314_159);
    let cfg = SharpeTestConfig::default();
    let mut sum_sample = 0.0;
    let mut sum_unbiased = 0.0;
    let mut sq_unbiased = 0.0;
    let mut rejections = 0usize;

    for _ in 0..n_rep {
        let mut f1_data = vec![0.0_f64; k1 * t];
        for p in 0..t {
            f1_data[p] = mu1[0] + sd1[0] * rng.next_normal();
            f1_data[t + p] = mu1[1] + sd1[1] * rng.next_normal();
        }
        let f1 = Matrix::from_vec(k1, t, f1_data.clone()).expect("f1");
        // Under H_0: alpha = 0 -> f2 = B f1 + eps (zero intercept).
        let mut f2_data = vec![0.0_f64; k2 * t];
        for p in 0..t {
            f2_data[p] = 0.7 * f1_data[p] - 0.3 * f1_data[t + p] + 0.025 * rng.next_normal();
            f2_data[t + p] = -0.2 * f1_data[p] + 0.8 * f1_data[t + p] + 0.03 * rng.next_normal();
        }
        let f2 = Matrix::from_vec(k2, t, f2_data).expect("f2");

        let sh = squared_sharpe(&f1, &cfg).expect("sh");
        let u = sh.sh2_unbiased.expect("unbiased");
        sum_sample += sh.sh2_sample;
        sum_unbiased += u;
        sq_unbiased += u * u;

        let span = barillas_shanken_spanning_test(&f1, &f2, &cfg).expect("span");
        if span.p_value <= 0.05 {
            rejections += 1;
        }
    }

    let mean_sample = sum_sample / (n_rep as f64);
    let mean_unbiased = sum_unbiased / (n_rep as f64);
    let mc_var = (sq_unbiased / (n_rep as f64) - mean_unbiased * mean_unbiased).max(1e-12);
    let mc_se = (mc_var / (n_rep as f64)).sqrt();

    assert!(mean_sample > mean_unbiased);
    assert!(
        (mean_unbiased - true_sh2).abs() < 3.5 * mc_se,
        "unbiased={mean_unbiased}, true={true_sh2}, mc_se={mc_se}"
    );
    let rejection_rate = (rejections as f64) / (n_rep as f64);
    assert!(
        (0.015..=0.10).contains(&rejection_rate),
        "GRS null size out of band: {rejection_rate}"
    );
}

#[test]
fn mc_hlz_fwer_and_fdr_control_under_global_null() {
    let n_rep = 200usize;
    let m = 40usize;
    let t = 120usize;
    let mut rng = Rng::seed_from_u64(88_888);
    let cfg = MultipleTestingConfig::default();

    let mut bonf_fwer = 0usize;
    let mut holm_fwer = 0usize;
    let mut bhy_fdr_sum = 0.0;

    for _ in 0..n_rep {
        // Correlated null factors via common zero-mean shock + idiosyncratic noise.
        let common: Vec<f64> = (0..t).map(|_| rng.next_normal()).collect();
        let mut hyps = Vec::with_capacity(m);
        for j in 0..m {
            let mut w = WelfordStats::new();
            for &c in &common {
                let x = 0.5 * c + (0.75_f64).sqrt() * rng.next_normal();
                w.update(x).expect("upd");
            }
            let mean = w.mean().expect("m");
            let se = (w.variance_unbiased().expect("v") / (t as f64)).sqrt();
            hyps.push(FactorHypothesis::with_df(
                format!("N{j}"),
                mean / se,
                (t - 1) as f64,
            ));
        }
        let res = evaluate_factor_zoo(&hyps, &cfg).expect("zoo");
        if res.n_rejected_bonferroni > 0 {
            bonf_fwer += 1;
        }
        if res.n_rejected_holm > 0 {
            holm_fwer += 1;
        }
        if res.n_rejected_bhy > 0 {
            bhy_fdr_sum += 1.0;
        }
    }

    assert!((bonf_fwer as f64) / (n_rep as f64) <= 0.085);
    assert!((holm_fwer as f64) / (n_rep as f64) <= 0.085);
    assert!(bhy_fdr_sum / (n_rep as f64) <= 0.065);
}

#[test]
fn mc_pca_factor_premia_magnitude_unbiasedness() {
    // 1-factor economy with known risk premium gamma > 0: check PCA-estimated factor premia
    // mean magnitude tracks true gamma * sqrt(Var(f_t))^{-1} (normalized factor Sharpe).
    let n_rep = 100usize;
    let n = 40usize;
    let t = 150usize;
    let mut rng = Rng::seed_from_u64(654_321);
    let true_sr = 0.25_f64;
    let vol = 0.04_f64;
    let true_gamma = true_sr * vol;
    let mut srs = Vec::with_capacity(n_rep);

    for _ in 0..n_rep {
        let lam: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();
        let f: Vec<f64> = (0..t)
            .map(|_| true_gamma + vol * rng.next_normal())
            .collect();
        let mut r = vec![0.0_f64; n * t];
        for i in 0..n {
            for p in 0..t {
                r[i * t + p] = lam[i] * f[p] + 0.02 * rng.next_normal();
            }
        }
        let panel = EquityPanel::from_returns(Matrix::from_vec(n, t, r).expect("R")).expect("p");
        let pca = asymptotic_pca(&panel, &PcaConfig::new(1)).expect("pca");
        // Align sign with true loading vector.
        let dot_lam: f64 = lam
            .iter()
            .enumerate()
            .map(|(i, &l)| l * pca.loadings.get(i, 0).expect("l"))
            .sum();
        let sign = if dot_lam >= 0.0 { 1.0 } else { -1.0 };
        let prem = pca_factor_premia_inference(&pca.factors, &HacConfig::default()).expect("prem");
        // Since (1/T) sum f_hat^2 = 1, mean(f_hat) estimates E[f]/sqrt(E[f^2]) ~= SR / sqrt(1 + SR^2).
        srs.push(sign * prem[0].mean);
    }

    let expected = true_sr / (1.0 + true_sr * true_sr).sqrt();
    let mean_sr = srs.iter().sum::<f64>() / (n_rep as f64);
    let var_sr = srs.iter().map(|&s| (s - mean_sr).powi(2)).sum::<f64>() / ((n_rep - 1) as f64);
    let se_mc = (var_sr / (n_rep as f64)).sqrt();
    assert!(
        (mean_sr - expected).abs() < 3.5 * se_mc,
        "mean={mean_sr}, expected={expected}, se={se_mc}"
    );
}

// ============================================================================
// 4. NUMERICAL INVARIANCE TESTS (SCALING, PERMUTATION, MULTI-THREAD DETERMINISM)
// ============================================================================

#[test]
fn invariance_scaling_across_all_estimators() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 30,
        n_periods: 36,
        n_characteristics: 5,
        n_factors: 3,
        seed: 1212,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let scale_c = 7.5_f64;

    let r_scaled = sim.panel.returns.scale(scale_c).expect("scale R");
    let panel_scaled = EquityPanel::with_characteristics(
        r_scaled.clone(),
        sim.panel.characteristics.clone().expect("chars"),
    )
    .expect("panel scaled");

    // 1. PCA scaling invariance: eigenvalues scale by c^2, R^2 and IC factor counts invariant.
    let mut pca_cfg = PcaConfig::new(3);
    pca_cfg.max_factors_ic = Some(6);
    let pca1 = asymptotic_pca(&sim.panel, &pca_cfg).expect("pca1");
    let pca2 = asymptotic_pca(&panel_scaled, &pca_cfg).expect("pca2");
    let eig1_scaled: Vec<f64> = pca1
        .eigenvalues
        .iter()
        .map(|&v| v * scale_c * scale_c)
        .collect();
    assert!(max_abs_err(&eig1_scaled, &pca2.eigenvalues) < 1e-11);
    assert!((pca1.total_r2 - pca2.total_r2).abs() < 1e-13);
    let ic1 = pca1.information_criteria.expect("ic1");
    let ic2 = pca2.information_criteria.expect("ic2");
    assert_eq!(ic1.k_opt_ic1, ic2.k_opt_ic1);
    assert_eq!(ic1.k_opt_er, ic2.k_opt_er);

    // 2. IPCA scaling invariance: Gamma_beta, total_r2, predictive_r2 invariant; factors scale by c.
    let ipca1 = fit_ipca(&sim.panel, &IpcaConfig::restricted(3)).expect("ipca1");
    let ipca2 = fit_ipca(&panel_scaled, &IpcaConfig::restricted(3)).expect("ipca2");
    assert!((ipca1.total_r2 - ipca2.total_r2).abs() < 1e-11);
    assert!((ipca1.predictive_r2 - ipca2.predictive_r2).abs() < 1e-11);
    assert!(
        projection_matrix(&ipca1.gamma_beta)
            .max_abs_diff(&projection_matrix(&ipca2.gamma_beta))
            .expect("P_Gb")
            < 1e-10
    );
    let f1_scaled = ipca1.factors.scale(scale_c).expect("f1 scaled");
    for j in 0..3 {
        let mut s_diff = 0.0_f64;
        let mut a_diff = 0.0_f64;
        for p in 0..sim.panel.n_periods() {
            let a = f1_scaled.get(j, p).expect("a");
            let b = ipca2.factors.get(j, p).expect("b");
            s_diff = s_diff.max((a - b).abs());
            a_diff = a_diff.max((a + b).abs());
        }
        assert!(s_diff.min(a_diff) < 1e-10);
    }

    // 3. Giglio-Xiu scaling invariance: scaling R and G by c scales risk_premia by c, leaves t-stats and R^2 invariant.
    let g_scaled = sim.candidate_factors.scale(scale_c).expect("g scaled");
    let gx_cfg = ThreePassConfig::new(3);
    let gx1 = giglio_xiu_three_pass(&sim.panel.returns, &sim.candidate_factors, None, &gx_cfg)
        .expect("gx1");
    let gx2 = giglio_xiu_three_pass(&r_scaled, &g_scaled, None, &gx_cfg).expect("gx2");
    for (d1, d2) in gx1.diagnostics.iter().zip(gx2.diagnostics.iter()) {
        assert!((d1.risk_premium * scale_c - d2.risk_premium).abs() < 1e-11);
        assert!((d1.t_stat_iid - d2.t_stat_iid).abs() < 1e-11);
        assert!((d1.t_stat_hac - d2.t_stat_hac).abs() < 1e-11);
        assert!((d1.r_squared - d2.r_squared).abs() < 1e-12);
    }

    // 4. Barillas-Shanken strict scaling invariance.
    let t = sim.true_factors.ncols();
    let src = sim.true_factors.as_slice();
    let f1 = Matrix::from_vec(2, t, src[..2 * t].to_vec()).expect("f1");
    let f2 = Matrix::from_vec(1, t, src[2 * t..3 * t].to_vec()).expect("f2");
    let f1_s = f1.scale(13.0).expect("f1s");
    let f2_s = f2.scale(0.03).expect("f2s");
    let sh_cfg = SharpeTestConfig::default();
    let sp1 = barillas_shanken_spanning_test(&f1, &f2, &sh_cfg).expect("sp1");
    let sp2 = barillas_shanken_spanning_test(&f1_s, &f2_s, &sh_cfg).expect("sp2");
    assert!((sp1.sh2_benchmark - sp2.sh2_benchmark).abs() < 1e-12);
    assert!((sp1.sh2_combined - sp2.sh2_combined).abs() < 1e-12);
    assert!((sp1.delta_sh2 - sp2.delta_sh2).abs() < 1e-12);
    assert!((sp1.grs_f_stat - sp2.grs_f_stat).abs() < 1e-12);
    assert!((sp1.p_value - sp2.p_value).abs() < 1e-12);
}

#[test]
fn invariance_asset_row_permutation_pca_ipca_gx() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 28,
        n_periods: 32,
        n_characteristics: 5,
        n_factors: 3,
        seed: 3434,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let n = sim.panel.n_assets();
    // Deterministic stride permutation coprime to 28: (5 * i + 3) mod 28.
    let perm: Vec<usize> = (0..n).map(|i| (5 * i + 3) % n).collect();

    let r_perm = permute_rows(&sim.panel.returns, &perm);
    let chars_perm: Vec<Matrix> = sim
        .panel
        .characteristics
        .as_ref()
        .expect("chars")
        .iter()
        .map(|z| permute_rows(z, &perm))
        .collect();
    let panel_perm = EquityPanel::with_characteristics(r_perm, chars_perm).expect("panel perm");

    let pca1 = asymptotic_pca(&sim.panel, &PcaConfig::new(3)).expect("pca1");
    let pca2 = asymptotic_pca(&panel_perm, &PcaConfig::new(3)).expect("pca2");
    assert!(max_abs_err(&pca1.eigenvalues, &pca2.eigenvalues) < 1e-12);
    assert!((pca1.total_r2 - pca2.total_r2).abs() < 1e-12);

    let ipca1 = fit_ipca(&sim.panel, &IpcaConfig::restricted(3)).expect("ipca1");
    let ipca2 = fit_ipca(&panel_perm, &IpcaConfig::restricted(3)).expect("ipca2");
    assert!((ipca1.total_r2 - ipca2.total_r2).abs() < 1e-11);
    assert!((ipca1.predictive_r2 - ipca2.predictive_r2).abs() < 1e-11);
    assert!(
        ipca1
            .gamma_beta
            .max_abs_diff(&ipca2.gamma_beta)
            .expect("gb")
            < 1e-10
    );

    let gx_cfg = ThreePassConfig::new(3);
    let gx1 = giglio_xiu_three_pass(&sim.panel.returns, &sim.candidate_factors, None, &gx_cfg)
        .expect("gx1");
    let gx2 = giglio_xiu_three_pass(&panel_perm.returns, &sim.candidate_factors, None, &gx_cfg)
        .expect("gx2");
    assert!(max_abs_err(&gx1.risk_premia, &gx2.risk_premia) < 1e-11);
    assert!((gx1.cross_sectional_r2 - gx2.cross_sectional_r2).abs() < 1e-12);
    for (d1, d2) in gx1.diagnostics.iter().zip(gx2.diagnostics.iter()) {
        assert!((d1.std_error_iid - d2.std_error_iid).abs() < 1e-11);
        assert!((d1.std_error_hac - d2.std_error_hac).abs() < 1e-11);
    }
}

#[test]
fn invariance_hypothesis_and_factor_permutation_hlz_sharpe() {
    // HLZ permutation invariance.
    let hyps = vec![
        FactorHypothesis::new("F0", 3.9),
        FactorHypothesis::new("F1", -1.1),
        FactorHypothesis::new("F2", 2.7),
        FactorHypothesis::new("F3", 4.5),
        FactorHypothesis::new("F4", 0.4),
    ];
    let rev_hyps: Vec<FactorHypothesis> = hyps.iter().rev().cloned().collect();
    let cfg = MultipleTestingConfig::default();
    let r1 = evaluate_factor_zoo(&hyps, &cfg).expect("r1");
    let r2 = evaluate_factor_zoo(&rev_hyps, &cfg).expect("r2");
    let m = hyps.len();
    for i in 0..m {
        let a = &r1.tests[i];
        let b = &r2.tests[m - 1 - i];
        assert_eq!(a.name, b.name);
        assert!((a.p_bonferroni - b.p_bonferroni).abs() < 1e-15);
        assert!((a.p_holm - b.p_holm).abs() < 1e-15);
        assert!((a.p_bh - b.p_bh).abs() < 1e-15);
        assert!((a.p_bhy - b.p_bhy).abs() < 1e-15);
    }

    // Barillas-Shanken factor-row permutation invariance.
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig::parity_preset()).expect("sim");
    let t = sim.true_factors.ncols();
    let src = sim.true_factors.as_slice();
    let f1 = Matrix::from_vec(3, t, src[..3 * t].to_vec()).expect("f1");
    let f1_perm = permute_rows(&f1, &[2, 0, 1]);
    let f2 = Matrix::from_vec(2, t, src[3 * t..5 * t].to_vec()).expect("f2");
    let f2_perm = permute_rows(&f2, &[1, 0]);
    let sh_cfg = SharpeTestConfig::default();

    let sp1 = barillas_shanken_spanning_test(&f1, &f2, &sh_cfg).expect("sp1");
    let sp2 = barillas_shanken_spanning_test(&f1_perm, &f2_perm, &sh_cfg).expect("sp2");
    assert!((sp1.sh2_benchmark - sp2.sh2_benchmark).abs() < 1e-13);
    assert!((sp1.sh2_combined - sp2.sh2_combined).abs() < 1e-13);
    assert!((sp1.delta_sh2 - sp2.delta_sh2).abs() < 1e-13);
    assert!((sp1.grs_f_stat - sp2.grs_f_stat).abs() < 1e-12);
    assert!((sp1.p_value - sp2.p_value).abs() < 1e-13);
}

#[test]
fn invariance_multithread_vs_singlethread_determinism() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig::parity_preset()).expect("sim");
    let zoo = simulate_factor_zoo(&FactorZooDgpConfig {
        n_factors: 40,
        n_periods: 80,
        ..FactorZooDgpConfig::parity_preset()
    })
    .expect("zoo");

    let run_all = |threads: usize, parallel: bool| {
        with_num_threads(Some(threads), || {
            let mut pca_cfg = PcaConfig::new(5);
            pca_cfg.eigen_config.parallel = parallel;
            let pca = asymptotic_pca(&sim.panel, &pca_cfg)?;

            let mut ipca_cfg = IpcaConfig::unrestricted(5);
            ipca_cfg.parallel = parallel;
            let ipca = fit_ipca(&sim.panel, &ipca_cfg)?;

            let boot_cfg = IpcaBootstrapConfig {
                n_bootstraps: 12,
                seed: 4242,
                wild_dist: WildBootstrapDist::Rademacher,
                parallel,
            };
            let boot = bootstrap_ipca_inference(&sim.panel, &ipca_cfg, &boot_cfg)?;

            let mut gx_cfg = ThreePassConfig::new(5);
            gx_cfg.eigen_config.parallel = parallel;
            let gx =
                giglio_xiu_three_pass(&sim.panel.returns, &sim.candidate_factors, None, &gx_cfg)?;

            let rw = romano_wolf_stepdown_fwer(
                &zoo.factor_returns,
                Some(&zoo.factor_names),
                0.05,
                64,
                777,
                parallel,
            )?;

            Ok((pca, ipca, boot, gx, rw))
        })
        .expect("run_all")
    };

    let (p1, i1, b1, g1, r1) = run_all(1, false);
    let (p4, i4, b4, g4, r4) = run_all(4, true);

    assert!(max_abs_err(&p1.eigenvalues, &p4.eigenvalues) < 1e-13);
    assert!((p1.total_r2 - p4.total_r2).abs() < 1e-13);
    assert!(i1.gamma_beta.max_abs_diff(&i4.gamma_beta).expect("gb") < 1e-12);
    assert!(
        b1.gamma_beta_se
            .max_abs_diff(&b4.gamma_beta_se)
            .expect("se")
            < 1e-13
    );
    assert!(max_abs_err(&g1.risk_premia, &g4.risk_premia) < 1e-13);
    assert!(max_abs_err(&r1.p_romano_wolf, &r4.p_romano_wolf) < 1e-15);
}

#[test]
fn invariance_gx_rotation_and_pca_demean_modes() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 30,
        n_periods: 40,
        n_characteristics: 4,
        n_factors: 3,
        seed: 9090,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");

    // Giglio-Xiu risk premia are invariant under arbitrary invertible rotation of latent factors,
    // verified via orthogonal rotation of test returns R -> U R_perp? Rather, rotating candidate space?
    // Wait: rotating R by an N x N orthogonal matrix Q_N preserves cross-sectional span when beta_0 -> Q_N beta_0,
    // and let's verify Pass 1 PCA eigenvalues and Giglio-Xiu with ZeroBeta=false are invariant when rotating R by Q_N?
    // With ZeroBeta=false, Q_N' r_bar = (Q_N' beta) gamma => Pass 2 gamma and Pass 3 eta are invariant!
    let n = sim.panel.n_assets();
    let q_n = random_orthonormal(n, n, 1111);
    let r_rot = matmul(&q_n, &sim.panel.returns, false).expect("Q_N R");
    let cfg = ThreePassConfig::new(3);
    let gx1 =
        giglio_xiu_three_pass(&sim.panel.returns, &sim.candidate_factors, None, &cfg).expect("gx1");
    let gx2 = giglio_xiu_three_pass(&r_rot, &sim.candidate_factors, None, &cfg).expect("gx2");
    assert!(max_abs_err(&gx1.risk_premia, &gx2.risk_premia) < 1e-12);
    assert!((gx1.cross_sectional_r2 - gx2.cross_sectional_r2).abs() < 1e-12);

    // Pairwise Connor-Korajczyk Gram matches full PCA across all 4 DemeanModes.
    for mode in [
        DemeanMode::None,
        DemeanMode::TimeSeries,
        DemeanMode::CrossSection,
        DemeanMode::Double,
    ] {
        let mut p_cfg = PcaConfig::new(3);
        p_cfg.demean = mode;
        let res = asymptotic_pca(&sim.panel, &p_cfg).expect("pca");
        let (gram, _) = connor_korajczyk_pairwise_gram(&sim.panel, mode).expect("ck");
        let eig = symmetric_eigen(
            &gram,
            3,
            EigenSolverMethod::CyclicJacobi,
            &EigenConfig::default(),
        )
        .expect("eig");
        assert!(max_abs_err(&res.eigenvalues, &eig.eigenvalues) < 1e-12);
    }
}

#[test]
fn invariance_ipca_managed_portfolios_and_transforms_match() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 30,
        n_periods: 25,
        n_characteristics: 5,
        n_factors: 2,
        seed: 4545,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");

    for transform in [
        CharacteristicTransform::None,
        CharacteristicTransform::CrossSectionalRank,
        CharacteristicTransform::CrossSectionalZScore,
    ] {
        let mut cfg = IpcaConfig::restricted(2);
        cfg.transform = transform;
        let res_panel = fit_ipca(&sim.panel, &cfg).expect("fit_ipca");
        let managed = build_managed_portfolios(&sim.panel, transform, true).expect("managed");
        let res_managed = fit_ipca_managed(&managed, &cfg).expect("fit_ipca_managed");
        assert!((res_panel.total_r2 - res_managed.total_r2).abs() < 1e-13);
        assert!(
            res_panel
                .gamma_beta
                .max_abs_diff(&res_managed.gamma_beta)
                .expect("gb")
                < 1e-13
        );
    }
}

// ============================================================================
// 5. EDGE-CASE & ROBUSTNESS TESTS (ZERO PANICS, CLEAN Err(...))
// ============================================================================

#[test]
fn robustness_nan_and_inf_rejected_cleanly() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // Matrix::from_vec rejects non-finite entries immediately.
        assert!(Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 4.0, bad, 6.0, 7.0, 8.0, 9.0]).is_err());

        // FactorHypothesis & adjust_p_values.
        let hyps = vec![FactorHypothesis::new("BAD", bad)];
        assert!(evaluate_factor_zoo(&hyps, &MultipleTestingConfig::default()).is_err());
        assert!(adjust_p_values(&[0.05, bad], MultipleTestingMethod::Bonferroni, None).is_err());

        // Stats & BFGS.
        assert!(normal_cdf(bad).is_err());
        assert!(normal_inv_cdf(bad).is_err());
        assert!(student_t_cdf(bad, 5.0).is_err());
        assert!(chi2_upper_tail(bad, 3.0).is_err());
        assert!(f_dist_upper_tail(bad, 2.0, 10.0).is_err());
        assert!(bivariate_normal_cdf(0.0, 0.0, bad).is_err());
        assert!(bfgs_minimize(&[bad, 1.0], &BfgsConfig::default(), |x| {
            Ok((x[0] * x[0], vec![2.0 * x[0], 0.0]))
        })
        .is_err());
        // Eval function returning NaN is also rejected cleanly.
        assert!(bfgs_minimize(&[1.0, 1.0], &BfgsConfig::default(), |_| {
            Ok((bad, vec![0.0, 0.0]))
        })
        .is_err());
    }
}

#[test]
fn robustness_collinear_and_rank_deficient_inputs() {
    // 1. Singular / indefinite matrices in linear algebra.
    let singular = Matrix::from_vec(
        3,
        3,
        vec![
            1.0, 2.0, 3.0, //
            2.0, 4.0, 6.0, //
            1.0, 1.0, 1.0,
        ],
    )
    .expect("singular");
    assert!(cholesky(&singular).is_err());
    assert!(lu_decompose(&singular).is_err());
    assert!(matrix_inverse(&singular).is_err());

    let rhs = Matrix::from_col_vec(vec![1.0, 2.0, 3.0]).expect("rhs");
    assert!(lu_solve(&singular, &rhs).is_err());

    // Rank-deficient OLS does not panic and reports reduced rank.
    let x_collinear = Matrix::from_vec(
        4,
        2,
        vec![
            1.0, 2.0, //
            2.0, 4.0, //
            3.0, 6.0, //
            4.0, 8.0,
        ],
    )
    .expect("collinear");
    let y4 = Matrix::from_col_vec(vec![1.0, 2.0, 3.0, 4.0]).expect("y4");
    let ols_def = ols_solve(&x_collinear, &y4).expect("ols rank deficient");
    assert_eq!(ols_def.rank, 1);

    // 2. Collinear factors in Barillas-Shanken return clean Err(NotPositiveDefinite / SingularMatrix).
    let f_collinear = Matrix::from_vec(
        2,
        10,
        vec![
            0.01, -0.02, 0.03, 0.01, -0.01, 0.02, 0.00, 0.01, -0.02, 0.01, //
            0.02, -0.04, 0.06, 0.02, -0.02, 0.04, 0.00, 0.02, -0.04, 0.02,
        ],
    )
    .expect("f_collinear");
    assert!(squared_sharpe(&f_collinear, &SharpeTestConfig::default()).is_err());

    let f_bench = Matrix::from_vec(
        1,
        10,
        vec![
            0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.02, 0.00, 0.01, -0.01,
        ],
    )
    .expect("bench");
    assert!(
        barillas_shanken_spanning_test(&f_bench, &f_collinear, &SharpeTestConfig::default())
            .is_err()
    );

    // 3. All-zero return panel in PCA and Giglio-Xiu returns clean Err or non-panicking finite output.
    let zero_r = Matrix::zeros(6, 8);
    let zero_panel = EquityPanel::from_returns(zero_r.clone()).expect("zero_panel");
    let res_zero_pca = catch_unwind(AssertUnwindSafe(|| {
        asymptotic_pca(&zero_panel, &PcaConfig::new(2))
    }));
    assert!(res_zero_pca.is_ok(), "PCA must never panic on zero panel");
    if let Ok(Ok(p)) = res_zero_pca {
        assert!(p.eigenvalues.iter().all(|v| v.is_finite() && *v == 0.0));
    }

    // Zero-variance candidate factor in Giglio-Xiu is cleanly rejected;
    // tiny uncorrelated noise candidate flags weak warning cleanly without panicking.
    let mut rng = Rng::seed_from_u64(555);
    let r_ok = Matrix::from_vec(12, 15, (0..180).map(|_| rng.next_normal()).collect()).expect("R");
    let g_zero = Matrix::zeros(1, 15);
    assert!(giglio_xiu_three_pass(&r_ok, &g_zero, None, &ThreePassConfig::new(2)).is_err());

    let g_noise = Matrix::from_vec(1, 15, (0..15).map(|_| 1e-6 * rng.next_normal()).collect())
        .expect("g_noise");
    let gx_noise = giglio_xiu_three_pass(&r_ok, &g_noise, None, &ThreePassConfig::new(2))
        .expect("gx tiny noise");
    assert!(gx_noise.diagnostics[0].risk_premium.is_finite());
}

#[test]
fn robustness_tiny_dimensions_and_boundary_constraints() {
    // 1. Minimal valid 2x2 PCA (N=2, T=2, K=1) vs invalid K > min(N, T) and N=1.
    let tiny_r = Matrix::from_vec(2, 2, vec![0.02, -0.01, 0.03, 0.04]).expect("tiny");
    let tiny_panel = EquityPanel::from_returns(tiny_r).expect("tiny panel");
    assert!(asymptotic_pca(&tiny_panel, &PcaConfig::new(1)).is_ok());
    assert!(asymptotic_pca(&tiny_panel, &PcaConfig::new(0)).is_err());
    assert!(asymptotic_pca(&tiny_panel, &PcaConfig::new(3)).is_err());

    let one_asset = Matrix::from_vec(1, 5, vec![0.01, 0.02, 0.03, 0.01, -0.01]).expect("1x5");
    let one_panel = EquityPanel::from_returns(one_asset.clone()).expect("1x5 panel");
    assert!(asymptotic_pca(&one_panel, &PcaConfig::new(2)).is_err());
    let f_1 = Matrix::from_vec(1, 5, vec![0.01, -0.02, 0.03, 0.01, 0.0]).expect("f1");
    assert!(giglio_xiu_three_pass(&one_asset, &f_1, None, &ThreePassConfig::new(1)).is_err());

    // 2. Sharpe T <= K rejected cleanly.
    let f_t_eq_k = Matrix::from_vec(2, 2, vec![0.01, 0.02, -0.01, 0.03]).expect("2x2");
    assert!(squared_sharpe(&f_t_eq_k, &SharpeTestConfig::default()).is_err());

    // 3. HLZ boundary: M = 1 valid, empty rejected, alpha = 0 / alpha = 1 / df <= 0 rejected.
    let single = vec![FactorHypothesis::new("ONLY", 2.5)];
    let res_1 = evaluate_factor_zoo(&single, &MultipleTestingConfig::default()).expect("M=1");
    assert_eq!(res_1.m_effective, 1);
    assert!((res_1.c_m - 1.0).abs() < 1e-15);

    assert!(evaluate_factor_zoo(&[], &MultipleTestingConfig::default()).is_err());
    for bad_alpha in [0.0, 1.0, -0.05, 1.2] {
        let cfg = MultipleTestingConfig {
            alpha: bad_alpha,
            ..MultipleTestingConfig::default()
        };
        assert!(evaluate_factor_zoo(&single, &cfg).is_err());
    }
    let bad_override = MultipleTestingConfig {
        total_tests_override: Some(0),
        ..MultipleTestingConfig::default()
    };
    assert!(evaluate_factor_zoo(&single, &bad_override).is_err());
    assert!(evaluate_factor_zoo(
        &[FactorHypothesis::with_df("BAD_DF", 2.0, 0.0)],
        &MultipleTestingConfig::default()
    )
    .is_err());

    // 4. Stats domain boundaries.
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());
    assert!(student_t_two_sided_pvalue(1.0, 0.0).is_err());
    assert!(chi2_upper_tail(-0.1, 2.0).is_err());
    assert!(f_dist_upper_tail(-1.0, 2.0, 5.0).is_err());
    assert!(bivariate_normal_cdf(0.0, 0.0, 1.0001).is_err());
    assert!(harmonic_number(0).is_err());
}

#[test]
fn robustness_unbalanced_panel_masks_and_missingness() {
    let n = 12;
    let t = 15;
    let mut rng = Rng::seed_from_u64(2468);
    let r =
        Matrix::from_vec(n, t, (0..n * t).map(|_| 0.02 * rng.next_normal()).collect()).expect("R");
    let chars: Vec<Matrix> = (0..t)
        .map(|_| {
            Matrix::from_vec(n, 3, (0..n * 3).map(|_| rng.next_normal()).collect()).expect("Z")
        })
        .collect();
    let panel = EquityPanel::with_characteristics(r, chars).expect("panel");

    // Wrong mask length rejected.
    assert!(panel.clone().with_observed_mask(vec![true; 10]).is_err());

    // All-false mask rejected in PCA; all-false column rejected in pairwise Gram and safe in EM PCA.
    let all_false = panel
        .clone()
        .with_observed_mask(vec![false; n * t])
        .expect("mask");
    assert!(asymptotic_pca(&all_false, &PcaConfig::new(2)).is_err());

    let mut bad_mask = vec![true; n * t];
    for i in 0..n {
        bad_mask[i * t] = false;
    }
    let bad_panel = panel
        .clone()
        .with_observed_mask(bad_mask)
        .expect("col mask");
    assert!(connor_korajczyk_pairwise_gram(&bad_panel, DemeanMode::None).is_err());
    let em_col_missing = asymptotic_pca(&bad_panel, &PcaConfig::new(2)).expect("em handles col");
    assert!(em_col_missing.total_r2.is_finite());

    // Valid 15% missingness unbalanced panel succeeds cleanly in both PCA (EM) and IPCA.
    let mask: Vec<bool> = (0..n * t).map(|_| rng.next_f64() > 0.15).collect();
    let unbal = panel.with_observed_mask(mask).expect("unbal");
    let pca_u = asymptotic_pca(&unbal, &PcaConfig::new(2)).expect("pca unbal");
    assert!(pca_u.total_r2.is_finite());
    let ipca_u = fit_ipca(&unbal, &IpcaConfig::restricted(2)).expect("ipca unbal");
    assert!(ipca_u.total_r2.is_finite());
}

#[test]
fn robustness_extreme_magnitudes_and_tail_stability() {
    // Deep normal tails remain finite and ordered without NaN/Inf.
    for &z in &[0.0, 5.0, 15.0, 30.0, 40.0] {
        let p = normal_two_sided_pvalue(z).expect("p");
        assert!(p.is_finite() && (0.0..=1.0).contains(&p));
        let cdf_hi = normal_cdf(z).expect("cdf_hi");
        let cdf_lo = normal_cdf(-z).expect("cdf_lo");
        assert!((cdf_hi + cdf_lo - 1.0).abs() < 1e-13);
    }

    // Extreme chi2 and F values remain finite in [0, 1].
    assert!((chi2_upper_tail(0.0, 5.0).expect("chi0") - 1.0).abs() < 1e-15);
    assert!(chi2_upper_tail(1e6, 5.0).expect("chi_inf") == 0.0);
    assert!((f_dist_upper_tail(0.0, 3.0, 10.0).expect("f0") - 1.0).abs() < 1e-15);
    assert!(f_dist_upper_tail(1e9, 3.0, 10.0).expect("f_inf") < 1e-12);

    // Euler-Maclaurin branch of harmonic_number above 10_000_000.
    let h_big = harmonic_number(10_000_005).expect("h_big");
    assert!(h_big.is_finite() && h_big > 16.0);

    // Subnormal-safe scaling does not produce NaNs.
    let tiny = Matrix::from_vec(2, 2, vec![1e-150, 2e-150, 2e-150, 5e-150]).expect("tiny");
    assert!(tiny.frobenius_norm().is_finite());
}

#[test]
fn robustness_io_malformed_csv_and_error_paths() {
    // Empty CSV yields empty table whose numeric matrix conversion fails cleanly.
    let empty_tbl = parse_csv("", CsvConfig::default()).expect("empty parse");
    assert_eq!(empty_tbl.nrows(), 0);
    assert!(empty_tbl.to_numeric_matrix(0).is_err());

    // Ragged row width.
    assert!(parse_csv("a,b,c\n1,2,3\n4,5\n", CsvConfig::default()).is_err());

    // Unclosed quote.
    assert!(parse_csv("a,b\n\"unclosed,1.0\n", CsvConfig::default()).is_err());

    // Non-numeric cell in numeric matrix extraction.
    let tbl = parse_csv("id,x1,x2\nA,1.0,not_a_number\n", CsvConfig::default()).expect("tbl");
    assert!(tbl.to_numeric_matrix(1).is_err());
    assert!(tbl.col_i64(2).is_err());
    assert!(tbl.col_index("missing_col").is_err());

    // Streaming reader handles empty stream cleanly without panicking.
    let empty_stream = read_csv_reader(Cursor::new(b""), CsvConfig::default()).expect("stream");
    assert_eq!(empty_stream.nrows(), 0);
    let mut row_stream =
        CsvStreamReader::new(Cursor::new(b""), CsvConfig::default()).expect("row stream");
    assert!(row_stream.headers().is_empty());
    assert!(row_stream.next_row().expect("eof").is_none());

    // Nonexistent file returns clean IoError.
    assert!(factor_core::io::read_csv_file(
        std::path::Path::new("/nonexistent/factor_rs.csv"),
        CsvConfig::default()
    )
    .is_err());
}

#[test]
fn robustness_real_empirical_slice_and_dgp_validation() {
    // Check DGP config validation rejects invalid dimensions cleanly.
    let bad_dgp = BenchmarkDgpConfig {
        n_factors: 0,
        ..BenchmarkDgpConfig::parity_preset()
    };
    assert!(simulate_benchmark_panel(&bad_dgp).is_err());

    let bad_zoo = FactorZooDgpConfig {
        signal_fraction: 1.5,
        ..FactorZooDgpConfig::parity_preset()
    };
    assert!(simulate_factor_zoo(&bad_zoo).is_err());

    // If the real NY Fed ACM term-premia slice generated from $REAL_DATA_DIR is present,
    // verify PCA detects the exact 5-factor affine term-structure rank on real empirical data.
    let acm_path = std::path::Path::new("../../benchmarks/data/real_acm_term_premia.csv");
    if acm_path.exists() {
        let tbl = factor_core::io::read_csv_file(acm_path, CsvConfig::default()).expect("acm csv");
        let mat = tbl.to_numeric_matrix(1).expect("acm numeric");
        assert_eq!(mat.nrows(), 10);
        let panel = EquityPanel::from_returns(mat).expect("acm panel");
        let mut cfg = PcaConfig::new(5);
        cfg.demean = DemeanMode::TimeSeries;
        cfg.max_factors_ic = Some(3);
        let pca = asymptotic_pca(&panel, &cfg).expect("acm pca");
        assert!(pca.total_r2 > 0.999999);
    }
}

// ============================================================================
// 6. STAGE 7 ADVERSARIAL AUDIT REGRESSION TESTS
// ============================================================================

#[test]
fn audit_scale_invariance_small_and_extreme_magnitudes() {
    // 1. SPD Cholesky, LU, OLS, and Jacobi/Lanczos must be strictly scale-invariant even at 1e-18.
    let base = Matrix::from_vec(
        4,
        4,
        vec![
            4.0, 1.0, 0.5, 0.2, //
            1.0, 3.0, 0.4, 0.1, //
            0.5, 0.4, 2.5, 0.3, //
            0.2, 0.1, 0.3, 2.0,
        ],
    )
    .expect("base");
    let scale = 1e-18_f64;
    let tiny = base.scale(scale).expect("tiny");
    let rhs_base = Matrix::from_col_vec(vec![1.0, -2.0, 0.5, 3.0]).expect("rhs");
    let rhs_tiny = rhs_base.scale(scale).expect("rhs_tiny");

    let x_chol_base =
        factor_core::linalg::cholesky_solve(&cholesky(&base).expect("chol"), &rhs_base)
            .expect("solve");
    let x_chol_tiny =
        factor_core::linalg::cholesky_solve(&cholesky(&tiny).expect("chol tiny"), &rhs_tiny)
            .expect("solve tiny");
    assert!(x_chol_base.max_abs_diff(&x_chol_tiny).expect("diff") < 1e-12);

    let x_lu_tiny = lu_solve(&tiny, &rhs_tiny).expect("lu tiny");
    assert!(x_chol_base.max_abs_diff(&x_lu_tiny).expect("diff") < 1e-12);

    let ols_tiny = ols_solve(&tiny, &rhs_tiny).expect("ols tiny");
    assert_eq!(ols_tiny.rank, 4);
    assert!(
        x_chol_base
            .max_abs_diff(&ols_tiny.coefficients)
            .expect("diff")
            < 1e-11
    );

    let eig_base = symmetric_eigen_jacobi(&base, &EigenConfig::default()).expect("eig base");
    let eig_tiny = symmetric_eigen_jacobi(&tiny, &EigenConfig::default()).expect("eig tiny");
    for (&eb, &et) in eig_base.eigenvalues.iter().zip(eig_tiny.eigenvalues.iter()) {
        assert!((et - eb * scale).abs() <= 1e-12 * eb * scale);
    }

    // 2. Extreme underflow/overflow-safe Frobenius norm and QR at 1e-200 and 1e200.
    let ultra_small = base.scale(1e-200).expect("1e-200");
    let ultra_large = base.scale(1e200).expect("1e200");
    let base_norm = base.frobenius_norm();
    assert!((ultra_small.frobenius_norm() - base_norm * 1e-200).abs() < 1e-212);
    assert!((ultra_large.frobenius_norm() - base_norm * 1e200).abs() < 1e188);
    let qr_small = qr_decompose(&ultra_small).expect("qr 1e-200");
    let qr_prod = matmul(&qr_small.q, &qr_small.r, false).expect("QR");
    assert!(qr_prod.max_abs_diff(&ultra_small).expect("diff") < 1e-212);

    // 3. PCA LoadingsOrthogonal & SmallN FactorsOrthogonal on 1e-9 scaled returns (var ~ 1e-18).
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 16,
        n_periods: 20,
        n_characteristics: 4,
        n_factors: 2,
        seed: 7070,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let tiny_panel =
        EquityPanel::from_returns(sim.panel.returns.scale(1e-9).expect("scale")).expect("panel");
    let pca_base = asymptotic_pca(&sim.panel, &PcaConfig::new(2)).expect("pca base");
    let pca_tiny = asymptotic_pca(&tiny_panel, &PcaConfig::new(2)).expect("pca tiny");
    assert!((pca_base.total_r2 - pca_tiny.total_r2).abs() < 1e-12);

    // 4. Lanczos must reject asymmetric matrices consistently with Cyclic Jacobi.
    let asym = Matrix::from_vec(
        5,
        5,
        vec![
            1.0, 2.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    )
    .expect("asym");
    assert!(symmetric_eigen_lanczos(&asym, 2, &EigenConfig::default()).is_err());
}

#[test]
fn audit_bivariate_normal_overflow_and_large_dof_special_fns() {
    // Previously exp(-0.5 * x * y) overflowed to +Inf for opposite-sign large (x, y) with |rho| >= 0.925.
    for &(x, y, rho) in &[
        (-40.0, 40.0, 0.95),
        (-50.0, 50.0, 0.999),
        (45.0, -45.0, 0.98),
        (-40.0, 40.0, -0.95),
        (35.0, 35.0, 0.99),
        (-35.0, -35.0, 0.99),
    ] {
        let p = bivariate_normal_cdf(x, y, rho).expect("bvn extreme");
        assert!(
            p.is_finite() && (0.0..=1.0).contains(&p),
            "bvn({x},{y},{rho})={p}"
        );
    }
    // Check accuracy of high-rho opposite-sign moderate points via reflection identity.
    for &(x, y, rho) in &[(-2.5, 2.5, 0.96), (-4.0, 3.5, 0.99), (-6.0, 6.0, 0.97)] {
        let lhs = bivariate_normal_cdf(x, y, rho).expect("b1")
            + bivariate_normal_cdf(x, -y, -rho).expect("b2");
        let rhs = normal_cdf(x).expect("phi_x");
        assert!((lhs - rhs).abs() < 1e-13, "({x},{y},{rho}): {lhs} vs {rhs}");
    }

    // Extreme Student-t and F inputs must never create intermediate Inf/Inf NaNs.
    assert_eq!(student_t_two_sided_pvalue(1e200, 10.0).expect("t inf"), 0.0);
    assert_eq!(student_t_cdf(1e200, 10.0).expect("t cdf +"), 1.0);
    assert_eq!(student_t_cdf(-1e200, 10.0).expect("t cdf -"), 0.0);
    assert_eq!(f_dist_upper_tail(1e308, 10.0, 20.0).expect("f tail"), 0.0);
    assert_eq!(f_dist_cdf(1e308, 10.0, 20.0).expect("f cdf"), 1.0);

    // Large degrees of freedom chi2 and F (previously hit 400-iteration series/CF cap).
    let p_chi_big = chi2_upper_tail(5000.0, 5000.0).expect("chi2 5000");
    assert!((p_chi_big - 0.5).abs() < 0.01);
    let cdf_chi_big = chi2_cdf(5000.0, 5000.0).expect("chi2 cdf 5000");
    assert!((p_chi_big + cdf_chi_big - 1.0).abs() < 1e-13);
}

#[test]
fn audit_bfgs_nan_grad_rejected_and_one_sided_hlz_and_csv_bom() {
    // 1. BFGS must never silently report converged=true when gradient contains NaN.
    let res_nan = bfgs_minimize(&[1.0, 2.0], &BfgsConfig::default(), |_| {
        Ok((1.0, vec![f64::NAN, 0.0]))
    });
    assert!(res_nan.is_err());

    // 2. One-sided HLZ hurdle with alpha > 0.5 yields negative critical t, not 0.0.
    let h_one = compute_t_hurdles(1, 0.75, TestDistribution::StandardNormal, false).expect("h");
    let expected = normal_inv_cdf(0.25).expect("q25");
    assert!((h_one.single_test_t_hurdle - expected).abs() < 1e-12);
    assert!(h_one.single_test_t_hurdle < 0.0);

    // 3. Romano-Wolf recentering: strong constant shift on factor 0 must not corrupt null factor 1.
    let t = 120;
    let mut rng = Rng::seed_from_u64(9991);
    let mut g_data = vec![0.0_f64; 2 * t];
    for p in 0..t {
        g_data[p] = 5.0 + 0.01 * rng.next_normal(); // huge mean shift
        g_data[t + p] = 0.01 * rng.next_normal(); // pure null
    }
    let g_mat = Matrix::from_vec(2, t, g_data).expect("g");
    let rw = romano_wolf_stepdown_fwer(&g_mat, None, 0.05, 128, 42, false).expect("rw");
    assert!(rw.rejected[0]);
    assert!(rw.p_romano_wolf[0].is_finite() && rw.p_romano_wolf[1].is_finite());

    // 4. CSV UTF-8 BOM stripped cleanly and matrix_to_csv preserves 1e-18 precision.
    let bom_csv = "\u{feff}asset_id,val\nA,1.25\n";
    let tbl = parse_csv(bom_csv, CsvConfig::default()).expect("bom");
    assert_eq!(tbl.col_index("asset_id").expect("idx"), 0);

    let tiny_m =
        Matrix::from_vec(1, 2, vec![1.23456789012345e-18, -9.87654321098765e-18]).expect("m");
    let csv_txt = factor_core::io::matrix_to_csv(&tiny_m, None).expect("to_csv");
    let parsed = parse_csv(
        &csv_txt,
        CsvConfig {
            has_header: false,
            ..CsvConfig::default()
        },
    )
    .expect("parse");
    let back = parsed.to_numeric_matrix(0).expect("back");
    assert!(tiny_m.max_abs_diff(&back).expect("diff") < 1e-32);
}
