use std::io::Cursor;

use factor_core::io::{
    matrix_to_csv, parse_csv, read_csv_reader, CsvConfig, CsvStreamReader, JsonValue,
};
use factor_core::linalg::{
    bfgs_minimize, cholesky, cholesky_inverse, cholesky_log_det, cholesky_solve, lu_decompose,
    lu_solve, matmul, matrix_inverse, ols_solve, qr_decompose, ridge_solve, symmetric_eigen,
    symmetric_eigen_jacobi, symmetric_eigen_lanczos, thin_svd, BfgsConfig, CsrMatrix,
};
use factor_core::stats::{
    beta_fn, bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, chi2_upper_tail, f_dist_cdf,
    f_dist_inv_cdf, f_dist_upper_tail, ln_gamma, newey_west_cov, normal_cdf, normal_inv_cdf,
    normal_two_sided_pvalue, regularized_gamma_p, regularized_incomplete_beta, student_t_cdf,
    student_t_inv_cdf, student_t_two_sided_pvalue, HacKernel,
};
use factor_core::*;

fn max_abs_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn test_linalg_decompositions_and_solvers() {
    let mut rng = Rng::seed_from_u64(42);
    let m = 24;
    let n = 8;
    let a_data: Vec<f64> = (0..m * n).map(|_| rng.next_normal()).collect();
    let a = Matrix::from_vec(m, n, a_data).expect("valid matrix");

    // 1. Parallel vs serial matmul exactness.
    let at = a.transpose();
    let g_serial = matmul(&at, &a, false).expect("serial matmul");
    let g_parallel = matmul(&at, &a, true).expect("parallel matmul");
    assert!(g_serial.max_abs_diff(&g_parallel).expect("diff") < 1e-13);

    // 2. Cholesky L L' = G and solve G x = b.
    let chol = cholesky(&g_serial).expect("cholesky");
    let lt = chol.lower.transpose();
    let recon = matmul(&chol.lower, &lt, false).expect("L L'");
    assert!(recon.max_abs_diff(&g_serial).expect("diff") < 1e-12);

    let b_vec: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();
    let b_mat = Matrix::from_col_vec(b_vec).expect("rhs");
    let x_chol = cholesky_solve(&chol, &b_mat).expect("chol solve");
    let gx = matmul(&g_serial, &x_chol, false).expect("G x");
    assert!(gx.max_abs_diff(&b_mat).expect("diff") < 1e-12);

    // 3. LU solve matches Cholesky solve.
    let lu = lu_decompose(&g_serial).expect("lu");
    assert!(lu.parity == 1 || lu.parity == -1);
    let x_lu = lu_solve(&g_serial, &b_mat).expect("lu solve");
    assert!(x_lu.max_abs_diff(&x_chol).expect("diff") < 1e-12);

    // 4. Householder QR: Q'Q = I_n and Q R = A.
    let qr = qr_decompose(&a).expect("qr");
    let qtq = matmul(&qr.q.transpose(), &qr.q, false).expect("Q'Q");
    assert!(qtq.max_abs_diff(&Matrix::identity(n)).expect("diff") < 1e-13);
    let qr_prod = matmul(&qr.q, &qr.r, false).expect("Q R");
    assert!(qr_prod.max_abs_diff(&a).expect("diff") < 1e-13);

    // 5. OLS exact recovery.
    let true_beta =
        Matrix::from_col_vec(vec![1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.2, -0.7]).expect("beta");
    let y = matmul(&a, &true_beta, false).expect("y");
    let ols = ols_solve(&a, &y).expect("ols");
    assert_eq!(ols.rank, n);
    assert!(ols.coefficients.max_abs_diff(&true_beta).expect("diff") < 1e-12);
    assert!(ols.residuals.frobenius_norm() < 1e-12);

    // 6. Thin SVD reconstruction (both tall and wide).
    let cfg = EigenConfig::default();
    let svd_tall = thin_svd(&a, &cfg).expect("svd tall");
    let mut s_diag = Matrix::zeros(n, n);
    for i in 0..n {
        s_diag.set(i, i, svd_tall.singular_values[i]).expect("set");
    }
    let us = matmul(&svd_tall.u, &s_diag, false).expect("U S");
    let usvt = matmul(&us, &svd_tall.v.transpose(), false).expect("U S V'");
    assert!(usvt.max_abs_diff(&a).expect("diff") < 1e-11);

    let svd_wide = thin_svd(&at, &cfg).expect("svd wide");
    assert!(max_abs_err(&svd_tall.singular_values, &svd_wide.singular_values) < 1e-11);

    // 7. Cholesky inverse, LU matrix_inverse, log-det, ridge_solve, CsrMatrix, and BFGS.
    let g_inv_chol = cholesky_inverse(&chol).expect("chol inv");
    let g_inv_lu = matrix_inverse(&g_serial).expect("lu inv");
    assert!(g_inv_chol.max_abs_diff(&g_inv_lu).expect("diff") < 1e-12);
    let prod_id = matmul(&g_serial, &g_inv_chol, false).expect("G * G^-1");
    assert!(prod_id.max_abs_diff(&Matrix::identity(n)).expect("diff") < 1e-12);

    let log_det = cholesky_log_det(&chol).expect("log det");
    let eig_g = symmetric_eigen_jacobi(&g_serial, &cfg).expect("eig g");
    let log_det_eig: f64 = eig_g.eigenvalues.iter().map(|v| v.ln()).sum();
    assert!((log_det - log_det_eig).abs() < 1e-12);

    let b_ridge0 = ridge_solve(&a, &y, 0.0, false).expect("ridge 0");
    assert!(b_ridge0.max_abs_diff(&true_beta).expect("diff") < 1e-12);
    let b_ridge = ridge_solve(&a, &y, 2.5, true).expect("ridge > 0");
    assert!(b_ridge.frobenius_norm() < true_beta.frobenius_norm());

    let csr = CsrMatrix::from_dense(&a, 0.5).expect("csr");
    let mut dense_thresh = a.clone();
    for v in dense_thresh.as_mut_slice() {
        if v.abs() <= 0.5 {
            *v = 0.0;
        }
    }
    let xv: Vec<f64> = (0..n).map(|i| (i as f64) * 0.3 - 0.9).collect();
    let y_csr = csr.matvec(&xv).expect("csr mv");
    let y_dense = dense_thresh.matvec(&xv).expect("dense mv");
    assert!(max_abs_err(&y_csr, &y_dense) < 1e-14);
    let wv: Vec<f64> = (0..m).map(|i| ((i as f64) - 5.0) * 0.2).collect();
    let yt_csr = csr.transpose_matvec(&wv).expect("csr tmv");
    let yt_dense = dense_thresh.transpose().matvec(&wv).expect("dense tmv");
    assert!(max_abs_err(&yt_csr, &yt_dense) < 1e-13);

    // BFGS on 2D Rosenbrock f(x, y) = (1 - x)^2 + 100 (y - x^2)^2 -> minimum at (1, 1).
    let bfgs_res = bfgs_minimize(
        &[-1.2, 1.0],
        &BfgsConfig {
            grad_tol: 1e-11,
            max_iter: 300,
        },
        |x| {
            let u = 1.0 - x[0];
            let v = x[1] - x[0] * x[0];
            let f = u * u + 100.0 * v * v;
            let gx = -2.0 * u - 400.0 * x[0] * v;
            let gy = 200.0 * v;
            Ok((f, vec![gx, gy]))
        },
    )
    .expect("bfgs");
    assert!(bfgs_res.converged);
    assert!((bfgs_res.minimizer[0] - 1.0).abs() < 1e-10);
    assert!((bfgs_res.minimizer[1] - 1.0).abs() < 1e-10);
}

#[test]
fn test_jacobi_vs_lanczos_large_symmetric() {
    let n = 160;
    let k = 5;
    let mut rng = Rng::seed_from_u64(1337);

    // Build spiked symmetric matrix A = sum_j d_j u_j u_j' + small noise.
    let raw: Vec<f64> = (0..n * k).map(|_| rng.next_normal()).collect();
    let u_mat = qr_decompose(&Matrix::from_vec(n, k, raw).expect("raw"))
        .expect("qr")
        .q;
    let spikes = [12.0, 8.5, 5.2, 3.1, 1.9];
    let mut a_data = vec![0.0_f64; n * n];
    for (j, &spike) in spikes.iter().enumerate() {
        let u_col = u_mat.col(j).expect("col");
        for i in 0..n {
            for r in i..n {
                let v = spike * u_col[i] * u_col[r];
                a_data[i * n + r] += v;
                if i != r {
                    a_data[r * n + i] += v;
                }
            }
        }
    }
    for i in 0..n {
        a_data[i * n + i] += 0.25;
        for r in (i + 1)..n {
            let eps = 0.005 * rng.next_normal();
            a_data[i * n + r] += eps;
            a_data[r * n + i] += eps;
        }
    }
    let a = Matrix::from_vec(n, n, a_data).expect("A");

    let cfg = EigenConfig::default();
    let eig_jac = symmetric_eigen_jacobi(&a, &cfg).expect("jacobi");
    let eig_lan = symmetric_eigen_lanczos(&a, k, &cfg).expect("lanczos");
    let eig_auto = symmetric_eigen(&a, k, EigenSolverMethod::Auto, &cfg).expect("auto");

    assert!(max_abs_err(&eig_jac.eigenvalues[..k], &eig_lan.eigenvalues) < 1e-11);
    assert!(max_abs_err(&eig_jac.eigenvalues[..k], &eig_auto.eigenvalues) < 1e-11);

    // Check A Q_k = Q_k diag(lambda_k) and Q_k' Q_k = I_k.
    let qtq = matmul(
        &eig_lan.eigenvectors.transpose(),
        &eig_lan.eigenvectors,
        false,
    )
    .expect("Q'Q");
    assert!(qtq.max_abs_diff(&Matrix::identity(k)).expect("diff") < 1e-12);
    let aq = matmul(&a, &eig_lan.eigenvectors, false).expect("A Q");
    let mut lam_diag = Matrix::zeros(k, k);
    for j in 0..k {
        lam_diag.set(j, j, eig_lan.eigenvalues[j]).expect("set");
    }
    let q_lam = matmul(&eig_lan.eigenvectors, &lam_diag, false).expect("Q Lam");
    assert!(aq.max_abs_diff(&q_lam).expect("diff") < 1e-11);
}

#[test]
fn test_special_functions_and_hac_precision() {
    // Log-gamma exact identities.
    assert!((ln_gamma(1.0).expect("g1")).abs() < 1e-14);
    assert!((ln_gamma(0.5).expect("g0.5") - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-14);
    assert!((ln_gamma(6.0).expect("g6") - 120.0_f64.ln()).abs() < 1e-13);

    // Incomplete beta symmetry: I_x(a, b) + I_{1-x}(b, a) = 1.
    let ib1 = regularized_incomplete_beta(0.3, 2.5, 4.1).expect("ib1");
    let ib2 = regularized_incomplete_beta(0.7, 4.1, 2.5).expect("ib2");
    assert!((ib1 + ib2 - 1.0).abs() < 1e-14);

    // Normal CDF / inverse CDF round-trip across normal and extreme tails.
    for &z in &[0.0, 0.5, 1.959963984540054, 3.0, 4.0] {
        let cdf = normal_cdf(z).expect("cdf");
        let z_back = normal_inv_cdf(cdf).expect("inv");
        assert!((z_back - z).abs() < 1e-11, "z={z}, back={z_back}");
        let p2 = normal_two_sided_pvalue(z).expect("p2");
        assert!((p2 - 2.0 * (1.0 - cdf)).abs() < 1e-14);
    }
    // Lower-tail round-trip preserves full precision even in deep tails (z up to 25).
    for &z in &[5.5, 8.0, 12.0, 20.0, 25.0] {
        let p_low = 0.5 * normal_two_sided_pvalue(z).expect("p2");
        let z_neg = normal_inv_cdf(p_low).expect("inv low");
        assert!((z_neg + z).abs() < 1e-12, "z={z}, z_neg={z_neg}");
    }
    // Check 1.959963984540054 gives two-sided p = 0.05 to < 1e-13.
    let p_196 = normal_two_sided_pvalue(1.959_963_984_540_054).expect("p196");
    assert!((p_196 - 0.05).abs() < 1e-13);

    // Student-t round-trip and exact identity F(1, df) == T_df^2.
    for &df in &[1.0, 2.0, 5.0, 30.0, 120.0] {
        for &p in &[0.0001, 0.01, 0.05, 0.25, 0.9, 0.975, 0.9999] {
            let t = student_t_inv_cdf(p, df).expect("t inv");
            let p2 = student_t_two_sided_pvalue(t, df).expect("t p2");
            let expected_p2 = 2.0 * p.min(1.0 - p);
            assert!(
                (p2 - expected_p2).abs() < 1e-11,
                "df={df}, p={p}, p2={p2}, expected={expected_p2}"
            );
            let f_p = f_dist_upper_tail(t * t, 1.0, df).expect("f");
            assert!((f_p - p2).abs() < 1e-12);
        }
    }

    // Chi-squared df=2 exact exponential upper tail: P(chi2_2 >= x) = exp(-x/2).
    for &x in &[0.1, 1.5, 5.991464547107979, 15.0, 40.0] {
        let p = chi2_upper_tail(x, 2.0).expect("chi2");
        let exact = (-0.5 * x).exp();
        assert!((p - exact).abs() < 1e-13);
        let cdf = chi2_cdf(x, 2.0).expect("chi2 cdf");
        assert!((cdf + p - 1.0).abs() < 1e-14);
    }

    // Beta, incomplete gamma, Student-t CDF, chi2_inv_cdf, f_dist_inv_cdf, and bivariate normal CDF (< 1e-12!).
    assert!((beta_fn(2.0, 3.0).expect("beta(2,3)") - 1.0 / 12.0).abs() < 1e-14);
    assert!((regularized_gamma_p(1.0, 2.0).expect("gp") - (1.0 - (-2.0_f64).exp())).abs() < 1e-14);

    for &df in &[1.0, 3.0, 10.0, 60.0] {
        for &p in &[1e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1e-6] {
            let t_q = student_t_inv_cdf(p, df).expect("t inv");
            let p_back = student_t_cdf(t_q, df).expect("t cdf");
            assert!(
                (p_back - p).abs() < 1e-12,
                "t roundtrip df={df}, p={p}, got={p_back}"
            );

            let c_q = chi2_inv_cdf(p, df).expect("chi2 inv");
            let c_back = chi2_cdf(c_q, df).expect("chi2 cdf");
            assert!(
                (c_back - p).abs() < 1e-12,
                "chi2 roundtrip df={df}, p={p}, got={c_back}"
            );
        }
    }
    for &(d1, d2) in &[(1.0, 10.0), (5.0, 120.0), (12.0, 300.0)] {
        for &p in &[1e-5, 0.025, 0.25, 0.5, 0.75, 0.95, 0.99999] {
            let f_q = f_dist_inv_cdf(p, d1, d2).expect("f inv");
            let f_back = f_dist_cdf(f_q, d1, d2).expect("f cdf");
            assert!(
                (f_back - p).abs() < 1e-12,
                "F roundtrip ({d1},{d2}), p={p}, got={f_back}"
            );
            let f_surv = f_dist_upper_tail(f_q, d1, d2).expect("f surv");
            assert!((f_back + f_surv - 1.0).abs() < 1e-13);
        }
    }

    // Sheppard's exact bivariate normal orthant theorem: Phi_2(0, 0; rho) = 1/4 + arcsin(rho)/(2*pi).
    for &rho in &[-0.9999, -0.95, -0.5, 0.0, 0.5, 0.95, 0.9999] {
        let bvn = bivariate_normal_cdf(0.0, 0.0, rho).expect("bvn00");
        let exact = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        assert!(
            (bvn - exact).abs() < 1e-13,
            "rho={rho}, bvn={bvn}, exact={exact}"
        );
    }
    // Bivariate normal reflection identity: Phi_2(x, y; rho) + Phi_2(x, -y; -rho) == Phi(x).
    for &(x, y, rho) in &[(0.7, -0.4, 0.65), (-1.2, 0.9, 0.97), (1.5, 1.1, -0.985)] {
        let lhs = bivariate_normal_cdf(x, y, rho).expect("bvn1")
            + bivariate_normal_cdf(x, -y, -rho).expect("bvn2");
        let rhs = normal_cdf(x).expect("phi_x");
        assert!(
            (lhs - rhs).abs() < 1e-13,
            "reflection ({x},{y},{rho}): {lhs} vs {rhs}"
        );
    }

    // Newey-West HAC: positively autocorrelated AR(1) has larger long-run variance than lag 0.
    let mut rng = Rng::seed_from_u64(99);
    let t = 400;
    let mut series = vec![0.0_f64; t];
    series[0] = rng.next_normal();
    for i in 1..t {
        series[i] = 0.7 * series[i - 1] + rng.next_normal();
    }
    let psi = Matrix::from_vec(1, t, series).expect("psi");
    let lag0 = newey_west_cov(
        &psi,
        true,
        &HacConfig {
            kernel: HacKernel::Bartlett,
            max_lags: Some(0),
            small_sample_dof: false,
            dof_adjustment: 0,
        },
    )
    .expect("nw0")
    .get(0, 0)
    .expect("00");
    let bartlett = newey_west_cov(&psi, true, &HacConfig::default())
        .expect("nw")
        .get(0, 0)
        .expect("00");
    let parzen = newey_west_cov(
        &psi,
        true,
        &HacConfig {
            kernel: HacKernel::Parzen,
            ..HacConfig::default()
        },
    )
    .expect("nw parzen")
    .get(0, 0)
    .expect("00");
    assert!(bartlett > 2.5 * lag0);
    assert!(parzen > 2.0 * lag0);
}

#[test]
fn test_rng_samplers_and_parallel_jump_determinism() {
    let mut r1 = Rng::seed_from_u64(2026);
    let mut r2 = Rng::seed_from_u64(2026);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    let mut child = r1.fork_jump();
    assert_ne!(child.next_u64(), r2.next_u64());

    // Beta(2, 5) mean = 2/7, Dirichlet([2, 3, 5]) sums to 1.
    let mut beta_sum = 0.0;
    let n_draws = 5_000;
    for _ in 0..n_draws {
        let b = r1.next_beta(2.0, 5.0).expect("beta");
        assert!((0.0..=1.0).contains(&b));
        beta_sum += b;
    }
    let beta_mean = beta_sum / (n_draws as f64);
    assert!((beta_mean - 2.0 / 7.0).abs() < 0.01);

    let d = r1.next_dirichlet(&[2.0, 3.0, 5.0]).expect("dirichlet");
    assert_eq!(d.len(), 3);
    assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-14);
}

#[test]
fn test_connor_korajczyk_pca_duality_and_factor_selection() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig::parity_preset()).expect("sim");
    let n = sim.panel.n_assets();
    let t = sim.panel.n_periods();
    let k = 5;

    // 1. Compare Cyclic Jacobi and Symmetric Lanczos on parity dataset (N=100, T=120 -> SmallN).
    let mut cfg_jac = PcaConfig::new(k);
    cfg_jac.solver = EigenSolverMethod::CyclicJacobi;
    cfg_jac.max_factors_ic = Some(8);
    let res_jac = asymptotic_pca(&sim.panel, &cfg_jac).expect("pca jacobi");
    assert_eq!(res_jac.dual_form, PcaDualForm::SmallN);

    let mut cfg_lan = PcaConfig::new(k);
    cfg_lan.solver = EigenSolverMethod::SymmetricLanczos;
    cfg_lan.max_factors_ic = Some(8);
    let res_lan = asymptotic_pca(&sim.panel, &cfg_lan).expect("pca lanczos");

    assert!(max_abs_err(&res_jac.eigenvalues, &res_lan.eigenvalues) < 1e-11);
    assert!((res_jac.total_r2 - res_lan.total_r2).abs() < 1e-11);

    // 2. Check FactorsOrthogonal normalization: (1/T) F F' = I_K and (1/N) Lambda' Lambda = diag(mu).
    let fft = matmul(&res_jac.factors, &res_jac.factors.transpose(), false)
        .expect("F F'")
        .scale(1.0 / (t as f64))
        .expect("scale");
    assert!(fft.max_abs_diff(&Matrix::identity(k)).expect("diff") < 1e-12);

    let ltl = matmul(&res_jac.loadings.transpose(), &res_jac.loadings, false)
        .expect("L' L")
        .scale(1.0 / (n as f64))
        .expect("scale");
    let mut diag_mu = Matrix::zeros(k, k);
    for j in 0..k {
        diag_mu.set(j, j, res_jac.eigenvalues[j]).expect("set");
    }
    assert!(ltl.max_abs_diff(&diag_mu).expect("diff") < 1e-12);

    // 3. Check LoadingsOrthogonal normalization.
    let mut cfg_lo = PcaConfig::new(k);
    cfg_lo.normalization = PcaNormalization::LoadingsOrthogonal;
    let res_lo = asymptotic_pca(&sim.panel, &cfg_lo).expect("pca lo");
    let ltl_lo = matmul(&res_lo.loadings.transpose(), &res_lo.loadings, false)
        .expect("L'L")
        .scale(1.0 / (n as f64))
        .expect("scale");
    assert!(ltl_lo.max_abs_diff(&Matrix::identity(k)).expect("diff") < 1e-12);
    assert!((res_lo.total_r2 - res_jac.total_r2).abs() < 1e-12);

    // 4. Test SmallT dual (N > T) and Bai-Ng / Ahn-Horenstein selection on a static 5-factor panel.
    let n_s = 150;
    let t_s = 100;
    let mut rng_s = Rng::seed_from_u64(4242);
    let mut lam_s = vec![0.0_f64; n_s * k];
    for v in &mut lam_s {
        *v = rng_s.next_normal();
    }
    let mut fac_s = vec![0.0_f64; k * t_s];
    for j in 0..k {
        let vol = 0.06 * 0.82_f64.powi(j as i32);
        for period in 0..t_s {
            fac_s[j * t_s + period] = vol * rng_s.next_normal();
        }
    }
    let r_common = matmul(
        &Matrix::from_vec(n_s, k, lam_s).expect("lam"),
        &Matrix::from_vec(k, t_s, fac_s).expect("fac"),
        false,
    )
    .expect("common");
    let r_static_data: Vec<f64> = r_common
        .as_slice()
        .iter()
        .map(|&v| v + 0.025 * rng_s.next_normal())
        .collect();
    let static_panel =
        EquityPanel::from_returns(Matrix::from_vec(n_s, t_s, r_static_data).expect("R"))
            .expect("panel");
    let res_small_t = asymptotic_pca(&static_panel, &PcaConfig::new(k)).expect("small T");
    assert_eq!(res_small_t.dual_form, PcaDualForm::SmallT);

    let ic = select_factor_count(&static_panel, 8, DemeanMode::None, &EigenConfig::default())
        .expect("ic");
    assert_eq!(ic.k_opt_ic1, 5);
    assert_eq!(ic.k_opt_ic2, 5);
    assert_eq!(ic.k_opt_er, 5);
    assert_eq!(ic.k_opt_gr, 5);

    // 5. Unbalanced panel with 8% missing values via Stock-Watson EM across demean modes
    //    and Connor-Korajczyk (1987) pairwise Gram verification.
    let (ck_bal, counts_bal) =
        connor_korajczyk_pairwise_gram(&static_panel, DemeanMode::TimeSeries).expect("ck gram");
    assert!(counts_bal.iter().all(|&c| c == n_s));
    let mut cfg_ts = PcaConfig::new(k);
    cfg_ts.demean = DemeanMode::TimeSeries;
    let res_ts_bal = asymptotic_pca(&static_panel, &cfg_ts).expect("ts bal");
    let eig_ck = symmetric_eigen_jacobi(&ck_bal, &EigenConfig::default()).expect("ck eig");
    assert!(max_abs_err(&eig_ck.eigenvalues[..k], &res_ts_bal.eigenvalues) < 1e-12);

    let mut rng = Rng::seed_from_u64(777);
    let mask_static: Vec<bool> = (0..n_s * t_s).map(|_| rng.next_f64() > 0.08).collect();
    let unbal_static = static_panel
        .clone()
        .with_observed_mask(mask_static)
        .expect("unbalanced static");
    let res_unbal = asymptotic_pca(&unbal_static, &cfg_ts).expect("em pca ts");
    assert!(res_unbal.total_r2 > 0.70 && res_unbal.total_r2 < 1.0);

    let prem_inf =
        pca_factor_premia_inference(&res_small_t.factors, &HacConfig::default()).expect("premia");
    assert_eq!(prem_inf.len(), k);
    for s in &prem_inf {
        assert!(s.se_iid > 0.0 && s.se_hac > 0.0);
        assert!((0.0..=1.0).contains(&s.p_value_iid));
    }
}

#[test]
fn test_ipca_als_exactness_normalization_and_bootstrap() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig::parity_preset()).expect("sim");
    let l = sim.panel.n_characteristics().expect("L");
    let k = 5;
    let t = sim.panel.n_periods();

    // 1. Restricted IPCA on parity dataset.
    let cfg = IpcaConfig::restricted(k);
    let res = fit_ipca(&sim.panel, &cfg).expect("fit ipca");
    assert!(res.converged);
    assert!(res.gamma_alpha.is_none());

    // Canonical normalization invariants.
    let gtg = matmul(&res.gamma_beta.transpose(), &res.gamma_beta, false).expect("G'G");
    assert!(gtg.max_abs_diff(&Matrix::identity(k)).expect("diff") < 1e-12);
    let fft = matmul(&res.factors, &res.factors.transpose(), false)
        .expect("F F'")
        .scale(1.0 / (t as f64))
        .expect("scale");
    for a in 0..k {
        for b in 0..k {
            if a != b {
                assert!(fft.get(a, b).expect("get").abs() < 1e-11);
            }
        }
        if a + 1 < k {
            assert!(fft.get(a, a).expect("get") >= fft.get(a + 1, a + 1).expect("get") - 1e-12);
        }
        assert!(res.factor_means[a] >= -1e-12);
    }

    // Objective monotonicity check.
    for w in res.objective_history.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-10 * res.objective_history[0].max(1.0),
            "objective increased: {} -> {}",
            w[0],
            w[1]
        );
    }

    // Direct elementwise panel R^2 check against managed-portfolio identity!
    let chars = sim.panel.characteristics.as_ref().expect("chars");
    let n = sim.panel.n_assets();
    let mut direct_rss = 0.0;
    let mut direct_pred_rss = 0.0;
    let mut direct_tss = 0.0;
    for (period, z_period) in chars.iter().enumerate() {
        let f_t: Vec<f64> = (0..k)
            .map(|j| res.factors.get(j, period).expect("f"))
            .collect();
        let theta_t = res.gamma_beta.matvec(&f_t).expect("theta_t");
        let theta_pred = res
            .gamma_beta
            .matvec(&res.factor_means)
            .expect("theta_pred");
        let r_hat = z_period.matvec(&theta_t).expect("r_hat");
        let r_pred = z_period.matvec(&theta_pred).expect("r_pred");
        for i in 0..n {
            let r_it = sim.panel.returns.get(i, period).expect("r");
            direct_tss += r_it * r_it;
            direct_rss += (r_it - r_hat[i]).powi(2);
            direct_pred_rss += (r_it - r_pred[i]).powi(2);
        }
    }
    let direct_total_r2 = 1.0 - direct_rss / direct_tss;
    let direct_pred_r2 = 1.0 - direct_pred_rss / direct_tss;
    assert!((res.total_r2 - direct_total_r2).abs() < 1e-12);
    assert!((res.predictive_r2 - direct_pred_r2).abs() < 1e-12);

    // 2. Unrestricted IPCA: Gamma_beta' * Gamma_alpha = 0 and total_r2 >= restricted.
    let unres = fit_ipca(&sim.panel, &IpcaConfig::unrestricted(k)).expect("unrestricted");
    assert!(unres.converged);
    let ga = unres.gamma_alpha.as_ref().expect("gamma_alpha");
    assert_eq!(ga.len(), l);
    let ortho = unres.gamma_beta.transpose().matvec(ga).expect("Gb' Ga");
    for &v in &ortho {
        assert!(v.abs() < 1e-12);
    }
    assert!(unres.total_r2 >= res.total_r2 - 1e-10);

    // 3. Parallel vs serial wild bootstrap bit-for-bit determinism.
    let boot_par = IpcaBootstrapConfig {
        n_bootstraps: 16,
        seed: 98765,
        wild_dist: WildBootstrapDist::StudentT5,
        parallel: true,
    };
    let boot_ser = IpcaBootstrapConfig {
        parallel: false,
        ..boot_par
    };
    let alpha_par = test_ipca_alpha(&sim.panel, &cfg, &boot_par).expect("boot par");
    let alpha_ser = test_ipca_alpha(&sim.panel, &cfg, &boot_ser).expect("boot ser");
    assert!((alpha_par.wald_stat - alpha_ser.wald_stat).abs() < 1e-14);
    assert!((alpha_par.p_value - alpha_ser.p_value).abs() < 1e-14);
    assert!(max_abs_err(&alpha_par.bootstrap_stats, &alpha_ser.bootstrap_stats) < 1e-13);

    // Characteristic significance test and elementwise bootstrap SE inference run cleanly.
    let char_test = test_ipca_characteristic(&sim.panel, 1, &cfg, &boot_par).expect("char test");
    assert_eq!(char_test.characteristic_index, 1);
    assert!((0.0..=1.0).contains(&char_test.p_value));

    let boot_inf_par =
        bootstrap_ipca_inference(&sim.panel, &IpcaConfig::unrestricted(k), &boot_par)
            .expect("boot inf par");
    let boot_inf_ser =
        bootstrap_ipca_inference(&sim.panel, &IpcaConfig::unrestricted(k), &boot_ser)
            .expect("boot inf ser");
    assert!(
        boot_inf_par
            .gamma_beta_se
            .max_abs_diff(&boot_inf_ser.gamma_beta_se)
            .expect("diff")
            < 1e-13
    );
    assert!(boot_inf_par.gamma_alpha_se.is_some());
}

#[test]
fn test_giglio_xiu_three_pass_omitted_factor_and_weak_diagnostics() {
    // True static 5-factor linear asset pricing economy (GX 2021 §4.1):
    // R = beta * (gamma + V) + U, G = mu_g + eta * V + Z.
    let n = 150;
    let t = 240;
    let k = 5;
    let d = 4;
    let mut rng = Rng::seed_from_u64(202_103);

    let beta_data: Vec<f64> = (0..n * k).map(|_| rng.next_normal()).collect();
    let beta = Matrix::from_vec(n, k, beta_data).expect("beta");
    let true_gamma = [0.008, 0.006, 0.005, 0.004, 0.003];
    let vols = [0.055, 0.045, 0.036, 0.029, 0.023];

    let mut v_data = vec![0.0_f64; k * t];
    let mut f_data = vec![0.0_f64; k * t];
    for j in 0..k {
        for period in 0..t {
            let v = vols[j] * rng.next_normal();
            v_data[j * t + period] = v;
            f_data[j * t + period] = true_gamma[j] + v;
        }
    }
    let f_mat = Matrix::from_vec(k, t, f_data).expect("F");
    let common = matmul(&beta, &f_mat, false).expect("beta F");
    let r_data: Vec<f64> = common
        .as_slice()
        .iter()
        .map(|&v| v + 0.035 * rng.next_normal())
        .collect();
    let test_returns = Matrix::from_vec(n, t, r_data).expect("R");

    // 4 candidate factors: 2 strong (R^2 ~ 0.70), 1 noisy (R^2 ~ 0.25), 1 pure-noise weak (eta = 0).
    let eta_rows: [[f64; 5]; 4] = [
        [1.0, 0.3, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.4, -0.2, 0.0],
        [0.2, -0.3, 0.8, 0.5, 0.4],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let target_r2 = [0.70, 0.70, 0.25, 0.0];
    let mut g_data = vec![0.0_f64; d * t];
    let mut true_premia = vec![0.0_f64; d];
    for c_idx in 0..d {
        let mut sig_var = 0.0;
        let mut prem = 0.0;
        for j in 0..k {
            sig_var += (eta_rows[c_idx][j] * vols[j]).powi(2);
            prem += eta_rows[c_idx][j] * true_gamma[j];
        }
        true_premia[c_idx] = prem;
        let noise_sd = if target_r2[c_idx] > 0.0 {
            (sig_var * (1.0 - target_r2[c_idx]) / target_r2[c_idx]).sqrt()
        } else {
            0.04
        };
        for period in 0..t {
            let mut sig = 0.0;
            for j in 0..k {
                sig += eta_rows[c_idx][j] * v_data[j * t + period];
            }
            g_data[c_idx * t + period] = prem + sig + noise_sd * rng.next_normal();
        }
    }
    let candidate_factors = Matrix::from_vec(d, t, g_data).expect("G");

    let cfg = ThreePassConfig::new(k);
    let res = giglio_xiu_three_pass(&test_returns, &candidate_factors, None, &cfg).expect("3-pass");
    assert_eq!(res.risk_premia.len(), d);
    assert_eq!(res.diagnostics.len(), d);

    // Strong candidate factors (0, 1) have high R^2 and no weak warning;
    // pure-noise candidate (3) is flagged weak with low R^2.
    assert!(res.diagnostics[0].r_squared > 0.55);
    assert!(!res.diagnostics[0].is_weak_warning);
    assert!(res.diagnostics[1].r_squared > 0.55);
    assert!(!res.diagnostics[1].is_weak_warning);
    assert!(res.diagnostics[3].r_squared < 0.10);
    assert!(res.diagnostics[3].is_weak_warning);

    // Risk premia recovery within 3.5 SE of exact true risk premia (rotation & omitted-factor invariant!).
    for (c_idx, diag) in res.diagnostics.iter().enumerate() {
        let err = (diag.risk_premium - true_premia[c_idx]).abs();
        assert!(
            err < 3.5 * diag.std_error_iid.max(0.002),
            "candidate {c_idx}: est={}, true={}, se={}",
            diag.risk_premium,
            true_premia[c_idx],
            diag.std_error_iid
        );
    }

    // Zero-beta extension recovers an added constant shift gamma_0.
    let shift = 0.004;
    let shifted_data: Vec<f64> = test_returns.as_slice().iter().map(|&r| r + shift).collect();
    let shifted = Matrix::from_vec(n, t, shifted_data).expect("shifted");
    let mut cfg_zb = cfg;
    cfg_zb.include_zero_beta = true;
    let res_zb = giglio_xiu_three_pass(&shifted, &candidate_factors, None, &cfg_zb).expect("zb");
    let gamma0 = res_zb.zero_beta_rate.expect("gamma0");
    assert!((gamma0 - shift).abs() < 0.0025);

    // Sensitivity grid matches standalone calls identically for k = 1..=6.
    let grid =
        three_pass_sensitivity_grid(&test_returns, &candidate_factors, 6, &cfg).expect("grid");
    assert_eq!(grid.len(), 6);
    for pt in &grid {
        let mut c_k = cfg;
        c_k.n_factors = pt.n_factors;
        let single =
            giglio_xiu_three_pass(&test_returns, &candidate_factors, None, &c_k).expect("single");
        assert!(max_abs_err(&pt.risk_premia, &single.risk_premia) < 1e-12);
        assert!((pt.cross_sectional_r2 - single.cross_sectional_r2).abs() < 1e-12);
    }
}

#[test]
fn test_harvey_liu_zhu_multiple_testing_and_haircut_sharpe() {
    // Harmonic constant exactness and asymptotic continuity.
    let c4 = harmonic_number(4).expect("c4");
    assert!((c4 - (1.0 + 0.5 + 1.0 / 3.0 + 0.25)).abs() < 1e-15);
    let c_315 = harmonic_number(315).expect("c315");
    assert!((c_315 - 6.331_374_765_473_204).abs() < 1e-12);

    // Continuity at Euler-Maclaurin boundary.
    let c_lo = harmonic_number(10_000_000).expect("1e7");
    let c_hi = harmonic_number(10_000_001).expect("1e7+1");
    assert!(((c_hi - c_lo) - 1.0 / 10_000_001.0).abs() < 1e-14);

    // HLZ (2016) 315-factor hurdles at alpha = 0.05.
    let hurdles =
        compute_t_hurdles(315, 0.05, TestDistribution::StandardNormal, true).expect("hurdles");
    assert!((hurdles.single_test_t_hurdle - 1.959_963_984_540_054).abs() < 1e-12);
    assert!(hurdles.bonferroni_t_hurdle > 3.75 && hurdles.bonferroni_t_hurdle < 3.80);
    assert!(hurdles.bhy_first_t_hurdle > hurdles.bonferroni_t_hurdle);
    assert!(hurdles.bhy_first_t_hurdle > hurdles.bhy_median_t_hurdle);
    assert!(hurdles.bhy_median_t_hurdle > hurdles.bhy_last_t_hurdle);

    // Universal ordering invariant across a 50-factor zoo.
    let hyps: Vec<FactorHypothesis> = (0..50)
        .map(|i| FactorHypothesis::new(format!("F{i}"), 0.1 * (i as f64)))
        .collect();
    let cfg = MultipleTestingConfig::default();
    let res = evaluate_factor_zoo(&hyps, &cfg).expect("zoo");
    for t in &res.tests {
        assert!(t.raw_p_value <= t.p_bh + 1e-15);
        assert!(t.p_bh <= t.p_bhy + 1e-15);
        assert!(t.raw_p_value <= t.p_holm + 1e-15);
        assert!(t.p_holm <= t.p_bonferroni + 1e-15);
        assert!(t.p_bonferroni <= 1.0 && t.p_bhy <= 1.0);
    }

    // Standalone adjust_p_values matches evaluate_factor_zoo identically.
    let raw_ps: Vec<f64> = res.tests.iter().map(|t| t.raw_p_value).collect();
    let bhy_standalone = adjust_p_values(
        &raw_ps,
        MultipleTestingMethod::BenjaminiHochbergYekutieli,
        None,
    )
    .expect("bhy");
    let bhy_zoo: Vec<f64> = res.tests.iter().map(|t| t.p_bhy).collect();
    assert!(max_abs_err(&bhy_standalone, &bhy_zoo) < 1e-14);

    // Haircut Sharpe ordering.
    let hs = hlz_haircut_sharpe(1.2, 20.0, 315, 5).expect("haircut");
    assert!(hs.haircut_bhy <= hs.haircut_bh + 1e-12);
    assert!(hs.haircut_bh <= hs.raw_sharpe + 1e-12);
    assert!(hs.percent_haircut_bhy > 0.0 && hs.percent_haircut_bhy < 1.0);

    // Simulated correlated factor zoo + Romano-Wolf step-down permutation FWER determinism.
    let sim_zoo = simulate_factor_zoo(&FactorZooDgpConfig::parity_preset()).expect("sim zoo");
    assert_eq!(sim_zoo.factor_returns.nrows(), 200);
    let rw_par = romano_wolf_stepdown_fwer(
        &sim_zoo.factor_returns,
        Some(&sim_zoo.factor_names),
        0.05,
        128,
        2026,
        true,
    )
    .expect("rw par");
    let rw_ser = romano_wolf_stepdown_fwer(
        &sim_zoo.factor_returns,
        Some(&sim_zoo.factor_names),
        0.05,
        128,
        2026,
        false,
    )
    .expect("rw ser");
    assert!(max_abs_err(&rw_par.p_romano_wolf, &rw_ser.p_romano_wolf) < 1e-15);
    assert!((rw_par.single_step_max_t_hurdle - rw_ser.single_step_max_t_hurdle).abs() < 1e-15);
    assert!(rw_par.n_rejected > 0);
}

#[test]
fn test_barillas_shanken_exact_identities_and_non_nested() {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig::parity_preset()).expect("sim");
    let t = sim.true_factors.ncols();
    let src = sim.true_factors.as_slice();
    let f1 = Matrix::from_vec(2, t, src[..2 * t].to_vec()).expect("f1");
    let f2 = Matrix::from_vec(3, t, src[2 * t..5 * t].to_vec()).expect("f2");

    let cfg = SharpeTestConfig::default();
    let sh_all = squared_sharpe(&sim.true_factors, &cfg).expect("sh all");
    let sh_1 = squared_sharpe(&f1, &cfg).expect("sh1");
    let span = barillas_shanken_spanning_test(&f1, &f2, &cfg).expect("span");

    // 1. Exact Barillas-Shanken (2017) Schur-complement algebraic identity to < 1e-13!
    assert!((span.sh2_benchmark - sh_1.sh2_sample).abs() < 1e-14);
    assert!((span.sh2_combined - sh_all.sh2_sample).abs() < 1e-13);
    assert!((span.delta_sh2 - (sh_all.sh2_sample - sh_1.sh2_sample)).abs() < 1e-13);

    // 2. Exact K2 = 1 identity: GRS F-stat == t(alpha_1)^2 to < 1e-13!
    let f2_single = Matrix::from_vec(1, t, src[2 * t..3 * t].to_vec()).expect("f2 single");
    let span1 = barillas_shanken_spanning_test(&f1, &f2_single, &cfg).expect("span1");
    assert!((span1.grs_f_stat - span1.alpha_t_ols[0].powi(2)).abs() < 1e-12);

    // 3. K1 = 0 Hotelling T^2 spanning test.
    let empty_bench = Matrix::zeros(0, t);
    let hotelling = barillas_shanken_spanning_test(&empty_bench, &f1, &cfg).expect("hotelling");
    assert!((hotelling.delta_sh2 - sh_1.sh2_sample).abs() < 1e-13);

    // 4. Non-nested comparison with disjoint models AND overlapping models (shared factor 0).
    let cmp_disjoint =
        barillas_shanken_non_nested_test("ModelA", &f1, "ModelB", &f2, &cfg).expect("disjoint");
    assert!(!cmp_disjoint.is_degenerate_nested);
    assert!(cmp_disjoint.se_diff_iid > 0.0);
    assert!(cmp_disjoint.se_diff_hac > 0.0);

    // Overlapping models: Model A = [0, 1], Model B = [0, 2, 3].
    let mut b_overlap_data = Vec::with_capacity(3 * t);
    b_overlap_data.extend_from_slice(&src[0..t]);
    b_overlap_data.extend_from_slice(&src[2 * t..4 * t]);
    let b_overlap = Matrix::from_vec(3, t, b_overlap_data).expect("b overlap");
    let cmp_overlap =
        barillas_shanken_non_nested_test("FF_A", &f1, "Q_B", &b_overlap, &cfg).expect("overlap");
    assert_eq!(cmp_overlap.a_spans_b.k2, 2);
    assert_eq!(cmp_overlap.b_spans_a.k2, 1);

    // Identical models trigger degenerate nested flag cleanly.
    let cmp_same =
        barillas_shanken_non_nested_test("Same1", &f1, "Same2", &f1, &cfg).expect("same");
    assert!(cmp_same.is_degenerate_nested);
    assert_eq!(cmp_same.a_spans_b.k2, 0);

    // 5. GMM / Newey-West HAC spanning test.
    let hac_span = barillas_shanken_hac_spanning_test(&f1, &f2, &cfg).expect("hac span");
    assert_eq!(hac_span.alpha_se_hac.len(), 3);
    assert!(hac_span.wald_hac_stat >= 0.0);
    assert!((0.0..=1.0).contains(&hac_span.wald_hac_pvalue));
}

#[test]
fn test_io_csv_streaming_and_json() {
    let m = Matrix::from_vec(2, 3, vec![1.25, -2.5, 3.125, 0.0, 4.75, -9.5]).expect("m");
    let headers = vec!["c1".to_string(), "c2".to_string(), "c3".to_string()];
    let csv = matrix_to_csv(&m, Some(&headers)).expect("to csv");
    let parsed = parse_csv(&csv, CsvConfig::default()).expect("parse");
    let roundtrip = parsed.to_numeric_matrix(0).expect("matrix");
    assert!(m.max_abs_diff(&roundtrip).expect("diff") < 1e-13);

    // Streaming reader with mixed string / i64 / f64 columns, leading space before quotes, and CsvStreamReader.
    let mixed = "name,id,t_stat\n \"SMB, size\",101,3.25\n\"HML \"\"val\"\"\",102,-2.10\n";
    let tbl = read_csv_reader(Cursor::new(mixed.as_bytes()), CsvConfig::default()).expect("stream");
    assert_eq!(tbl.col_index("t_stat").expect("idx"), 2);
    assert_eq!(
        tbl.col_str(0).expect("str"),
        vec!["SMB, size", "HML \"val\""]
    );
    assert_eq!(tbl.col_i64(1).expect("i64"), vec![101, 102]);
    assert!(max_abs_err(&tbl.col_f64(2).expect("f64"), &[3.25, -2.10]) < 1e-15);

    let mut row_stream = CsvStreamReader::new(Cursor::new(mixed.as_bytes()), CsvConfig::default())
        .expect("row stream");
    assert_eq!(row_stream.headers(), &["name", "id", "t_stat"]);
    let r1 = row_stream.next_f64_row(1).expect("r1").expect("some r1");
    let r2 = row_stream.next_f64_row(1).expect("r2").expect("some r2");
    assert!(row_stream.next_f64_row(1).expect("eof").is_none());
    assert!(max_abs_err(&r1, &[101.0, 3.25]) < 1e-15);
    assert!(max_abs_err(&r2, &[102.0, -2.10]) < 1e-15);

    // JSON serializer formatting & escaping.
    let val = JsonValue::Object(vec![
        (
            "label".to_string(),
            JsonValue::String("a\"b\\c\nd".to_string()),
        ),
        ("ok".to_string(), JsonValue::Bool(true)),
        ("vals".to_string(), JsonValue::from_f64_slice(&[1.0, 2.5])),
    ]);
    let compact = val.to_compact_string();
    assert!(compact.contains("\"a\\\"b\\\\c\\nd\""));
    assert!(compact.contains("\"ok\":true"));
}

#[test]
fn test_full_benchmark_scale_end_to_end() {
    // Full benchmark specification: N=500 stocks, T=360 months, L=10 characteristics, K=5 factors.
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig::full_benchmark()).expect("full sim");
    assert_eq!(sim.panel.n_assets(), 500);
    assert_eq!(sim.panel.n_periods(), 360);
    assert_eq!(sim.panel.n_characteristics(), Some(10));

    let pca = asymptotic_pca(&sim.panel, &PcaConfig::new(5)).expect("full pca");
    assert_eq!(pca.dual_form, PcaDualForm::SmallT);
    assert_eq!(pca.eigenvalues.len(), 5);
    assert!((pca.total_r2 - pca.cumulative_variance_ratio[4]).abs() < 1e-11);

    let ipca = fit_ipca(&sim.panel, &IpcaConfig::restricted(5)).expect("full ipca");
    assert!(ipca.converged);
    assert!(ipca.total_r2 > 0.15 && ipca.total_r2 < 0.85);

    let gx = giglio_xiu_three_pass(
        &sim.panel.returns,
        &sim.candidate_factors,
        None,
        &ThreePassConfig::new(5),
    )
    .expect("full gx");
    assert_eq!(gx.risk_premia.len(), 4);

    let zoo = simulate_factor_zoo(&FactorZooDgpConfig::full_benchmark()).expect("full zoo");
    let hyps: Vec<FactorHypothesis> = zoo
        .factor_names
        .iter()
        .zip(zoo.t_stats_ols.iter())
        .map(|(n, &t)| FactorHypothesis::new(n.clone(), t))
        .collect();
    let hlz = evaluate_factor_zoo(&hyps, &MultipleTestingConfig::default()).expect("full hlz");
    assert_eq!(hlz.m_effective, 315);
    assert!(hlz.n_rejected_bhy <= hlz.n_rejected_bh);
}
