# factor-rs

**Empirical Asset Pricing in Pure Base Rust** — Connor-Korajczyk (1986) Asymptotic PCA, Kelly-Pruitt-Su (2019) Instrumented PCA (IPCA), Giglio-Xiu (2021) 3-Pass Omitted-Factor-Robust Risk Premia, Harvey-Liu-Zhu (2016) Factor-Zoo Multiple Testing, and Barillas-Shanken (2017) Squared Sharpe Alpha & GRS Spanning Tests.

[![Rust](https://img.shields.io/badge/rust-std%20only%20%7C%200%20deps-000000?logo=rust)](crates/factor-core/Cargo.toml)
[![Safety](https://img.shields.io/badge/unsafe-forbid-2ea44f)](crates/factor-core/src/lib.rs)
[![Parity](https://img.shields.io/badge/parity-%E2%89%A4%201e--8%20(1%2C213%2F1%2C213)-1f6feb)](#numerical-parity--verification)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

`factor-rs` (`factor-core` + `factor-cli`, v0.1.0) implements a self-contained empirical asset pricing suite in strict IEEE-754 `f64` Rust with **zero external dependencies**. On the macro-anchored scale panel (`scale.csv`: $N = 500$ assets, $T = 360$ months, $L = 10$ characteristics, $K = 5$ latent factors, $D = 4$ candidate factors), the compiled CLI matches Python/NumPy/SciPy, R 4.6.2, and StataNow 19.5 SE to better than $10^{-10}$ across **1,213 automated cross-engine checks** (parity target $10^{-8}$) while completing the matched 7-stage pipeline on `b1` in **43.58 ms** warm median (**1.74× faster compute** and **29.5% lower peak RSS** than NumPy/SciPy).

---

## Why Pure Base Rust Matters for Asset Pricing

Empirical cross-sectional asset pricing faces two distinct bottlenecks:

1. **Computational.** Large equity panels require repeated cross-sectional Gram products ($R'R$ or $Z_t'Z_t$), symmetric eigendecompositions, alternating least squares (ALS) updates over time-varying factor loadings, and thousands of wild residual bootstrap replications. Interpreted Python, R, and Stata pipelines incur substantial loop overhead, redundant memory allocations, and high resident memory footprints when orchestrating these steps.
2. **Reproducibility & Archival Longevity.** Replication packages backed by C/Fortran BLAS/LAPACK bindings, platform-specific OpenBLAS/MKL builds, or deep dependency trees routinely break or drift numerically across OS upgrades and multi-year journal lifecycles.

`factor-rs` resolves both without compromising econometric rigor:

- **Zero external crates.** `[dependencies]` in [`crates/factor-core/Cargo.toml`](crates/factor-core/Cargo.toml) is empty. [`crates/factor-cli/Cargo.toml`](crates/factor-cli/Cargo.toml) depends exclusively on `factor-core` (including hand-written `std` CLI parsing, CSV/JSON readers and writers, linear algebra, special functions, and PRNG). [`Cargo.lock`](Cargo.lock) contains only `factor-core` and `factor-cli`.
- **Memory & panic safety.** Both crates enforce `#![forbid(unsafe_code)]`, with zero `unwrap()` or `expect()` calls in library or CLI code; every fallible routine returns `Result<T, FactorError>`.
- **Strict IEEE-754 `f64` stability.** Inner products and reverse harmonic sums use Neumaier compensated summation, moments use Welford's online algorithm, Euclidean norms use overflow/underflow-safe rescaling, linear solvers and eigensolvers use strictly scale-invariant relative tolerances, and parallel `std::thread::scope` bootstrap workers use deterministically jumped `Xoshiro256StarStar` streams.
- **Single-command compilation anywhere `rustc` exists.** No C compiler, no Fortran runtime, no BLAS/LAPACK discovery, and no network downloads required to build.

---

## Live Measured Benchmarks

All figures below come directly from [`benchmarks/results.json`](benchmarks/results.json) (captured `2026-12-29T11:36:44Z`) and [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json). Every engine exited cleanly with code `0` (`primary_rc=0`, `r_rc=0`, `stata_rc=0`, `m4_rc=0`, `ms5_rc=0`); no engine failed or was skipped.

> **Benchmark scope note (important for fair reading).** The fleet `factor-cli bench` entries stored inside [`benchmarks/results.json`](benchmarks/results.json) (`rust_b1`, `rust_m4`, `rust_m5`, `rust_mm4`, `rust_ms5`) executed the **6-stage** `scale.csv` pipeline (`PCA`, `IPCA restricted`, `IPCA unrestricted`, `premia inference`, `Sharpe/GRS/BKRS`, `HLZ`) without `--factors`, whereas `python_b1`, `python_m4`, `r_m5`, and `stata_mm4` executed the **7-stage** pipeline including Giglio-Xiu 3-pass (`three_pass_ms`). Table 1 reports the exact fleet measurements from `results.json` with both raw and 3-pass-excluded ratios; Table 2 reports the **exact matched 7-stage** comparison on `b1` (Rust with `--factors` vs Python) from `parity_summary.json`.

### Table 1 — Fleet Live Measured Timings (`scale.csv`: $N = 500, T = 360, L = 10, K = 5$, 180,000 rows, 3 warm runs)

Source: [`benchmarks/results.json`](benchmarks/results.json).

| Engine / Key | Host & Runtime | Pipeline Scope | Load (ms) | Cold Compute (ms) | Warm Median (ms) | Warm Runs (ms) | vs Same-Host Rust (Raw / Excl. 3-Pass) |
|---|---|---|---:|---:|---:|---|---|
| `rust_b1` | `b1` (AMD Ryzen 7 6800H, 16T, Linux) | 6-stage (no `--factors`) | 296.72 | 54.65 | **30.18** | 30.18, 31.35, 30.09 | 1.00× (baseline) |
| `python_b1` | `b1` (Python 3.12.3 / NumPy 2.6.0, 253.66 MiB RSS) | 7-stage (`three_pass` = 11.47 ms; 6-stage = 64.44 ms) | 98.08 | 107.13 | 75.90 | 75.78, 75.90, 137.04 | 2.51× / 2.14× |
| `rust_m4` | `m4` (Apple M4, 10T, macOS) | 6-stage (no `--factors`) | 162.68 | 13.26 | **12.87** | 12.91, 12.87, 12.82 | 1.00× (baseline on `m4`) |
| `python_m4` | `m4` (Python 3.12.13 / NumPy 2.6.0, 227.70 MiB RSS) | 7-stage (`three_pass` = 6.48 ms; 6-stage = 27.20 ms) | 48.67 | 34.45 | 33.68 | 33.87, 33.64, 33.68 | 2.62× / 2.11× |
| `rust_m5` | `m5` (Apple M5, 10T, macOS) | 6-stage (no `--factors`) | 147.24 | 12.74 | **12.48** | 12.16, 12.48, 12.57 | 1.00× (baseline on `m5`) |
| `r_m5` | `m5` (R 4.6.2, macOS) | 7-stage (`three_pass` = 23.00 ms; 6-stage = 165.00 ms) | 29.00 | 189.00 | 188.00 | 187.00, 198.00, 188.00 | 15.06× / 13.22× |
| `rust_mm4` | `mm4` (Mac Mini M4, 10T, macOS) | 6-stage (no `--factors`) | 188.69 | 15.14 | **14.53** | 14.55, 14.53, 14.51 | 1.00× (baseline on `mm4`) |
| `stata_mm4` | `mm4` (StataNow 19.5 SE, macOS) | 7-stage (`three_pass` = 50.00 ms; 6-stage = 140.00 ms) | 561.00 | 191.00 | 190.00 | 190.00, 190.00, 188.00 | 13.07× / 9.63× |
| `rust_ms5` | `ms5` (Apple Silicon, 18T, macOS) | 6-stage (no `--factors`) | 133.27 | 14.56 | **13.56** | 13.56, 13.47, 13.74 | Cross-host Rust reference |

### Table 2 — Exact Matched 7-Stage Comparison on `b1` (Rust `--factors` vs Python)

Source: [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) (AMD Ryzen 7 6800H, 16 threads, Linux x86_64).

| Dataset | Rust Load / Cold / Warm Median (ms) | Rust Peak RSS (MiB) | Python Load / Cold / Warm Median (ms) | Python Peak RSS (MiB) | Warm Compute Speedup | Cold Total Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `scale.csv + scale_factors.csv` ($N=500, T=360, L=10, K=5, D=4$) | 311.02 / 43.10 / **43.58** | **178.75** | 98.08 / 107.13 / 75.90 | 253.66 | **1.74×** | 0.58× |
| `parity.csv + parity_factors.csv` ($N=100, T=120, L=10, K=5, D=4$) | 19.54 / 25.75 / 25.76 | 31.16 | 16.26 / 24.50 / **23.04** | — | **0.89×** | 0.90× |

### Stage-Level Warm Median Breakdown (`scale.csv`, ms)

Source: [`benchmarks/results.json`](benchmarks/results.json).

| Engine | `pca` | `managed` | `ipca_restricted` | `ipca_unrestricted` | `premia` | `sharpe` | `hlz` | `three_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `python_b1` | 9.89 | 33.36 | 8.02 | 8.08 | 0.83 | 0.86 | 2.93 | 11.47 |
| `python_m4` | 6.06 | 12.43 | 3.58 | 3.77 | 0.22 | 0.26 | 0.89 | 6.48 |
| `r_m5` | 21.00 | 6.00 | 41.00 | 43.00 | 0.00 | 1.00 | 51.00 | 23.00 |
| `stata_mm4` | 50.00 | 11.00 | 34.00 | 35.00 | 0.00 | 0.00 | 10.00 | 50.00 |

### Real Empirical Validation & Data Provenance

Full dataset provenance is documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

- **Pure-real validation (`real_acm_term_premia.csv`, zero synthetic observations):** $N = 10$ maturities (1Y–10Y) × $T = 785$ months (`1961-07` to `2026-11`) of monthly first-differences of Federal Reserve Bank of New York Adrian-Crump-Moench (ACM) Treasury term premia. The affine 5-factor term-structure model exhibits an exact numerical rank-5 cliff ($\hat{\mu}_1 = 3.909 \times 10^{-6}$, $\hat{\mu}_5 = 2.131 \times 10^{-11}$, $\hat{\mu}_6 = 3.810 \times 10^{-22}$; top-3 cumulative $R^2 = 0.999593$). Compute times on this panel: `python_b1` `1.97 ms`, `python_m4` `0.87 ms`, `r_m5` `5.00 ms`, `stata_mm4` `1.00 ms`.
- **Macro-anchored benchmark panels (`parity.csv`, `scale.csv`):** Historical latent factor innovations are constructed by SVD-orthonormalizing real public monthly macro series (Robert J. Shiller *Irrational Exuberance* S&P 500/Treasury/CPI/Excess CAPE Yield, NY Fed ACM 10Y term premia, and Cboe VIX), combined with deterministic AR(1) cross-sectionally standardized firm characteristics and simulated idiosyncratic equity returns (`seed = 42`). They are parity/performance benchmarks, not CRSP/Compustat stock returns.
- **Standalone HLZ factor zoo:** `parity_zoo.csv` ($M = 200$: `python_b1` `3.12 ms`, `python_m4` `0.88 ms`, `r_m5` `23.00 ms`, `stata_mm4` `4.00 ms`) and `scale_zoo.csv` ($M = 315$: `python_b1` `2.65 ms`, `python_m4` `0.77 ms`, `r_m5` `32.00 ms`, `stata_mm4` `4.00 ms`).

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, numerical stability rules, and edge-case specifications live in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Connor & Korajczyk (1986, JFE) Asymptotic PCA

Given an $N \times T$ panel of excess returns $R$ (optionally demeaned by `None`, `TimeSeries`, `CrossSection`, or `Double` to form $\tilde{R}$), the solver automatically forms the smaller dual Gram matrix:

$$\Omega_T = \frac{1}{NT}\tilde{R}'\tilde{R} \in \mathbb{R}^{T \times T} \quad (T \le N), \qquad \Omega_N = \frac{1}{NT}\tilde{R}\tilde{R}' \in \mathbb{R}^{N \times N} \quad (N < T).$$

Top-$K$ eigenpairs are extracted via **Cyclic Jacobi** (scale-invariant threshold rotations) or **Thick-Restart Symmetric Lanczos** (Kahan-Parlett double modified Gram-Schmidt reorthogonalization), supporting both `FactorsOrthogonal` ($\frac{1}{T}\hat{F}\hat{F}' = I_K, \frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = D_K$) and `LoadingsOrthogonal` ($\frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = I_K$) normalizations. Factor-count selection implements Bai & Ng (2002) $IC_{p1..p3}$, $PC_{p1..p3}$ (with $C_{NT}^2 = \min(N, T)$) and Ahn & Horenstein (2013) eigenvalue/growth ratios:

$$ER(k) = \frac{\hat{\mu}_k}{\hat{\mu}_{k+1}}, \qquad GR(k) = \frac{\ln(1 + \hat{\mu}_k / V(k))}{\ln(1 + \hat{\mu}_{k+1} / V(k+1))}.$$

Unbalanced panels support Connor-Korajczyk (1987) pairwise Gram matrices and Stock-Watson (2002) iterative EM imputation.

### 2. Kelly, Pruitt & Su (2019, JFE) Instrumented PCA (IPCA)

Models dynamically varying loadings and optional pricing errors as linear functions of observable characteristics $Z_t \in \mathbb{R}^{N_t \times L}$:

$$r_{t+1} = Z_t \Gamma_\alpha + Z_t \Gamma_\beta f_{t+1} + \varepsilon_{t+1}^*, \qquad \tilde{f}_{t+1} = \begin{cases} f_{t+1} & \text{restricted } (\Gamma_\alpha = 0), \\ [f_{t+1}', 1]' & \text{unrestricted } (\Gamma_\alpha \text{ free}). \end{cases}$$

Using KPS managed-portfolio sufficiency ($x_{t+1} = \frac{1}{N_t} Z_t' r_{t+1}$, $W_t = \frac{1}{N_t} Z_t' Z_t$), each Alternating Least Squares (ALS) iteration solves two exact closed-form SPD systems:

- **Step A (per-period factor update):** $(\Gamma_\beta' W_t \Gamma_\beta) f_{t+1} = \Gamma_\beta'(x_{t+1} - W_t \Gamma_\alpha)$.
- **Step B (Kronecker loading update):** $\left[\sum_{t=1}^T N_t (\tilde{f}_{t+1}\tilde{f}_{t+1}' \otimes W_t) + \rho I_{Lp}\right] \operatorname{vec}(\Gamma) = \sum_{t=1}^T N_t \operatorname{vec}(x_{t+1}\tilde{f}_{t+1}')$.

Every iteration enforces canonical identification: $\Gamma_\beta'\Gamma_\beta = I_K$, $\Gamma_\beta'\Gamma_\alpha = 0$, diagonal descending $\frac{1}{T}FF'$, and $\bar{f}_k \ge 0$. Reports panel and managed-portfolio $R^2_{\text{total}}$ and $R^2_{\text{pred}}$, plus parallel wild residual bootstrap tests for $H_0: \Gamma_\alpha = 0$ and characteristic significance $H_0: \gamma_{\beta,\ell} = 0$ (Student-$t_5 \cdot \sqrt{3/5}$, Rademacher, Mammen, or Normal multipliers).

### 3. Giglio & Xiu (2021, JPE) 3-Pass Omitted-Factor-Robust Estimator

Recovers the rotation-invariant risk premium $\lambda_g = \eta \gamma$ of observed, possibly noisy candidate factors $g_t \in \mathbb{R}^D$ without observing all latent pricing factors:

1. **Pass 1 (PCA on time-demeaned returns $\bar{R} = R M_T$):** Extract $\hat{V} \in \mathbb{R}^{K \times T}$ ($\frac{1}{T}\hat{V}\hat{V}' = I_K$) and $\hat{\beta} = \frac{1}{T}\bar{R}\hat{V}'$.
2. **Pass 2 (Cross-sectional OLS):** $\hat{\gamma} = (\hat{\beta}'\hat{\beta})^{-1}\hat{\beta}'\bar{r}$ (or with free zero-beta intercept $\hat{\gamma}_0$).
3. **Pass 3 (Time-series factor projection):** $\hat{\eta} = \frac{1}{T}\bar{G}\hat{V}'$, $\hat{Z} = \bar{G} - \hat{\eta}\hat{V}$, and $\hat{\lambda}_g = \hat{\eta}\hat{\gamma}$.

Asymptotic inference uses the GX (2021, Theorem 3) influence function $\hat{\psi}_t = \hat{\eta}\hat{v}_t + \hat{z}_t(\hat{\gamma}'\hat{\Sigma}_v^{-1}\hat{v}_t)$ for both i.i.d. ($\frac{1}{T}[\hat{\eta}\hat{\Sigma}_v\hat{\eta}' + (\hat{\gamma}'\hat{\Sigma}_v^{-1}\hat{\gamma})\hat{\Sigma}_z]$) and Newey-West (1987) Bartlett-kernel HAC covariances, alongside weak-factor $F(K, T - K - 1)$ diagnostics and $K$-sensitivity grids.

### 4. Harvey, Liu & Zhu (2016, RFS) Factor-Zoo Multiple Testing

Given $M$ test statistics $t_1, \dots, t_M$ (Standard Normal or Student-$t_{\nu_i}$), effective test count $M_{\text{eff}} \ge M$, and sorted raw $p$-values $p_{(1)} \le \dots \le p_{(M)}$:

- **Bonferroni (FWER):** $p_{(i)}^{\text{Bonf}} = \min(1, M_{\text{eff}} p_{(i)})$.
- **Holm (1979, step-down FWER):** $p_{(i)}^{\text{Holm}} = \min(1, \max_{j \le i} (M_{\text{eff}} - j + 1) p_{(j)})$.
- **Benjamini & Hochberg (1995, step-up FDR):** $p_{(i)}^{\text{BH}} = \min(1, \min_{j \ge i} \frac{M_{\text{eff}}}{j} p_{(j)})$.
- **Benjamini, Hochberg & Yekutieli (2001, step-up FDR, arbitrary dependence):** $p_{(i)}^{\text{BHY}} = \min(1, \min_{j \ge i} \frac{M_{\text{eff}} c(M_{\text{eff}})}{j} p_{(j)})$, with $c(M_{\text{eff}}) = \sum_{j=1}^{M_{\text{eff}}} j^{-1}$ summed in reverse via Neumaier (Euler-Maclaurin for $M_{\text{eff}} > 10^7$).

Also provides implied $t$-statistic hurdles, Harvey & Liu (2015) haircut Sharpe ratios, and Romano & Wolf (2005) step-down FWER with null-recentered Rademacher sign permutations.

### 5. Barillas & Shanken (2017, RFS) Squared Sharpe Alpha & GRS Spanning Tests

For tradable factor returns $F \in \mathbb{R}^{K \times T}$ with sample mean $\bar{f}$ and MLE covariance $\hat{\Sigma}_f = \frac{1}{T}\sum_t (f_t - \bar{f})(f_t - \bar{f})'$:

$$\widehat{\operatorname{Sh}}^2(F) = \bar{f}'\hat{\Sigma}_f^{-1}\bar{f}, \qquad \widehat{\operatorname{Sh}}^2_{\text{unbiased}}(F) = \frac{T - K - 2}{T}\widehat{\operatorname{Sh}}^2(F) - \frac{K}{T}.$$

For nested spanning regression $f_{2,t} = \alpha + B f_{1,t} + \varepsilon_t$ ($K_1$ benchmark, $K_2$ excluded factors), the exact Schur-complement identity $\Delta\widehat{\operatorname{Sh}}^2 = \widehat{\operatorname{Sh}}^2(F_1, F_2) - \widehat{\operatorname{Sh}}^2(F_1) \equiv \hat{\alpha}'\hat{\Sigma}_\varepsilon^{-1}\hat{\alpha}$ yields the exact GRS (1989) $F$-statistic:

$$F_{\text{GRS}} = \frac{T - K_1 - K_2}{K_2} \cdot \frac{\Delta\widehat{\operatorname{Sh}}^2}{1 + \widehat{\operatorname{Sh}}^2(F_1)} \sim F(K_2, T - K_1 - K_2).$$

Also implements GMM-HAC spanning tests and Barillas, Kan, Robotti & Shanken (2020) non-nested $\Delta\widehat{\operatorname{Sh}}^2$ delta-method $z$-tests.

### Academic References

- **Ahn, S. C., & Horenstein, A. R. (2013).** Eigenvalue ratio test for the number of factors. *Econometrica*, 81(3), 1203–1227.
- **Bai, J., & Ng, S. (2002).** Determining the number of factors in approximate factor models. *Econometrica*, 70(1), 191–221.
- **Barillas, F., & Shanken, J. (2017).** Which alpha? *The Review of Financial Studies*, 30(4), 1316–1338.
- **Barillas, F., Kan, R., Robotti, C., & Shanken, J. (2020).** Model comparison with Sharpe ratios. *Journal of Financial and Quantitative Analysis*, 55(6), 1840–1874.
- **Benjamini, Y., & Hochberg, Y. (1995).** Controlling the false discovery rate. *JRSS Series B*, 57(1), 289–300.
- **Benjamini, Y., & Yekutieli, D. (2001).** The control of the false discovery rate in multiple testing under dependency. *The Annals of Statistics*, 29(4), 1165–1188.
- **Connor, G., & Korajczyk, R. A. (1986).** Performance measurement with the arbitrage pricing theory: A new framework for analysis. *Journal of Financial Economics*, 15(3), 373–394.
- **Gibbons, M. R., Ross, S. A., & Shanken, J. (1989).** A test of the efficiency of a given portfolio. *Econometrica*, 57(5), 1121–1152.
- **Giglio, S., & Xiu, D. (2021).** Asset pricing with omitted factors. *Journal of Political Economy*, 129(7), 1947–1990.
- **Harvey, C. R., & Liu, Y. (2015).** Backtesting. *The Journal of Portfolio Management*, 42(1), 13–28.
- **Harvey, C. R., Liu, Y., & Zhu, H. (2016).** ... and the cross-section of expected returns. *The Review of Financial Studies*, 29(1), 5–68.
- **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- **Kelly, B. T., Pruitt, S., & Su, Y. (2019).** Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics*, 134(3), 501–524.
- **Newey, W. K., & West, K. D. (1987, 1994).** HAC covariance matrix estimation (*Econometrica*, 55, 703–708) and automatic lag selection (*Review of Economic Studies*, 61, 631–653).
- **Romano, J. P., & Wolf, M. (2005).** Stepwise multiple testing as formalized data snooping. *Econometrica*, 73(4), 1237–1282.
- **Stock, J. H., & Watson, M. W. (2002).** Forecasting using principal components from a large number of predictors. *JASA*, 97(460), 1167–1179.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

### CLI Commands (`target/release/factor-cli`)

```bash
# Self-contained demonstration across all 5 core estimators
./target/release/factor-cli demo

# Full estimator pipeline on CSV data (emits JSON with elapsed_ms)
./target/release/factor-cli estimate --input benchmarks/data/parity.csv --factors benchmarks/data/parity_factors.csv -k 5 --output out.json

# Full machine-readable parity export
./target/release/factor-cli parity --input benchmarks/data/parity.csv --factors benchmarks/data/parity_factors.csv -k 5 --output parity.json

# Cold + warm end-to-end benchmark (median ms + key estimates)
./target/release/factor-cli bench --input benchmarks/data/scale.csv --factors benchmarks/data/scale_factors.csv -k 5 --runs 3 --threads 16

# Standalone estimator commands & metadata
./target/release/factor-cli pca --input benchmarks/data/real_acm_term_premia.csv -k 3 --k-max 3
./target/release/factor-cli ipca --input benchmarks/data/parity.csv -k 5 --include-alpha
./target/release/factor-cli three-pass --returns returns.csv --factors factors.csv -k 5 --zero-beta
./target/release/factor-cli hlz --input benchmarks/data/scale_zoo.csv --alpha 0.05
./target/release/factor-cli sharpe --factors factors.csv --benchmark benchmark.csv
./target/release/factor-cli info
```

### Rust Library API (`factor-core`)

```rust
use factor_core::{
    asymptotic_pca, barillas_shanken_spanning_test, evaluate_factor_zoo, fit_ipca,
    giglio_xiu_three_pass, simulate_benchmark_panel, squared_sharpe, BenchmarkDgpConfig,
    FactorHypothesis, IpcaConfig, MultipleTestingConfig, PcaConfig, Result, SharpeTestConfig,
    ThreePassConfig,
};

fn main() -> Result<()> {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig::parity_preset())?;

    // 1. Connor-Korajczyk (1986) Asymptotic PCA + Bai-Ng / Ahn-Horenstein IC
    let mut pca_cfg = PcaConfig::new(5);
    pca_cfg.max_factors_ic = Some(8);
    let pca = asymptotic_pca(&sim.panel, &pca_cfg)?;

    // 2. Kelly-Pruitt-Su (2019) Restricted IPCA (ALS)
    let ipca = fit_ipca(&sim.panel, &IpcaConfig::restricted(5))?;

    // 3. Giglio-Xiu (2021) 3-Pass omitted-factor-robust risk premia
    let gx = giglio_xiu_three_pass(
        &sim.panel.returns,
        &sim.candidate_factors,
        Some(&sim.candidate_names),
        &ThreePassConfig::new(5),
    )?;

    // 4. Harvey-Liu-Zhu (2016) Bonferroni / Holm / BH / BHY multiple testing
    let hyps: Vec<FactorHypothesis> = gx
        .diagnostics
        .iter()
        .map(|d| FactorHypothesis::new(&d.name, d.t_stat_hac))
        .collect();
    let hlz = evaluate_factor_zoo(&hyps, &MultipleTestingConfig::default())?;

    // 5. Barillas-Shanken (2017) Squared Sharpe & GRS spanning test
    let sh = squared_sharpe(&pca.factors, &SharpeTestConfig::default())?;
    let f1 = pca.factors.slice_rows(0..2)?;
    let f2 = pca.factors.slice_rows(2..5)?;
    let span = barillas_shanken_spanning_test(&f1, &f2, &SharpeTestConfig::default())?;

    println!(
        "PCA R2={:.4} | IPCA R2={:.4} | Sh2={:.4} | GRS F={:.4} | BHY rej={}",
        pca.total_r2, ipca.total_r2, sh.sh2_sample, span.grs_f_stat, hlz.n_rejected_bhy
    );
    Ok(())
}
```

### Python, R & Stata Wrappers (Zero Extra Crates)

After building `factor-cli` (`cargo build --release`), Economics and Finance researchers can call the compiled Rust engine directly from Python, R, or Stata with zero compiled C/PyO3/extendr bindings and zero extra crates. Each wrapper auto-discovers `factor-cli` via `FACTOR_CLI_BIN`, `$CARGO_TARGET_DIR`, `target/release/`, or `PATH`, marshals inputs to temporary CSVs at full IEEE-754 double precision, and parses `factor-cli --json --full` output back into native objects.

**Python (`wrappers/python/factor_py.py` — stdlib + NumPy):**

```python
import sys
sys.path.insert(0, "wrappers/python")
import factor_py as fp

pca = fp.pca("benchmarks/data/real_acm_term_premia.csv", k=3, k_max=3)  # returns NumPy arrays
ipca = fp.ipca("benchmarks/data/parity.csv", k=5, include_alpha=True)
gx = fp.three_pass(returns_nt, candidate_factors_dt, k=5, zero_beta=True)
hlz = fp.hlz({"MKT": 4.5, "SMB": 2.1, "HML": 3.4}, alpha=0.05)
sh = fp.sharpe(benchmark_k1t, test_factors_k2t)
```

Verify with runnable doctests and end-to-end showcase: `python3 -m doctest -v wrappers/python/factor_py.py && python3 wrappers/python/factor_py.py`.

**R (`wrappers/r/factor.R` — `data.table::fwrite` + tidy R lists/data.frames):**

```r
source("wrappers/r/factor.R")

pca  <- factor_pca("benchmarks/data/real_acm_term_premia.csv", k = 3, k_max = 3)
ipca <- factor_ipca(panel_df, k = 5, include_alpha = TRUE)
gx   <- factor_three_pass(returns_mat, factors_mat, k = 5, zero_beta = TRUE)
hlz  <- factor_hlz(c(MKT = 4.5, SMB = 2.1, HML = 3.4), alpha = 0.05)  # hlz$tests data.frame
sh   <- factor_sharpe(bench_mat, test_mat)                             # sh$summary data.frame
```

**Stata (`wrappers/stata/factor.ado` — built-in Stata + Mata, stores `e()` / `r()`):**

```stata
adopath + "wrappers/stata"

factor pca r1-r50, k(5) kmax(8) demean(ts)             // e(total_r2), e(k_opt_ic1), e(loadings), e(factors)
factor ipca ret char1-char10, id(permno) time(ym) k(5) alpha  // e(total_r2), e(gamma_beta), e(gamma_alpha)
factor threepass, returns(r1-r50) factors(mkt smb hml) k(5)   // posts e(b), HAC e(V) -> `ereturn display`, `test`
factor hlz t_stat, name(factor_name) alpha(0.05)        // r(n_rejected_bhy), r(t_hurdle_bhy_first), r(tests)
factor sharpe, benchmark(mkt smb hml) factors(rmw cma)  // r(delta_sh2), r(grs_f_stat), r(p_value), r(betas)
```

---

## Numerical Parity & Verification

Target parity tolerance across every numerical output is **`1e-8`** against the Python/NumPy/SciPy reference oracle (`benchmarks/bench_python.py`). Sign-ambiguous eigenvectors and factor loadings are aligned per column/row prior to comparison.

| Comparison | Checks | Worst Overall `max_abs_diff` | Key `scale` / `real_acm` Max Diffs | Source |
|---|---:|---:|---|---|
| **Rust vs Python** | **405 / 405 PASS** | `1.33e-11` (`real_acm.pca.ic.gr_ratio`) | `scale.three_pass` `1.28e-13`; `scale.pca` `4.35e-14`; `scale.hlz_asset_means` `1.32e-14`; `scale.sharpe` `7.11e-15`; `scale.ipca_restricted` `2.18e-15` | [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) |
| **R 4.6.2 vs Python** | **404 / 404 PASS** | `4.70e-11` (`r.real_acm.pca.ic.gr_ratio`) | `scale.ipca_restricted` `2.00e-11`; `scale.three_pass` `3.23e-13`; `scale.pca` `6.57e-14`; `scale.sharpe` `4.09e-14`; `scale.hlz_asset_means` `7.33e-15` | [`benchmarks/results.json`](benchmarks/results.json) |
| **StataNow 19.5 SE vs Python** | **404 / 404 PASS** | `9.67e-11` (`stata.real_acm.pca.ic.gr_ratio`) | `scale.ipca_restricted` `1.34e-11`; `scale.three_pass` `2.95e-13`; `scale.pca` `6.66e-14`; `scale.sharpe` `2.49e-14`; `scale.hlz_asset_means` `7.33e-15` | [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), [`benchmarks/results.json`](benchmarks/results.json) |

All **809 / 809** checks in `benchmarks/parity_summary.json` (Rust + StataNow vs Python) and **404 / 404** R checks computed directly from `benchmarks/results.json` pass (**1,213 / 1,213** total). StataNow's built-in command cross-checks (`benchmarks/results.json`) also match its Mata implementation to machine precision: `pcamat` `1.73e-18`, Pass 2 `regress` `2.78e-17`, Pass 3 `regress` `2.22e-16`, `newey` lag 4 `1.39e-17`. Full audit findings and fixes (15 numerical/econometric defects and 5 benchmark-fairness fixes) are recorded in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

### Reproducing Local CI & Parity Checks

```bash
# Local CI (zero .github/workflows, fmt, clippy -D warnings, release tests)
bash scripts/verify.sh

# Regenerate datasets from $REAL_DATA_DIR & verify cross-engine parity
python3 benchmarks/generate_data.py
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where pure base Rust wins most:** Large panels ($N \ge 500, T \ge 360$), managed-portfolio aggregation ($Z_t'Z_t$) and ALS iterations, parallel wild residual bootstraps (`std::thread::scope` + jumped `Xoshiro256StarStar`), low memory footprint (`178.75 MiB` vs Python `253.66 MiB` on `scale.csv`), Apple Silicon cache/memory bandwidth (`12.48–14.53 ms` on M4/M5), and zero-dependency archival reproducibility.
- **Small panels:** On `parity.csv` ($N = 100, T = 120$), Rust (`25.76 ms`) trails NumPy/OpenBLAS (`23.04 ms`, `0.89×`) because vendor BLAS outperforms unblocked pure-Rust loops plus thread-dispatch overhead on tiny dense matrices.
- **Long-panel CSV parsing:** `factor-cli` parses 180,000 long-panel rows single-threaded via `BTreeMap<String, usize>` key lookups (`296.72–311.02 ms` on `b1`) to preserve zero dependencies. This is faster than StataNow `import delimited` (`561.00 ms`), but slower than pandas (`98.08 ms`) and R (`29.00 ms`).
- **Multi-core scaling plateau:** `std::thread::scope` accelerates Gram products, Lanczos matvecs, period-level IPCA updates, and bootstrap draws, whereas Cyclic Jacobi sweeps remain serial and $360 \times 360$ matrices saturate around 8–10 cores (18-thread `rust_ms5` at `13.56 ms` trails 10-thread `rust_m5` at `12.48 ms`).
- **Known edge cases & scope:** Exact rank-deficient panels (such as the 5-factor NY Fed ACM affine term-premia panel) require setting `--k-max` strictly inside the positive-eigenvalue subspace. Weakly spanned candidate factors in Giglio-Xiu Pass 3 trigger `is_weak_warning`. v0.1 ships a Rust library crate, JSON/CSV CLI, and zero-dependency subprocess wrappers for Python/R/Stata (`wrappers/`); native C-ABI/PyO3/extendr bindings are not included.

---

## Repository Map

```text
factor-rs/
├── Cargo.toml                  # Workspace manifest (release LTO, codegen-units = 1)
├── Cargo.lock                  # Only factor-core and factor-cli (0 external crates)
├── LICENSE                     # MIT
├── crates/
│   ├── factor-core/            # Pure base Rust core library (empty [dependencies])
│   │   └── src/                # error, linalg, stats, rng, io, panel, pca, ipca,
│   │                           #   giglio_xiu, multiple_testing, sharpe
│   └── factor-cli/             # Zero-dependency CLI front-end (factor-core only)
│       └── src/main.rs
├── benchmarks/
│   ├── generate_data.py        # Deterministic generator anchored to $REAL_DATA_DIR
│   ├── bench_python.py         # NumPy/SciPy reference oracle
│   ├── bench_r.R               # R 4.6.2 benchmark & parity harness
│   ├── bench_stata.do          # StataNow 19.5 SE (Mata + built-in checks)
│   ├── compare_parity.py       # 1e-8 cross-engine parity comparator
│   ├── results.json            # Live multi-host benchmark & parity artifact
│   └── parity_summary.json     # Detailed Rust + StataNow vs Python parity checks
├── docs/
│   ├── MATH_SPEC.md            # Complete derivations & parity contracts
│   ├── AUDIT_REPORT.md         # Adversarial Reviewer 2 audit & fixes
│   └── DATA_PROVENANCE.md      # Primary public data sources & row counts
├── wrappers/
│   ├── python/factor_py.py     # Zero-dep Python + NumPy CLI wrapper & doctests
│   ├── r/factor.R              # R CLI wrapper (data.table::fwrite -> tidy list/df)
│   └── stata/factor.ado        # Stata/Mata CLI wrapper (temp CSV + shell -> e()/r())
└── scripts/
    └── verify.sh               # Local CI gate (fmt, clippy, release tests)
```

---

## Author & License

Written and maintained by **Md Deluair Hossen, PhD**. Released under the [MIT License](LICENSE).
