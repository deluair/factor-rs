# factor-rs

**Empirical Asset Pricing in Pure Base Rust** — Connor–Korajczyk (1986) Asymptotic PCA, Kelly–Pruitt–Su (2019) Instrumented PCA (IPCA), Giglio–Xiu (2021) 3-Pass Omitted-Factor-Robust Risk Premia, Harvey–Liu–Zhu (2016) Factor-Zoo Multiple Testing, and Barillas–Shanken (2017) Squared Sharpe Alpha & GRS Spanning Tests.

[![Rust](https://img.shields.io/badge/rust-std%20only%20%7C%200%20deps-000000?logo=rust)](crates/factor-core/Cargo.toml)
[![Safety](https://img.shields.io/badge/unsafe-forbid-2ea44f)](crates/factor-core/src/lib.rs)
[![Parity](https://img.shields.io/badge/parity-%E2%89%A4%201e--8%20(809%2F809)-1f6feb)](#numerical-parity--verification)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

`factor-rs` (`factor-core` + `factor-cli`, `v0.1.0`) implements a complete cross-sectional asset pricing toolkit in strict IEEE-754 `f64` Rust with **zero external dependencies**. On the macro-anchored scale panel (`scale.csv`: $N = 500$ assets, $T = 360$ months, $L = 10$ characteristics, $K = 5$ latent factors, $D = 4$ candidate factors), the compiled binary matches Python/NumPy/SciPy and StataNow 19.5 SE to better than $10^{-10}$ across **809 automated parity checks** (target tolerance $10^{-8}$) while executing the matched 7-stage compute pipeline on `b1` in **17.45 ms** warm median (**4.46× faster compute** and **29.3% lower peak RSS** than NumPy/SciPy).

---

## Why Pure Base Rust Matters for Asset Pricing

Empirical cross-sectional asset pricing runs into two practical bottlenecks:

1. **Compute and memory overhead.** Large equity panels require repeated cross-sectional Gram matrices ($R'R$ or $Z_t'Z_t$), symmetric eigendecompositions, Kronecker-block Alternating Least Squares (ALS) iterations over time-varying loadings, and thousands of wild residual bootstrap replications. Interpreted Python, R, and Stata pipelines spend substantial wall time in loop dispatch, temporary array allocations, and high resident memory footprints.
2. **Replication fragility.** Replication packages tied to external BLAS/LAPACK binaries, C/Fortran compilers, or deep dependency trees routinely break or drift slightly across OS upgrades, hardware architectures, and multi-year journal lifecycles.

`factor-rs` addresses both directly:

- **Zero external crates.** `[dependencies]` in [`crates/factor-core/Cargo.toml`](crates/factor-core/Cargo.toml) is empty. [`crates/factor-cli/Cargo.toml`](crates/factor-cli/Cargo.toml) depends exclusively on `factor-core`—all CLI argument parsing, CSV/JSON I/O, linear algebra, special statistical functions, HAC covariances, and PRNG streams live in pure Rust `std`. [`Cargo.lock`](Cargo.lock) contains only `factor-core` and `factor-cli`.
- **Memory and panic safety.** Both crates enforce `#![forbid(unsafe_code)]`, with zero `unwrap()` or `expect()` calls in library or CLI code; every fallible routine returns `Result<T, FactorError>`.
- **Strict IEEE-754 `f64` stability.** Inner products and reverse harmonic sums use Neumaier compensated summation, online moments use Welford's algorithm, Euclidean norms use overflow/underflow-safe rescaling, decompositions use scale-invariant relative tolerances, and `std::thread::scope` parallel workers use deterministically jumped `Xoshiro256StarStar` streams.
- **Deterministic archival builds.** Compiles with `cargo build --release` anywhere `rustc` is installed—no network downloads, no C/Fortran toolchains, and no BLAS discovery.

---

## Live Measured Benchmarks

All fleet timings below come directly from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T17:46:23Z`), supplemented by the matched 7-stage `b1` comparison in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json).

> **Important reporting disclosures (`2026-12-29T17:46:23Z` snapshot):**
> 1. **R (`r_m5`) and `rust_m5` failed to run in this snapshot.** In `benchmarks/results.json`, `diagnostics.r_rc = -1` and both `r_m5` and `rust_m5` are `null` because `rsync` staging of `benchmarks/data/scale.csv` to host `m5` failed (`No such file or directory`). No R timings or R parity numbers are invented or carried forward.
> 2. **Pipeline scope difference in Table 1.** Fleet `factor-cli bench` runs (`rust_b1`, `rust_m4`, `rust_mm4`, `rust_ms5`) executed the **6-stage** `scale.csv` pipeline (`PCA`, `IPCA restricted`, `IPCA unrestricted`, `premia inference`, `Sharpe/GRS/BKRS`, `HLZ`) without `--factors`, whereas `python_b1`, `python_m4`, and `stata_mm4` executed the **7-stage** pipeline including Giglio–Xiu 3-pass (`three_pass_ms`). Table 1 reports both raw 7-stage ratios and 3-pass-excluded (`median_ms - three_pass_ms`) ratios from `results.json`; Table 2 reports the **exact matched 7-stage** Rust (`--factors`) vs Python run on `b1` from `parity_summary.json`.

### Table 1 — Fleet Live Measured Timings (`scale.csv`: $N = 500, T = 360, L = 10, K = 5$, 180,000 rows, 3 warm runs)

Source: [`benchmarks/results.json`](benchmarks/results.json).

| Engine / Key | Host & Runtime | Pipeline Scope | Load (ms) | Cold Compute (ms) | Warm Median (ms) | Warm Runs (ms) | Thread Scaling (1T → NT) | vs Same-Host Rust (Raw / Excl. 3-Pass) |
|---|---|---|---:|---:|---:|---|---|---|
| `rust_b1` | `b1` (Linux, 16T) | 6-stage (no `--factors`) | 296.79 | 37.88 | **12.25** | 12.25, 12.14, 12.45 | 18.74 → 12.25 ms (**1.53×**) | 1.00× (baseline) |
| `python_b1` | `b1` (Python 3.12.3 / NumPy 2.6.0, 252.57 MiB RSS) | 7-stage (`three_pass` = 12.06 ms; excl. = 65.74 ms) | 106.25 | 77.08 | 77.80 | 77.80, 77.46, 124.10 | — | 6.35× / 5.37× |
| `rust_m4` | `m4` (macOS, 10T) | 6-stage (no `--factors`) | 156.48 | 10.08 | **9.71** | 9.73, 9.71, 9.68 | 14.40 → 9.71 ms (**1.48×**) | 1.00× (baseline on `m4`) |
| `python_m4` | `m4` (Python 3.12.13 / NumPy 2.6.0, 227.69 MiB RSS) | 7-stage (`three_pass` = 6.45 ms; excl. = 27.23 ms) | 54.02 | 34.00 | 33.68 | 33.29, 33.85, 33.68 | — | 3.47× / 2.80× |
| `rust_mm4` | `mm4` (macOS, 10T) | 6-stage (no `--factors`) | 187.10 | 10.66 | **10.11** | 10.11, 10.24, 10.10 | 14.74 → 10.11 ms (**1.46×**) | 1.00× (baseline on `mm4`) |
| `stata_mm4` | `mm4` (StataNow 19.5 SE, macOS) | 7-stage (`three_pass` = 51.00 ms; excl. = 139.00 ms) | 562.00 | 190.00 | 190.00 | 190.00, 189.00, 190.00 | — | 18.79× / 13.74× |
| `rust_ms5` | `ms5` (macOS, 18T) | 6-stage (no `--factors`) | 129.94 | 8.46 | **7.99** | 7.99, 8.05, 7.86 | 11.32 → 7.99 ms (**1.42×**) | Cross-host Rust reference |
| `rust_m5` / `r_m5` | `m5` (R 4.6.2, macOS) | *Failed (`r_rc = -1`)* | — | — | — | — | — | Excluded (`rsync` push failure) |

### Table 2 — Exact Matched 7-Stage Comparison on `b1` (Rust `--factors` vs Python)

Source: [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) (primary host `b1`, 16 threads).

| Dataset | Rust Load / Cold / Warm Median (ms) | Rust Peak RSS (MiB) | Python Load / Cold / Warm Median (ms) | Python Peak RSS (MiB) | Warm Compute Speedup | Cold Total Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `scale.csv + scale_factors.csv` ($N=500, T=360, L=10, K=5, D=4$) | 319.10 / 18.05 / **17.45** | **178.63** | 106.25 / 77.08 / 77.80 | 252.57 | **4.46×** | 0.54× |
| `parity.csv + parity_factors.csv` ($N=100, T=120, L=10, K=5, D=4$) | 20.15 / 6.23 / **6.03** | 31.11 | 16.39 / 60.50 / 22.87 | — | **3.79×** | 2.91× |

### Stage-Level Warm Median Breakdown (`scale.csv`, ms)

Source: [`benchmarks/results.json`](benchmarks/results.json).

| Engine | `pca` | `managed` | `ipca_restricted` | `ipca_unrestricted` | `premia` | `sharpe` | `hlz` | `three_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `python_b1` | 10.05 | 34.16 | 8.11 | 8.25 | 0.84 | 0.88 | 2.96 | 12.06 |
| `python_m4` | 6.03 | 12.40 | 3.59 | 3.73 | 0.22 | 0.26 | 0.90 | 6.45 |
| `stata_mm4` | 50.00 | 11.00 | 33.00 | 35.00 | 0.00 | 0.00 | 9.00 | 51.00 |

### Real Empirical Validation & Data Provenance

Full dataset provenance is documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md), and five standalone pure-real empirical studies executed via `factor-cli` (NY Fed ACM term premia & yields, U.S. Treasury yield curve, Shiller *Irrational Exuberance*, Cboe VIX, World Bank Pink Sheet commodities, and FDIC Call Reports) are reported in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md).

- **Pure-real validation in `results.json` (`real_acm_term_premia.csv`, zero synthetic observations):** $N = 10$ maturities (1Y–10Y) × $T = 785$ months (`1961-07` to `2026-11`) of monthly first-differences of NY Fed Adrian–Crump–Moench (ACM) Treasury term premia. The affine 5-factor term-structure model exhibits an exact numerical rank-5 cliff ($\hat{\mu}_1 = 3.909 \times 10^{-6}$, $\hat{\mu}_5 = 2.131 \times 10^{-11}$, $\hat{\mu}_6 = 3.810 \times 10^{-22}$; top-3 cumulative $R^2 = 0.999593$). Compute times on this panel in `results.json`: `python_b1` `2.58 ms` (load `22.14 ms`), `python_m4` `0.88 ms` (load `15.41 ms`), `stata_mm4` `1.00 ms` (load `16.00 ms`).
- **Macro-anchored benchmark panels (`parity.csv`, `scale.csv`):** Historical latent factor innovations are constructed by SVD-orthonormalizing real public monthly macro series (Robert J. Shiller *Irrational Exuberance* S&P 500/Treasury/CPI/Excess CAPE Yield, NY Fed ACM 10Y term premia, and Cboe VIX), combined with deterministic AR(1) cross-sectionally standardized firm characteristics and simulated idiosyncratic equity returns (`seed = 42`). They are parity and scaling benchmarks, not CRSP/Compustat equity returns.
- **Standalone HLZ factor zoo:** `parity_zoo.csv` ($M = 200$: `python_b1` `3.09 ms`, `python_m4` `0.95 ms`, `stata_mm4` `5.00 ms`) and `scale_zoo.csv` ($M = 315$: `python_b1` `2.38 ms`, `python_m4` `0.80 ms`, `stata_mm4` `4.00 ms`).

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, numerical stability guarantees, and edge-case contracts live in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md); researcher usage and finite-sample diagnostics live in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md).

### 1. Connor & Korajczyk (1986, JFE) Asymptotic PCA

Given an $N \times T$ excess-return panel $R$ (optionally demeaned by `None`, `TimeSeries`, `CrossSection`, or `Double` to form $\tilde{R}$), the solver automatically forms the smaller dual Gram matrix:

$$\Omega_T = \frac{1}{NT}\tilde{R}'\tilde{R} \in \mathbb{R}^{T \times T} \quad (T \le N), \qquad \Omega_N = \frac{1}{NT}\tilde{R}\tilde{R}' \in \mathbb{R}^{N \times N} \quad (N < T).$$

Top-$K$ eigenpairs are extracted via **Cyclic Jacobi** (scale-invariant threshold rotations) or **Thick-Restart Symmetric Lanczos** (Kahan–Parlett double modified Gram–Schmidt reorthogonalization), supporting both `FactorsOrthogonal` ($\frac{1}{T}\hat{F}\hat{F}' = I_K, \frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = D_K$) and `LoadingsOrthogonal` ($\frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = I_K$) normalizations. Factor-count selection implements Bai & Ng (2002) $IC_{p1..p3}$, $PC_{p1..p3}$ (with $C_{NT}^2 = \min(N, T)$) and Ahn & Horenstein (2013) eigenvalue/growth ratios:

$$ER(k) = \frac{\hat{\mu}_k}{\hat{\mu}_{k+1}}, \qquad GR(k) = \frac{\ln(1 + \hat{\mu}_k / V(k))}{\ln(1 + \hat{\mu}_{k+1} / V(k+1))}.$$

Unbalanced panels support Connor–Korajczyk (1987) pairwise Gram matrices and Stock–Watson (2002) iterative EM imputation.

### 2. Kelly, Pruitt & Su (2019, JFE) Instrumented PCA (IPCA)

Models dynamically varying loadings and optional pricing errors as linear functions of predetermined firm characteristics $Z_t \in \mathbb{R}^{N_t \times L}$:

$$r_{t+1} = Z_t \Gamma_\alpha + Z_t \Gamma_\beta f_{t+1} + \varepsilon_{t+1}^*, \qquad \tilde{f}_{t+1} = \begin{cases} f_{t+1} & \text{restricted } (\Gamma_\alpha = 0), \\ [f_{t+1}', 1]' & \text{unrestricted } (\Gamma_\alpha \text{ free}). \end{cases}$$

Exploiting KPS managed-portfolio sufficiency ($x_{t+1} = \frac{1}{N_t} Z_t' r_{t+1}$, $W_t = \frac{1}{N_t} Z_t' Z_t$), each ALS iteration solves two closed-form SPD linear systems:

- **Step A (per-period factor update):** $(\Gamma_\beta' W_t \Gamma_\beta) f_{t+1} = \Gamma_\beta'(x_{t+1} - W_t \Gamma_\alpha)$.
- **Step B (Kronecker loading update):** $\left[\sum_{t=1}^T N_t (\tilde{f}_{t+1}\tilde{f}_{t+1}' \otimes W_t) + \rho I_{Lp}\right] \operatorname{vec}(\Gamma) = \sum_{t=1}^T N_t \operatorname{vec}(x_{t+1}\tilde{f}_{t+1}')$.

Every iteration enforces canonical identification: $\Gamma_\beta'\Gamma_\beta = I_K$, $\Gamma_\beta'\Gamma_\alpha = 0$, diagonal descending $\frac{1}{T}FF'$, and $\bar{f}_k \ge 0$. Reports panel and managed-portfolio $R^2_{\text{total}}$ and $R^2_{\text{pred}}$, plus parallel wild residual bootstrap tests for $H_0: \Gamma_\alpha = 0$ and $H_0: \gamma_{\beta,\ell} = 0$ (Student-$t_5 \cdot \sqrt{3/5}$, Rademacher, Mammen, or Normal multipliers).

### 3. Giglio & Xiu (2021, JPE) 3-Pass Omitted-Factor-Robust Risk Premia

Recovers the rotation-invariant risk premium $\lambda_g = \eta \gamma$ of observed, possibly noisy candidate factors $g_t \in \mathbb{R}^D$ even when $p - 1$ control factors are omitted:

1. **Pass 1 (PCA on time-demeaned returns $\bar{R} = R M_T$):** Extract $\hat{V} \in \mathbb{R}^{K \times T}$ ($\frac{1}{T}\hat{V}\hat{V}' = I_K$) and $\hat{\beta} = \frac{1}{T}\bar{R}\hat{V}'$.
2. **Pass 2 (Cross-sectional OLS):** $\hat{\gamma} = (\hat{\beta}'\hat{\beta})^{-1}\hat{\beta}'\bar{r}$ (or with free zero-beta intercept $\hat{\gamma}_0$).
3. **Pass 3 (Time-series factor projection):** $\hat{\eta} = \frac{1}{T}\bar{G}\hat{V}'$, $\hat{Z} = \bar{G} - \hat{\eta}\hat{V}$, and $\hat{\lambda}_g = \hat{\eta}\hat{\gamma}$.

Asymptotic inference uses the GX (2021, Theorem 3) influence function $\hat{\psi}_t = \hat{\eta}\hat{v}_t + \hat{z}_t(\hat{\gamma}'\hat{\Sigma}_v^{-1}\hat{v}_t)$ for i.i.d. and Newey–West (1987) Bartlett-kernel HAC covariances, alongside weak-factor $F(K, T - K - 1)$ diagnostics and $K$-sensitivity grids.

### 4. Harvey, Liu & Zhu (2016, RFS) Factor-Zoo Multiple Testing

Given $M$ test statistics $t_1, \dots, t_M$ (Standard Normal or Student-$t_{\nu_i}$), effective test count $M_{\text{eff}} \ge M$, and sorted raw $p$-values $p_{(1)} \le \dots \le p_{(M)}$:

- **Bonferroni (FWER):** $p_{(i)}^{\text{Bonf}} = \min(1, M_{\text{eff}} p_{(i)})$.
- **Holm (1979, step-down FWER):** $p_{(i)}^{\text{Holm}} = \min(1, \max_{j \le i} (M_{\text{eff}} - j + 1) p_{(j)})$.
- **Benjamini & Hochberg (1995, step-up FDR):** $p_{(i)}^{\text{BH}} = \min(1, \min_{j \ge i} \frac{M_{\text{eff}}}{j} p_{(j)})$.
- **Benjamini, Hochberg & Yekutieli (2001, step-up FDR, arbitrary dependence):** $p_{(i)}^{\text{BHY}} = \min(1, \min_{j \ge i} \frac{M_{\text{eff}} c(M_{\text{eff}})}{j} p_{(j)})$, with $c(M_{\text{eff}}) = \sum_{j=1}^{M_{\text{eff}}} j^{-1}$ summed in reverse via Neumaier (Euler–Maclaurin for $M_{\text{eff}} > 10^7$).

Also provides implied $t$-statistic hurdles, Harvey & Liu (2015) haircut Sharpe ratios, and Romano & Wolf (2005) step-down FWER with null-recentered Rademacher sign permutations.

### 5. Barillas & Shanken (2017, RFS) Squared Sharpe Alpha & GRS Spanning Tests

For tradable factor returns $F \in \mathbb{R}^{K \times T}$ with sample mean $\bar{f}$ and MLE covariance $\hat{\Sigma}_f = \frac{1}{T}\sum_t (f_t - \bar{f})(f_t - \bar{f})'$:

$$\widehat{\operatorname{Sh}}^2(F) = \bar{f}'\hat{\Sigma}_f^{-1}\bar{f}, \qquad \widehat{\operatorname{Sh}}^2_{\text{unbiased}}(F) = \frac{T - K - 2}{T}\widehat{\operatorname{Sh}}^2(F) - \frac{K}{T}.$$

For nested spanning regression $f_{2,t} = \alpha + B f_{1,t} + \varepsilon_t$ ($K_1$ benchmark, $K_2$ excluded factors), the exact Schur-complement identity $\Delta\widehat{\operatorname{Sh}}^2 = \widehat{\operatorname{Sh}}^2(F_1, F_2) - \widehat{\operatorname{Sh}}^2(F_1) \equiv \hat{\alpha}'\hat{\Sigma}_\varepsilon^{-1}\hat{\alpha}$ yields the exact GRS (1989) $F$-statistic:

$$F_{\text{GRS}} = \frac{T - K_1 - K_2}{K_2} \cdot \frac{\Delta\widehat{\operatorname{Sh}}^2}{1 + \widehat{\operatorname{Sh}}^2(F_1)} \sim F(K_2, T - K_1 - K_2).$$

Also implements GMM-HAC spanning tests and Barillas, Kan, Robotti & Shanken (2020) non-nested $\Delta\widehat{\operatorname{Sh}}^2$ delta-method $z$-tests.

### Key Academic Citations

- **Kelly, B. T., Pruitt, S., & Su, Y. (2019).** Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics*, 134(3), 501–524.
- **Giglio, S., & Xiu, D. (2021).** Asset pricing with omitted factors. *Journal of Political Economy*, 129(7), 1947–1990.
- **Harvey, C. R., Liu, Y., & Zhu, H. (2016).** ... and the cross-section of expected returns. *The Review of Financial Studies*, 29(1), 5–68.
- **Connor, G., & Korajczyk, R. A. (1986).** Performance measurement with the arbitrage pricing theory: A new framework for analysis. *Journal of Financial Economics*, 15(3), 373–394.
- **Barillas, F., & Shanken, J. (2017).** Which alpha? *The Review of Financial Studies*, 30(4), 1316–1338.
- **Ahn, S. C., & Horenstein, A. R. (2013).** Eigenvalue ratio test for the number of factors. *Econometrica*, 81(3), 1203–1227.
- **Bai, J., & Ng, S. (2002).** Determining the number of factors in approximate factor models. *Econometrica*, 70(1), 191–221.
- **Barillas, F., Kan, R., Robotti, C., & Shanken, J. (2020).** Model comparison with Sharpe ratios. *Journal of Financial and Quantitative Analysis*, 55(6), 1840–1874.
- **Benjamini, Y., & Hochberg, Y. (1995).** Controlling the false discovery rate. *JRSS Series B*, 57(1), 289–300; **Benjamini, Y., & Yekutieli, D. (2001).** *The Annals of Statistics*, 29(4), 1165–1188.
- **Gibbons, M. R., Ross, S. A., & Shanken, J. (1989).** A test of the efficiency of a given portfolio. *Econometrica*, 57(5), 1121–1152.
- **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- **Newey, W. K., & West, K. D. (1987, 1994).** *Econometrica*, 55(3), 703–708; *Review of Economic Studies*, 61(4), 631–653.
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

See [`examples/phd_replication.rs`](examples/phd_replication.rs) for a full end-to-end Rust replication script, [`examples/real_data_analysis.py`](examples/real_data_analysis.py) for empirical public-data replication, and [`wrappers/`](wrappers/) (`wrappers/python/factor_py.py`, `wrappers/r/factor.R`, `wrappers/stata/factor.ado`) for zero-extra-crate subprocess wrappers calling `factor-cli --json --full`.

---

## Numerical Parity & Verification

Target parity tolerance across every numerical output is **`1e-8`** against the Python/NumPy/SciPy reference oracle ([`benchmarks/bench_python.py`](benchmarks/bench_python.py)). Sign-ambiguous eigenvectors and factor loadings are aligned per column/row prior to comparison.

| Comparison | Checks | Worst Overall `max_abs_diff` | Key `scale` / `real_acm` Max Diffs | Source |
|---|---:|---:|---|---|
| **Rust vs Python** | **405 / 405 PASS** | `2.614e-11` (`real_acm.pca.ic.gr_ratio`) | `scale.three_pass` `9.237e-14`; `scale.pca` `4.796e-14`; `scale.premia` `1.898e-14`; `scale.hlz_asset_means` `1.321e-14`; `scale.sharpe` `7.105e-15`; `scale.ipca_unrestricted` `3.017e-15`; `scale.ipca_restricted` `2.653e-15` | [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) |
| **StataNow 19.5 SE vs Python** | **404 / 404 PASS** | `9.674e-11` (`stata.real_acm.pca.ic.gr_ratio`) | `scale.ipca_restricted` `1.342e-11`; `scale.ipca_unrestricted` `1.205e-11`; `scale.three_pass` `2.949e-13`; `scale.pca` `6.661e-14`; `scale.sharpe` `2.487e-14`; `scale.premia` `1.615e-14`; `scale.hlz_asset_means` `7.327e-15` | [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), [`benchmarks/results.json`](benchmarks/results.json) |
| **R 4.6.2 vs Python** | *Not run* | — | `r_m5` is `null` in `results.json` (`diagnostics.r_rc = -1`, `rsync` staging error on `m5`) | [`benchmarks/results.json`](benchmarks/results.json) |

All **809 / 809** automated cross-engine checks in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) pass within `1e-8`. In [`benchmarks/results.json`](benchmarks/results.json), StataNow's built-in commands also match its Mata implementation to machine precision (`pcamat_max_eig_diff = 1.735e-18`, `pass2_regress_max_diff = 2.776e-17`, `pass3_regress_max_diff = 2.220e-16`, `newey_lag4_se_diff = 1.388e-17`). Full adversarial audit findings (15 numerical/econometric defects and 5 benchmark-fairness fixes) are recorded in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

### Running Local CI & Parity Checks

```bash
# Local CI gate (verifies zero .github/workflows, cargo fmt --check, clippy -D warnings, release tests)
bash scripts/verify.sh

# Regenerate datasets from $REAL_DATA_DIR & verify cross-engine parity
python3 benchmarks/generate_data.py
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where pure base Rust wins most:** Warm compute on cross-sectional panels (`6.03 ms` vs `22.87 ms` on `parity.csv`, `17.45 ms` vs `77.80 ms` on `scale.csv` matched 7-stage), managed-portfolio aggregation ($Z_t'Z_t$) and ALS updates, parallel wild residual bootstrap inference (`std::thread::scope` + jumped `Xoshiro256StarStar`), low peak memory (`178.63 MiB` vs Python `252.57 MiB` on `scale.csv`), and zero-dependency archival reproducibility.
- **CSV parsing dominates cold CLI wall time:** `factor-cli` parses 180,000 long-panel rows single-threaded with `BTreeMap<String, usize>` lookups (`296.79–319.10 ms` on `b1`) to preserve zero external dependencies. That is faster than StataNow `import delimited` (`562.00 ms`), but slower than pandas (`106.25 ms`), making `cold_total_ms` slower than Python on `scale.csv` (`0.54×` cold total speedup vs `4.46×` warm compute speedup).
- **Sublinear multi-core scaling:** `std::thread::scope` parallelizes Gram matrix formation, Lanczos matvecs, period-level IPCA updates, and bootstrap replications, yielding `1.42×–1.53×` speedups from 1 thread to 10–18 threads on `scale.csv` (`b1` `18.74 → 12.25 ms`, `m4` `14.40 → 9.71 ms`, `mm4` `14.74 → 10.11 ms`, `ms5` `11.32 → 7.99 ms`). Cyclic Jacobi sweeps on $360 \times 360$ matrices and sequential Kronecker Cholesky solves saturate well below 16–18 cores.
- **Missing R run in `2026-12-29T17:46:23Z` snapshot:** Host `m5` (`r_m5` and `rust_m5`) failed during `rsync` staging (`diagnostics.r_rc = -1`), so live R 4.6.2 timings and R parity are absent from the current `results.json` and `parity_summary.json`.
- **Known edge cases & scope:** Exact rank-deficient panels (such as the 5-factor NY Fed ACM affine term-premia panel) require setting `--k-max` strictly inside the positive-eigenvalue subspace when evaluating `IC`/`ER`/`GR` criteria. Weakly spanned candidate factors in Giglio–Xiu Pass 3 trigger `is_weak_warning`. `v0.1.0` ships a pure-Rust library crate, JSON/CSV CLI, and zero-dependency subprocess wrappers (`wrappers/`); native C-ABI, PyO3, or extendr bindings are not included.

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
│   ├── DATA_PROVENANCE.md      # Primary public data sources & row counts
│   ├── EMPIRICAL_RESULTS.md    # Pure-real public agency empirical studies
│   └── PHD_GUIDE.md            # Researcher econometrics & migration guide
├── examples/
│   ├── phd_replication.rs      # End-to-end Rust library replication example
│   └── real_data_analysis.py   # Pure-real public dataset replication runner
├── wrappers/
│   ├── python/factor_py.py     # Zero-dep Python + NumPy CLI wrapper & doctests
│   ├── r/factor.R              # R CLI wrapper (data.table::fwrite -> tidy list/df)
│   └── stata/factor.ado        # Stata/Mata CLI wrapper (temp CSV + shell -> e()/r())
└── scripts/
    └── verify.sh               # Local CI gate (fmt, clippy, release tests)
```

---

## Author & License

Written and maintained by **Md Deluair Hossen**. Released under the [MIT License](LICENSE).
