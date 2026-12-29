# Data Provenance — `factor-rs`

All benchmark and empirical validation datasets are generated deterministically (`seed = 42`) by [`benchmarks/generate_data.py`](../benchmarks/generate_data.py) from real public empirical CSVs stored outside git in `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data/`). Generated CSVs live under `benchmarks/data/` and are gitignored (`.gitignore`: `benchmarks/data/*.csv`).

## 1. Real Public Agency & Academic Sources

| Local File (`$REAL_DATA_DIR`) | Primary Agency / Author Source | Frequency & Coverage | Raw Rows | Columns Used |
|---|---|---|---:|---|
| `shiller_ie_real.csv` | Robert J. Shiller, *Irrational Exuberance* online dataset (S&P 500, dividends, earnings, CPI, GS10, CAPE, Excess CAPE Yield) | Monthly, `1871-01-01` to `2026-07-01` | 1,867 | `obs_date`, `real_total_return_price`, `real_total_bond_returns`, `excess_cape_yield`, `long_rate_gs10`, `cpi` |
| `acm_term_premia_real.csv` | Federal Reserve Bank of New York, Adrian-Crump-Moench (ACM) Treasury Term Premia | Monthly (`1961-06-30` to `2026-11-30`, maturities 1Y–10Y: 7,860 rows) + Daily 10Y (`1998-06-05` to `2026-12-24`: 7,140 rows) | 15,000 | `freq`, `date`, `maturity_yr`, `term_premium_pct` |
| `cboe_vix_real.csv` | Cboe Global Markets volatility indices (`VIX`, `VIX9D`, `VVIX`) | Daily, `VIX`: `2003-12-11` to `2026-12-14` (5,823 rows; 277 month-end observations) | 15,000 | `date`, `index_name`, `close` |

## 2. Generated Artifacts (`benchmarks/data/`, gitignored)

1. **`real_macro_factors.csv` (pure real, 781 rows, `1961-07` to `2026-07`):**
   Monthly aligned public macro-factor transformations:
   - `r_eq`: Shiller real S&P 500 total return (`pct_change` of `real_total_return_price`)
   - `r_bond`: Shiller real US Treasury bond total return (`pct_change` of `real_total_bond_returns`)
   - `d_ecy`: Monthly change in Shiller Excess CAPE Yield (`excess_cape_yield.diff()`, equity risk premium proxy)
   - `d_gs10`: Monthly change in 10Y Treasury yield in decimals (`long_rate_gs10.diff() / 100`)
   - `cpi_inf`: Monthly CPI inflation (`cpi.pct_change()`)
   - `d_tp10`: Monthly change in NY Fed ACM 10Y term premium in decimals (`term_premium_pct.diff() / 100`)
   - `d_ln_vix`: Monthly log-change in month-end Cboe VIX close (populated `2004-01` to `2026-07`, 271 months)

2. **`real_acm_term_premia.csv` (pure real, `N = 10` maturities × `T = 785` months, `1961-07` to `2026-11`):**
   Wide panel of monthly first-differences (in decimal percentage points) of NY Fed ACM Treasury term premia across maturities 1Y–10Y (`ACM_TP_01Y`..`ACM_TP_10Y`). Contains zero synthetic observations. Because the Adrian-Crump-Moench affine term-structure model is driven by 5 latent state factors, the `10 x 10` covariance matrix has exact numerical rank 5 (`lambda_1 = 3.91e-6`, `lambda_5 = 2.13e-11`, `lambda_6 = 3.81e-22`). Parity checks on `IC/PC/ER/GR` therefore use `--k-max 3` (all eigenvalues and residual variances strictly positive), while also verifying the rank-5 cliff explicitly.

3. **`parity.csv` & `parity_factors.csv` (macro-anchored cross-sectional panel, `N = 100, T = 120, L = 10, K = 5, D = 4`):**
   Balanced long equity panel (`asset_id, period, ret, CONST, CHAR_01..CHAR_09`) anchored to the real `2016-08` to `2026-07` Shiller + ACM + Cboe VIX monthly window (`[r_eq, r_bond, d_ln_vix, d_tp10, cpi_inf]`). Latent factor innovations are formed by orthonormalizing (SVD) the real historical macro series to preserve the historical shock chronology while scaling factor volatilities to the empirical equity-return scale with strictly separated eigenvalues for exact identifiability. Firm characteristics (AR(1) cross-sectionally standardized) and idiosyncratic equity returns are simulated deterministically (`seed = 42`). `parity_factors.csv` provides `D = 4` candidate factors (3 spanned with measurement error, 1 unspanned weak noise factor) for Giglio-Xiu 3-pass validation.

4. **`scale.csv` & `scale_factors.csv` (macro-anchored cross-sectional panel, `N = 500, T = 360, L = 10, K = 5, D = 4`):**
   Same DGP construction anchored to the real `1996-08` to `2026-07` Shiller + ACM monthly window (`[r_eq, r_bond, d_ecy, d_tp10, cpi_inf]`), providing realistic PhD empirical scale (180,000 stock-month rows).

5. **`parity_zoo.csv` (`M = 200`) & `scale_zoo.csv` (`M = 315`):**
   Synthetic correlated factor-zoo `t`-statistics (`signal_fraction = 0.15`, `pairwise_corr = 0.25`, `monthly_vol = 0.045`) matching Harvey, Liu & Zhu (2016) and `docs/MATH_SPEC.md` §7.2.6 for standalone multiple-testing parity verification.

## 3. Notes on Labeling

- Only `real_macro_factors.csv` and `real_acm_term_premia.csv` consist solely of observed public series.
- `parity.csv`, `scale.csv`, `*_factors.csv`, and `*_zoo.csv` combine real empirical macro-series anchoring (documented above) with deterministic simulated cross-sectional stock characteristics and idiosyncratic residuals; they are benchmark/parity panels, not CRSP/Compustat stock returns.
- Note on fleet filename: `$REAL_DATA_DIR` contains the underlying constituent CSVs (`shiller_ie_real.csv`, `acm_term_premia_real.csv`, `cboe_vix_real.csv`) rather than a pre-merged `finobs_macro_factors.csv`. `generate_data.py` builds `real_macro_factors.csv` directly from those primary files.
