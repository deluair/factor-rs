# Real Empirical Public-Data Replication & Provenance — `factor-rs`

Generated programmatically on `2026-12-29 17:36:19Z` by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) invoking the compiled pure-Rust `factor-cli` binary (`v0.1.0`, `0` external crates) on 100% real public agency and academic CSV datasets stored outside git in `$REAL_DATA_DIR`. **Zero synthetic observations and zero fabricated estimates appear in this document.**

> **Fleet dataset note:** `$REAL_DATA_DIR` stores the raw primary constituent public CSVs (`acm_term_premia_real.csv`, `ust_yield_curve_real.csv`, `shiller_ie_real.csv`, `cboe_vix_real.csv`, `wb_energy_commodities_real.csv`, `fdic_call_reports_real.csv`) rather than a pre-merged `finobs_macro_factors.csv`. Every empirical panel below is constructed deterministically from those primary agency files inside a transient temporary directory; `benchmarks/data/*.csv` remains gitignored.

## 1. Exact Primary Agency Provenance

| Local CSV (`$REAL_DATA_DIR`) | Primary Agency / Author | Dataset | Raw Rows | Observed Vintage & Coverage | Estimators Run |
|---|---|---|---:|---|---|
| `acm_term_premia_real.csv` | Federal Reserve Bank of New York | Adrian-Crump-Moench (ACM) Treasury Term Premia | 15,000 | Monthly 1961-06-30 to 2026-11-30 (7,860 rows); Daily 10Y (7,140 rows) | PCA, Giglio-Xiu 3-Pass, HLZ, Barillas-Shanken |
| `ust_yield_curve_real.csv` | U.S. Department of the Treasury | Daily Treasury Par Yield Curve Rates | 15,000 | Daily 2022-06-10 to 2026-12-14 (14 tenors; 12 balanced tenors) | PCA (Litterman-Scheinkman daily curve) |
| `shiller_ie_real.csv` | Robert J. Shiller (Yale University) | Irrational Exuberance (S&P 500, 10Y Treasury, CPI, CAPE, Excess CAPE Yield) | 1,867 | Monthly 1871-01-01 to 2026-07-01 | Giglio-Xiu 3-Pass, HLZ, Barillas-Shanken |
| `cboe_vix_real.csv` | Cboe Global Markets | Cboe Volatility Indices (VIX, VIX9D, VVIX) | 15,000 | Daily VIX 2003-12-11 to 2026-12-14 (5,823 VIX obs) | Giglio-Xiu 3-Pass (VIX-era volatility risk premium) |
| `wb_energy_commodities_real.csv` | World Bank | Commodity Markets Outlook ('Pink Sheet', nominal monthly spot prices) | 15,000 | Monthly 1960-01-01 to 2026-07-01 (20 commodities; 19 balanced from 1980-01) | PCA, HLZ, Barillas-Shanken |
| `fdic_call_reports_real.csv` | FDIC / FFIEC | Consolidated Reports of Condition and Income (Call Reports) | 20,000 | Quarterly 2006-06-30 to 2026-03-31 (500 banks) | IPCA (restricted & unrestricted), Static PCA, HLZ |

## 2. Study 1 — Connor–Korajczyk (1986) PCA & Factor-Count Selection

Four pure-real panels are estimated directly via `factor-cli pca` with Bai & Ng (2002) `ICp1`–`ICp3` and Ahn & Horenstein (2013) `ER` / `GR` factor-count diagnostics:

| Real Empirical Panel | Sample Window | $N \times T$ | Demean | PC1 EVR | PC2 EVR | PC3 EVR | Cum. $R^2$ | `ICp2` / `ER` / `GR` | `factor-cli` (ms) |
|---|---|---:|---|---:|---:|---:|---:|---|---:|
| NY Fed ACM Zero-Coupon Yields ($\Delta y_t^{(n)}$, 1Y–10Y) | `1961-07 to 2026-11` | 10 × 785 | `ts` | 91.45% | 7.35% | 1.06% | 99.87% ($K=3$) | 5 / 5 / 1 | 3.85 |
| NY Fed ACM Term Premia ($\Delta TP_t^{(n)}$, 1Y–10Y) | `1961-07 to 2026-11` | 10 × 785 | `none` | 93.86% | 5.23% | 0.87% | 100.00% ($K=5$) | 3 / 3 / 1 ($k_{\max}=3$) | 3.73 |
| U.S. Treasury Par Curve ($\Delta y_t$, 12 tenors 1M–30Y) | `2022-06-14 to 2026-12-14` | 12 × 1124 | `ts` | 70.84% | 11.35% | 9.30% | 91.49% ($K=3$) | 6 / 1 / 1 | 6.09 |
| World Bank Pink Sheet (19 global commodities excess ret.) | `1980-02 to 2026-05` | 19 × 556 | `ts` | 22.11% | 16.93% | 13.93% | 68.06% ($K=5$) | 8 / 3 / 3 | 6.16 |

### Key Empirical Findings (Study 1)

- **Litterman–Scheinkman (1991) Level / Slope / Curvature over 65 Years:** On NY Fed ACM monthly zero-coupon yields (`1961-07 to 2026-11`, $T=785$), the first three principal components explain **91.45%** (Level), **7.35%** (Slope), and **1.06%** (Curvature) — cumulatively **99.87%** of all yield-curve innovations.
- **Exact Affine Term-Structure Rank-5 Recovery:** Both Bai–Ng (`ICp1=5`, `ICp2=5`, `ICp3=5`) and Ahn–Horenstein (`ER=5`, ratio at $k=5$: `1.679e+10`) recover the exact **5 latent Gaussian pricing factors** of the Adrian–Crump–Moench (2013) affine model. On ACM term premia ($K=5$), the five nonzero eigenvalues are `3.909e-06`, `2.178e-07`, `3.625e-08`, `1.672e-09`, `2.131e-11` with cumulative $R^2 = 1.00000000$.
- **Post-2022 Daily U.S. Treasury Par Curve:** Across $T=1124$ trading days (`2022-06-14 to 2026-12-14`, excluding newer `4M` and `1.5M` tenors for a balanced 12-tenor grid), Level/Slope/Curvature capture **91.49%** of daily par-yield variance (lower than ACM monthly fitted yields due to short-end bill policy/supply idiosyncrasies at `1M`–`6M`).
- **Global Commodity Co-Movement (World Bank Pink Sheet):** Across $N=19$ balanced nominal spot commodities (`1980-02 to 2026-05`, $T=556$; `Sunflower oil` starts `2002-02` and is excluded from the 1980 balanced slice), Ahn–Horenstein `ER=3` and `GR=3` both identify **$K^* = 3$** dominant global commodity factors explaining **52.97%** of cross-commodity return variance (`K=5` cumulative $R^2 = 68.06\%$). 

## 3. Study 2 — Giglio & Xiu (2021) 3-Pass Omitted-Factor-Robust Risk Premia

Test assets are **$N = 11$ real U.S. financial assets** in consistent monthly nominal excess returns over the 1-year ACM zero-coupon rate ($y_{t-1}^{(1)}/12$): 9 NY Fed ACM zero-coupon Treasury bonds (maturities 2Y–10Y, exact log holding-period excess returns $p_{t+1}^{(n-1/12)} - p_t^{(n)} - y_t^{(1)}/12$), plus Shiller S&P 500 nominal total excess return (`SHILLER_SP500`) and Shiller 10Y Treasury nominal total excess return (`SHILLER_UST10`). Traded candidates (`SP500_EX`, `UST10_EX`) span the asset space ($R^2_g \approx 1$), while macro candidates (`D_ACM_TP10`, `D_GS10`, `CPI_INF`, `D_ECY`, `D_LN_VIX`) are genuinely non-traded innovations estimated with `--zero-beta`.

### 3A. Full 65-Year Sample (`1961-07 to 2026-07`, $N = 11$, $T = 781$, $K = 3$, $R^2_{\text{CS}} = 0.9949$, $\hat{\gamma}_0 = +0.0436\%$/mo, `factor-cli` runtime `4.21` ms)

| Candidate Factor | Type | $\hat{\lambda}_g$ (monthly) | Annualized ($12\hat{\lambda}_g$) | SE (HAC) | $t_{\text{HAC}}$ | $p_{\text{HAC}}$ | Spanning $R^2_g$ | Weak-Factor $F$ | Weak Warning |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `SP500_EX` | Traded | `+0.004613` | `+5.54%` | `0.001550` | `+2.976` | `0.0029` | 0.9999 | 3217979.3 | No |
| `UST10_EX` | Traded | `+0.000464` | `+0.56%` | `0.000821` | `+0.564` | `0.5725` | 0.9918 | 31158.5 | No |
| `D_ACM_TP10` | Non-traded | `-0.000069` | `-0.08%` | `0.000040` | `-1.713` | `0.0867` | 0.2931 | 107.4 | No |
| `D_GS10` | Non-traded | `-0.000077` | `-0.09%` | `0.000118` | `-0.648` | `0.5170` | 0.9746 | 9926.3 | No |
| `CPI_INF` | Non-traded | `-0.000053` | `-0.06%` | `0.000042` | `-1.249` | `0.2115` | 0.0572 | 15.7 | No |
| `D_ECY` | Non-traded | `-0.000214` | `-0.26%` | `0.000132` | `-1.625` | `0.1041` | 0.8453 | 1414.9 | No |

#### $K$-Sensitivity Across Latent Factor Counts ($K \in \{2, 3, 4\}$, Full 65-Year Sample)

| Latent Factors $K$ | $R^2_{\text{CS}}$ | $\hat{\lambda}_{\text{SP500}}$ (ann.) | $t_{\text{HAC}}$ (`SP500_EX`) | $\hat{\lambda}_{\Delta TP_{10}}$ (ann.) | $t_{\text{HAC}}$ (`D_ACM_TP10`) | `CPI_INF` $R^2_g$ (Weak?) | Runtime (ms) |
|---:|---:|---:|---:|---:|---:|---|---:|
| 2 | 0.9924 | `+5.61%` | `+3.025` | `-0.075%` | `-1.210` | 0.0420 (Yes) | 4.87 |
| 3 | 0.9949 | `+5.54%` | `+2.976` | `-0.083%` | `-1.713` | 0.0572 (No) | 4.21 |
| 4 | 0.9999 | `+6.32%` | `+3.399` | `+0.082%` | `+0.960` | 0.0597 (No) | 4.01 |

### 3B. Modern Cboe VIX Era (`2004-01 to 2026-07`, $N = 11$, $T = 271$, $K = 3$, $R^2_{\text{CS}} = 0.9949$, `factor-cli` runtime `2.63` ms)

| Candidate Factor | Type | $\hat{\lambda}_g$ (monthly) | Annualized ($12\hat{\lambda}_g$) | SE (HAC) | $t_{\text{HAC}}$ | $p_{\text{HAC}}$ | Spanning $R^2_g$ | Weak-Factor $F$ | Weak Warning |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `SP500_EX` | Traded | `+0.007494` | `+8.99%` | `0.002489` | `+3.011` | `0.0026` | 0.9998 | 464973.8 | No |
| `UST10_EX` | Traded | `+0.000686` | `+0.82%` | `0.001258` | `+0.545` | `0.5857` | 0.9975 | 36117.0 | No |
| `D_ACM_TP10` | Non-traded | `-0.000207` | `-0.25%` | `0.000142` | `-1.464` | `0.1431` | 0.5386 | 103.9 | No |
| `D_LN_VIX` | Non-traded | `-0.015182` | `-18.22%` | `0.004950` | `-3.067` | `0.0022` | 0.0998 | 9.9 | No |
| `CPI_INF` | Non-traded | `-0.000039` | `-0.05%` | `0.000111` | `-0.349` | `0.7267` | 0.1042 | 10.4 | No |
| `D_ECY` | Non-traded | `-0.000251` | `-0.30%` | `0.000194` | `-1.292` | `0.1963` | 0.9394 | 1380.8 | No |

### Key Empirical Findings (Study 2)

- **Statistically Significant Negative Volatility Risk Premium:** In the Cboe VIX era (`2004-01 to 2026-07`, $T=271$), log-innovations in month-end Cboe VIX (`D_LN_VIX`) carry a highly significant negative risk price ($\hat{\lambda}_{\Delta\ln\text{VIX}} = -0.015182$/mo, HAC $t = -3.067$, $p = 0.0022$): assets paying off during volatility spikes act as hedges and earn lower expected returns. The moderate spanning $R^2_g = 0.0998$ reflects the exact primary-source timing difference between Shiller's monthly-average S&P 500 series and Cboe's month-end VIX close.
- **Weak Spanning of Raw Macro Inflation:** Across all specifications ($K = 2, 3, 4$), `CPI_INF` exhibits very low spanning ($R^2_g \in [0.042, 0.060]$ over `1961-07 to 2026-07`; flagged weak at $K=2$), directly corroborating Giglio & Xiu's (2021) central empirical finding that raw macro inflation is weakly spanned by standard financial asset returns.

## 4. Study 3 — Harvey, Liu & Zhu (2016) Multiple Testing Across 30 Real Cross-Asset Series

Evaluated via `factor-cli hlz --alpha 0.05` on all **$M = 30$** balanced monthly excess-return series (`1980-02 to 2026-05`, $T = 556$ months: 19 World Bank commodities + 9 NY Fed ACM zero-coupon Treasury bonds 2Y–10Y + Shiller S&P 500 + Shiller 10Y Treasury; runtime `1.87` ms).

- **Summary Counts ($\alpha = 0.05$, $M_{\text{eff}} = 30$):** Naive single-test ($|t| > 1.96$): **13 / 30**; Bonferroni ($|t| > 3.144$): **1**; Holm: **1**; BH (FDR): **1**; BHY (arbitrary dependence, $t_{\text{BHY}(1)} = 3.529$, empirical hurdle $= 4.318$): **1**.

| Rank | Real Asset Series | Ann. Excess Mean | Ann. Vol | Ann. Sharpe | $t$-stat | Raw $p$ | BH $p$ | BHY $p$ | Bonf. $p$ | Survives BHY? |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | `SHILLER_SP500` | `+7.92%` | `12.48%` | `+0.634` | `+4.318` | `1.572e-05` | `4.716e-04` | `1.884e-03` | `4.716e-04` | **YES** |
| 2 | `WB_Sugar, EU` | `-4.30%` | `11.65%` | `-0.369` | `-2.513` | `1.196e-02` | `7.862e-02` | `3.141e-01` | `3.588e-01` | No |
| 3 | `ACM_BOND_04Y` | `+1.78%` | `5.03%` | `+0.353` | `+2.401` | `1.636e-02` | `7.862e-02` | `3.141e-01` | `4.907e-01` | No |
| 4 | `ACM_BOND_05Y` | `+2.14%` | `6.09%` | `+0.352` | `+2.396` | `1.657e-02` | `7.862e-02` | `3.141e-01` | `4.972e-01` | No |
| 5 | `ACM_BOND_03Y` | `+1.36%` | `3.93%` | `+0.347` | `+2.361` | `1.823e-02` | `7.862e-02` | `3.141e-01` | `5.470e-01` | No |
| 6 | `ACM_BOND_06Y` | `+2.47%` | `7.12%` | `+0.347` | `+2.361` | `1.824e-02` | `7.862e-02` | `3.141e-01` | `5.472e-01` | No |
| 7 | `ACM_BOND_07Y` | `+2.76%` | `8.15%` | `+0.339` | `+2.304` | `2.121e-02` | `7.862e-02` | `3.141e-01` | `6.363e-01` | No |
| 8 | `ACM_BOND_02Y` | `+0.91%` | `2.73%` | `+0.332` | `+2.258` | `2.395e-02` | `7.862e-02` | `3.141e-01` | `7.186e-01` | No |
| 9 | `ACM_BOND_08Y` | `+3.02%` | `9.19%` | `+0.328` | `+2.233` | `2.556e-02` | `7.862e-02` | `3.141e-01` | `7.667e-01` | No |
| 10 | `WB_Tobacco, US import u.v.` | `-1.92%` | `6.02%` | `-0.318` | `-2.166` | `3.031e-02` | `7.862e-02` | `3.141e-01` | `9.094e-01` | No |
| 11 | `SHILLER_UST10` | `+2.29%` | `7.23%` | `+0.317` | `+2.158` | `3.093e-02` | `7.862e-02` | `3.141e-01` | `9.280e-01` | No |
| 12 | `ACM_BOND_09Y` | `+3.24%` | `10.26%` | `+0.316` | `+2.151` | `3.145e-02` | `7.862e-02` | `3.141e-01` | `9.434e-01` | No |
| 13 | `ACM_BOND_10Y` | `+3.45%` | `11.37%` | `+0.303` | `+2.064` | `3.905e-02` | `9.011e-02` | `3.600e-01` | `1.000e+00` | No |

All **13** assets significant at the naive 5% threshold are listed above: only **`SHILLER_SP500`** ($t = +4.318$, BHY $p = 0.0019$) survives multiple-testing control, while intermediate Treasury maturities ($t \in [2.06, 2.40]$) and `WB_Sugar, EU` / `WB_Tobacco` fail BH, BHY, Holm, and Bonferroni hurdles.

## 5. Study 4 — Barillas & Shanken (2017) Squared Sharpe Alpha & GRS Spanning Tests

Executed via `factor-cli sharpe` over `1980-02 to 2026-05` ($T = 556$ months) comparing two tradable real-return bases: (i) the 2-factor **U.S. Stock–Bond basis** (`SP500_EX`, `UST10_EX`) and (ii) the 3-factor **Term-Slope & Global Commodity basis** (`ACM_TERM_10_2` = 10Y minus 2Y ACM bond return, `WB_METALS_EW` = equal-weight Silver/Tin/Zinc excess return, `WB_AGRI_EW` = equal-weight 16 agricultural/fertilizer commodities excess return).

| Spanning Direction ($H_0$: Benchmark Spans Test Factors) | $\widehat{\text{Sh}}^2_{\text{bench}}$ | $\widehat{\text{Sh}}^2_{\text{comb}}$ | $\Delta\widehat{\text{Sh}}^2$ | GRS $F(\text{df}_1, \text{df}_2)$ | GRS $p$-value | Wald $\chi^2$ ($p$) | Runtime (ms) |
|---|---:|---:|---:|---|---:|---|---:|
| Stock + Bond $\to$ Term-Slope + Metals + Agri | `0.041305` | `0.043495` | `0.002189` | `F(3,551) = 0.3861` | `7.6304e-01` | `1.1689` (`7.605e-01`) | 1.72 |
| Term-Slope + Metals + Agri $\to$ Stock + Bond | `0.006510` | `0.043495` | `0.036984` | `F(2,551) = 10.1232` | `4.8126e-05` | `20.4302` (`3.661e-05`) | 1.77 |

- **Asymmetric Frontier Expansion:** Adding Treasury slope and equal-weighted commodity baskets to the 2-factor Stock–Bond basis increases monthly squared Sharpe by only $\Delta\widehat{\text{Sh}}^2 = 0.002189$ (GRS $F(3,551) = 0.3861$, $p = 0.7630$; individual spanning $t$-stats: `ACM_TERM_10_2` `+0.680`, `WB_METALS_EW` `-0.813`, `WB_AGRI_EW` `-0.501`). Conversely, adding Stock + Bond to the Term/Commodity basis yields a massive $\Delta\widehat{\text{Sh}}^2 = 0.036984$ (annualized Sharpe jumps from `0.280` to `0.722`; GRS $F(2,551) = 10.1232$, $p = 4.8126e-05$, driven by `SP500_EX` spanning $\hat{\alpha} = +0.641\%$/mo, $t = +4.390$).

## 6. Study 5 — Kelly, Pruitt & Su (2019) IPCA on FDIC Commercial Depository Banks

Constructed strictly from `fdic_call_reports_real.csv` over **`2010-06-30 to 2026-03-31`** ($T = 64$ consecutive quarters, lagged from `2010-03-31`): **$N = 97$** balanced U.S. commercial depository banks (6,208 real bank-quarter observations; standard commercial-bank filter `total_loans_net > 0` and `total_deposits > 0` excludes 3 fee-only non-depository trust charters). YTD cumulative Call Report RIAD income items (`net_income`, `interest_income - interest_expense`) are exactly de-cumulated to standalone quarterly flows (Q1 = YTD Q1; Q2–Q4 = $\Delta$YTD) and annualized (`4 * q_net_income / total_assets`: mean `0.85%`, median `0.87%`, P1–P99 `[-4.33%, 4.44%]`). Characteristics $Z_{i,t-1}$ ($L = 7$) are lagged one quarter and cross-sectionally rank-standardized to $[-0.5, +0.5]$ plus `CONST = 1`.

| Specification (`factor-cli ipca` / `pca`) | Panel Total $R^2$ | Panel Predictive $R^2$ | Managed-Portfolio Total $R^2$ | ALS Iters | Converged | Runtime (ms) |
|---|---:|---:|---:|---:|:---:|---:|
| IPCA Restricted ($K=1$, $\Gamma_\alpha = 0$) | 31.49% | 27.25% | 97.14% | 12 | Yes | 20.98 |
| IPCA Unrestricted ($K=1$, $\Gamma_\alpha$ free) | 34.43% | 27.64% | 98.80% | 13 | Yes | 19.40 |
| IPCA Restricted ($K=2$, $\Gamma_\alpha = 0$) | 34.94% | 27.63% | 99.03% | 24 | Yes | 23.34 |
| IPCA Unrestricted ($K=2$, $\Gamma_\alpha$ free) | 35.62% | 27.64% | 99.12% | 58 | Yes | 31.20 |
| IPCA Restricted ($K=3$, $\Gamma_\alpha = 0$) | 36.00% | 27.63% | 99.35% | 78 | Yes | 34.65 |
| IPCA Unrestricted ($K=3$, $\Gamma_\alpha$ free) | 36.39% | 27.63% | 99.23% | 72 | Yes | 40.97 |
| Static PCA ($K=3$, `demean=none`, uninstrumented) | 62.64% | — | — | — | Yes | 9.09 |

### Estimated Restricted IPCA Characteristic Loading Matrix $\hat{\Gamma}_\beta$ ($K = 3$)

| Lagged Balance-Sheet Characteristic | Factor 1 | Factor 2 | Factor 3 |
|---|---:|---:|---:|
| `CONST` | `+0.2432` | `+0.3137` | `+0.7274` |
| `LOG_ASSETS` | `+0.3685` | `+0.0648` | `-0.6249` |
| `EQ_RATIO` | `-0.5614` | `+0.1177` | `+0.0661` |
| `LOAN_SHARE` | `-0.1313` | `-0.3439` | `+0.1746` |
| `DEP_SHARE` | `+0.1311` | `-0.3135` | `+0.0576` |
| `TIER1_LEV` | `+0.6026` | `-0.4173` | `+0.1999` |
| `LAG_NIM` | `+0.3039` | `+0.7021` | `-0.0483` |

### Key Empirical Findings (Study 5)

- **Strong Cross-Sectional Profitability Predictability Without Free Alpha:** Restricted $K=3$ IPCA achieves **36.00%** total panel $R^2$, **27.63%** predictive $R^2$, and **99.35%** managed-portfolio $R^2$ using only 7 lagged balance-sheet instruments. Freeing $\Gamma_\alpha$ adds only `+0.39` pp total $R^2$ and `+0.00` pp predictive $R^2$, indicating that dynamic characteristic-driven exposures account for virtually all systematic characteristic-level profitability differences.
- **Economic Factor Interpretation:** Factor 1 loads strongly on regulatory leverage (`TIER1_LEV` vs GAAP `EQ_RATIO`) and scale (`LOG_ASSETS`); Factor 2 is a pure net-interest-margin / spread factor (`LAG_NIM = +0.7021`); Factor 3 separates community/small-bank baseline ROA from large-bank scale (`CONST` vs `LOG_ASSETS`).
- **Bank Profitability Persistence (`factor-cli hlz`, $M = 97$ banks, $\alpha = 0.05$):** Testing each bank's mean excess ROA relative to the industry grand mean (`0.85%`) yields **59** raw rejections, collapsing to **39** (Bonferroni), **40** (Holm), **56** (BH), and **48** (BHY) structurally persistent outperformers/underperformers over 2010–2026 (`1.92` ms).

## 7. Reproducibility & Verification

Reproduce every table and figure above end-to-end from `$REAL_DATA_DIR` with zero synthetic data:

```bash
cargo build --release --bin factor-cli
python3 examples/real_data_analysis.py
bash scripts/verify.sh
```
