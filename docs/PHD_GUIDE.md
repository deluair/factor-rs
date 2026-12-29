# PhD Econometrics & Empirical Asset Pricing Guide — `factor-rs`

This guide maps empirical asset pricing research designs to the five zero-dependency estimators in `factor-rs` (`factor-core` + `factor-cli`), states the exact estimating equations and identification assumptions, documents finite-sample pitfalls and diagnostic thresholds using verified output from [`examples/phd_replication.rs`](../examples/phd_replication.rs), and gives direct migration recipes from Stata, R, and Python.

All derivations below match the exact implementation in `crates/factor-core/src/` and [`docs/MATH_SPEC.md`](MATH_SPEC.md).

---

## 1. Estimator Selection Matrix & Timing Conventions

| Research Question | Estimator | Rust Entrypoint (`factor_core`) | Minimum / Typical Dimensions | Key Output / Test |
|---|---|---|---|---|
| How many latent factors drive the cross-section of returns? | Connor & Korajczyk (1986) Asymptotic PCA + Bai-Ng (2002) / Ahn-Horenstein (2013) | `asymptotic_pca`, `select_factor_count`, `pca_factor_premia_inference` | $N \ge 2, T \ge 2$, $1 \le K \le \min(N,T)$, $1 \le k_{\max} < \min(N,T)$ | `total_r2`, `k_opt_ic1..ic3`, `k_opt_er`, `k_opt_gr` |
| Do firm characteristics drive time-varying betas ($\beta_{i,t}$) or pure mispricing ($\alpha_{i,t}$)? | Kelly, Pruitt & Su (2019) Instrumented PCA (IPCA) | `fit_ipca`, `fit_ipca_managed`, `test_ipca_alpha`, `test_ipca_characteristic`, `bootstrap_ipca_inference` | $T \ge 2, L \ge 1, 1 \le K \le L$ (and $L > K$ for characteristic test) | `gamma_beta`, `gamma_alpha`, `total_r2`, `predictive_r2`, wild bootstrap $p$-values |
| What is the true risk premium of an observed, noisy, or macro factor when other factors are omitted? | Giglio & Xiu (2021) 3-Pass | `giglio_xiu_three_pass`, `three_pass_sensitivity_grid` | $N > K + \mathbf{1}_{\gamma_0}, T > K + 1, D \ge 1$ | `risk_premia`, `std_error_iid`, `std_error_hac`, `r_squared`, `weak_f_stat`, `is_weak_warning` |
| Does candidate model $F_2$ add incremental tangency-portfolio value beyond benchmark $F_1$ (or does model $A$ beat non-nested model $B$)? | Barillas & Shanken (2017) / GRS (1989) / BKRS (2020) | `squared_sharpe`, `barillas_shanken_spanning_test`, `barillas_shanken_hac_spanning_test`, `barillas_shanken_non_nested_test` | $T > K_1 + K_2$ (spanning); $T > K_A + K_B$ (non-nested) | `sh2_sample`, `sh2_unbiased`, `delta_sh2`, `grs_f_stat`, `wald_hac_pvalue`, `diff_sh2` |
| Which discovered anomalies survive data snooping and cross-factor dependence? | Harvey, Liu & Zhu (2016) / Romano & Wolf (2005) | `evaluate_factor_zoo`, `hlz_haircut_sharpe`, `romano_wolf_stepdown_fwer` | $M \ge 1$, $M_{\text{eff}} \ge M$ (and $T \ge 3$ for Romano-Wolf) | `p_bonferroni`, `p_holm`, `p_bh`, `p_bhy`, `bhy_first_t_hurdle`, `p_romano_wolf`, `haircut_bhy` |

### Predictive Timing & Matrix Layout Conventions

- **No implicit lagging:** In `EquityPanel`, `characteristics[t]` ($Z_t \in \mathbb{R}^{N \times L}$) must contain firm characteristics observed *immediately before* period $t$'s excess return vector $r_t \in \mathbb{R}^N$ is realized ($z_{i,t-1} \mapsto r_{i,t}$, written $z_{i,t} \mapsto r_{i,t+1}$ in KPS 2019). Supplying contemporaneous characteristics introduces severe look-ahead bias into IPCA `predictive_r2` and `gamma_alpha`.
- **Excess returns:** All pricing estimators expect excess returns $r_{i,t} = R_{i,t} - R_{f,t}$ (zero-beta rate $\gamma_0 = 0$). If test assets are raw returns or contain a common pricing error, enable `include_zero_beta = true` in `ThreePassConfig` (or `--zero-beta` in `factor-cli`).
- **Row-major storage:** `factor-core` stores $R$ as $N \times T$ (assets $\times$ periods), $F$ as $K \times T$, $G$ as $D \times T$, $\Lambda$ / $\hat{\beta}$ as $N \times K$, and $\Gamma_\beta$ as $L \times K$.

---

## 2. Exact Equations & Identification Assumptions

### 2.1 Connor & Korajczyk (1986) Asymptotic PCA

**Model.** Excess returns follow an approximate $K$-factor structure:

$$r_{i,t} = \lambda_i' f_t + e_{i,t}, \qquad R = \Lambda F + E \in \mathbb{R}^{N \times T}.$$

After optional demeaning (`None`, `TimeSeries`: $\tilde{R} = R M_T$, `CrossSection`: $\tilde{R} = M_N R$, or `Double`: $\tilde{R} = M_N R M_T$), `asymptotic_pca` forms the smaller dual Gram matrix:

$$\Omega_T = \frac{1}{NT}\tilde{R}'\tilde{R} \in \mathbb{R}^{T \times T} \quad (T \le N), \qquad \Omega_N = \frac{1}{NT}\tilde{R}\tilde{R}' \in \mathbb{R}^{N \times N} \quad (N < T).$$

**Identification.** Latent factors and loadings are identified only up to an invertible $K \times K$ rotation matrix $H$ ($\Lambda F = (\Lambda H^{-1})(HF)$). `factor-core` fixes the rotation via either:
- `FactorsOrthogonal`: $\frac{1}{T}\hat{F}\hat{F}' = I_K$ and $\frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = D_K = \operatorname{diag}(\hat{\mu}_1, \dots, \hat{\mu}_K)$, or
- `LoadingsOrthogonal`: $\frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = I_K$ and $\frac{1}{T}\hat{F}\hat{F}' = D_K$.

Column signs are normalized deterministically by making the largest-magnitude entry of each eigenvector positive.

**Assumptions.** Under Bai & Ng (2002) and Bai (2003): (i) pervasive factors ($\frac{1}{N}\Lambda'\Lambda \to \Sigma_\Lambda \succ 0$ and $\frac{1}{T}FF' \to \Sigma_F \succ 0$); (ii) weak cross-sectional and serial correlation in $e_{i,t}$ (bounded largest eigenvalue of $\Sigma_e$); (iii) $N, T \to \infty$ jointly.

**Factor-count criteria.** With residual MSE $V(k) = \frac{1}{NT}\|\tilde{R} - \hat{\Lambda}_k \hat{F}_k\|_F^2$ and $C_{NT}^2 = \min(N, T)$:

$$IC_{p1}(k) = \ln V(k) + k \frac{N+T}{NT}\ln\frac{NT}{N+T}, \qquad IC_{p2}(k) = \ln V(k) + k \frac{N+T}{NT}\ln C_{NT}^2, \qquad IC_{p3}(k) = \ln V(k) + k \frac{\ln C_{NT}^2}{C_{NT}^2}.$$

Ahn & Horenstein (2013) avoid choosing a penalty scale by maximizing:

$$ER(k) = \frac{\hat{\mu}_k}{\hat{\mu}_{k+1}}, \qquad GR(k) = \frac{\ln(1 + \hat{\mu}_k / V(k))}{\ln(1 + \hat{\mu}_{k+1} / V(k+1))}, \qquad k = 1, \dots, k_{\max}.$$

Note that `ER` and `GR` require $V(k_{\max}) > 0$ and $\hat{\mu}_{k_{\max}+1} > 0$; setting $k_{\max}$ at or beyond the true numerical rank of an exact factor panel divides by round-off noise.

### 2.2 Kelly, Pruitt & Su (2019) Instrumented PCA (IPCA)

**Model.** Time-varying loadings and optional pricing errors are linear functions of pre-period firm characteristics $Z_t \in \mathbb{R}^{N_t \times L}$:

$$r_t = Z_t \Gamma_\alpha + Z_t \Gamma_\beta f_t + \varepsilon_t^*, \qquad \tilde{f}_t = \begin{cases} f_t & \text{restricted } (\Gamma_\alpha = 0), \\ [f_t', 1]' & \text{unrestricted } (\Gamma_\alpha \text{ free}). \end{cases}$$

**Managed-portfolio sufficiency.** Defining $x_t = \frac{1}{N_t} Z_t' r_t \in \mathbb{R}^L$ and $W_t = \frac{1}{N_t} Z_t' Z_t \in \mathbb{R}^{L \times L}$, the normal equations for $\sum_{t=1}^T \|r_t - Z_t \Gamma \tilde{f}_t\|_2^2$ depend on individual stock returns *solely* through $\{(x_t, W_t, N_t)\}_{t=1}^T$:

- **Step A (per-period factor update):** $(\Gamma_\beta' W_t \Gamma_\beta) f_t = \Gamma_\beta'(x_t - W_t \Gamma_\alpha)$.
- **Step B (Kronecker loading update):** $\left[\sum_{t=1}^T N_t (\tilde{f}_t \tilde{f}_t' \otimes W_t) + \rho I_{Lp}\right] \operatorname{vec}(\Gamma) = \sum_{t=1}^T N_t \operatorname{vec}(x_t \tilde{f}_t')$.

**Canonical identification.** After each ALS step, `factor-core` enforces:

$$\Gamma_\beta'\Gamma_\beta = I_K, \qquad \Gamma_\beta'\Gamma_\alpha = 0, \qquad \frac{1}{T}FF' = \operatorname{diag}(d_1 \ge \dots \ge d_K), \qquad \bar{f}_k \ge 0.$$

Because $\Gamma_\beta'\Gamma_\alpha = 0$, the unrestricted model separates pure mispricing (the component of $Z_t \Gamma_\alpha$ orthogonal to all factor-beta exposures) from compensation for factor risk.

**Goodness-of-fit.**

$$R^2_{\text{total}} = 1 - \frac{\sum_{i,t} (r_{i,t} - z_{i,t}'(\hat{\Gamma}_\alpha + \hat{\Gamma}_\beta \hat{f}_t))^2}{\sum_{i,t} r_{i,t}^2}, \qquad R^2_{\text{pred}} = 1 - \frac{\sum_{i,t} (r_{i,t} - z_{i,t}'(\hat{\Gamma}_\alpha + \hat{\Gamma}_\beta \bar{f}))^2}{\sum_{i,t} r_{i,t}^2}.$$

**Wild residual bootstrap.** For $H_0: \Gamma_\alpha = 0$, the test statistic is $W_\alpha = \|\hat{\Gamma}_\alpha\|_2^2$, resampled from managed-portfolio null residuals $d_t = x_t - W_t \hat{\Gamma}_\beta^{(0)} \hat{f}_t^{(0)}$ with Student-$t_5 \cdot \sqrt{3/5}$ (default), Rademacher, Mammen, or Normal multipliers. For $H_0: \gamma_{\beta,\ell} = 0$, the statistic is $W_{\beta,\ell} = \|\hat{\gamma}_{\beta,\ell}\|_2^2$, resampled from the model estimated with row $\ell$ of $\Gamma_\beta$ constrained to zero. The finite-sample $p$-value is $(1 + \sum_{b=1}^B \mathbf{1}[W^{(b)} \ge W]) / (B + 1)$.

**Assumptions.** (i) Linear characteristic-to-beta map; (ii) $W_t$ non-singular (no exact collinearity among characteristics unless `ridge_penalty > 0`); (iii) $Z_t$ strictly predetermined relative to $r_t$; (iv) weak cross-sectional correlation in $\varepsilon_t^*$ conditional on $Z_t$.

### 2.3 Giglio & Xiu (2021) 3-Pass Omitted-Factor-Robust Estimator

**Model.** True returns satisfy $r_t = \beta \gamma + \beta v_t + u_t$ with $K$ latent factors ($\mathbb{E}[v_t] = 0$), and $D$ observed candidate factors may be noisy linear combinations of $v_t$ plus unpriced measurement error $z_t$:

$$g_t = \mu_g + \eta v_t + z_t, \qquad \mathbb{E}[z_t \mid v_t] = 0.$$

**Rotation and omitted-factor invariance.** Even if the econometrician omits $K - 1$ latent factors and observes $g_t$ with arbitrary measurement error $z_t$, its true risk premium is uniquely $\lambda_g = \eta \gamma$. Under any invertible rotation $H$, $\hat{\eta}_H = \hat{\eta} H^{-1}$ and $\hat{\gamma}_H = H \hat{\gamma}$, so $\hat{\lambda}_g = \hat{\eta}_H \hat{\gamma}_H = \eta \gamma$ is invariant.

**Three passes (on time-demeaned $\bar{R} = R M_T$ and $\bar{G} = G M_T$).**
1. **Pass 1 (PCA):** Extract $\hat{V} \in \mathbb{R}^{K \times T}$ ($\frac{1}{T}\hat{V}\hat{V}' = I_K$) and $\hat{\beta} = \frac{1}{T}\bar{R}\hat{V}'$.
2. **Pass 2 (Cross-sectional OLS):** $\hat{\gamma} = (\hat{\beta}'\hat{\beta})^{-1}\hat{\beta}'\bar{r}$ (or with intercept $\hat{\gamma}_0$ when `include_zero_beta = true`).
3. **Pass 3 (Time-series projection):** $\hat{\eta} = \frac{1}{T}\bar{G}\hat{V}'$, $\hat{Z} = \bar{G} - \hat{\eta}\hat{V}$, and $\hat{\lambda}_g = \hat{\eta}\hat{\gamma}$.

**Theorem 3 asymptotic inference.** With $\hat{\Sigma}_v = \frac{1}{T}\hat{V}\hat{V}' = I_K$ and $\hat{\Sigma}_z = \frac{1}{T}\hat{Z}\hat{Z}'$ (or $\frac{1}{T-K-1}$ when `small_sample_dof = true`):

$$\widehat{\operatorname{Var}}_{\text{iid}}(\hat{\lambda}_g) = \frac{1}{T}\left[\hat{\eta}\hat{\Sigma}_v\hat{\eta}' + (\hat{\gamma}'\hat{\Sigma}_v^{-1}\hat{\gamma})\hat{\Sigma}_z\right].$$

For serial correlation and heteroskedasticity, `factor-core` evaluates Newey-West (1987) Bartlett-kernel HAC covariance on the empirical influence function:

$$\hat{\psi}_t = \hat{\eta}\hat{v}_t + \hat{z}_t(\hat{\gamma}'\hat{\Sigma}_v^{-1}\hat{v}_t), \qquad \widehat{\operatorname{Var}}_{\text{HAC}}(\hat{\lambda}_g) = \frac{1}{T}\hat{\Omega}_{\text{NW}}(\hat{\psi}).$$

**Weak-factor diagnostic.** For each candidate factor $d$, Pass 3 computes spanning $R^2_{g,d} = 1 - \|\hat{z}_d\|_2^2 / \|\bar{g}_d\|_2^2$ and the $F$-statistic for $H_0: \eta_d = 0$:

$$F_d = \frac{R^2_{g,d} / K}{(1 - R^2_{g,d}) / (T - K - 1)} \sim F(K, T - K - 1).$$

`is_weak_warning` triggers when $R^2_{g,d} < 0.05$ (`weak_factor_r2_threshold`) or the weak-factor $F$-test fails to reject at 5%.

**Assumptions.** (i) $K$ is large enough to span all *priced* latent factors (check stability via `three_pass_sensitivity_grid`); (ii) test assets have pervasive exposures to all $K$ factors; (iii) candidate factor $g_d$ is *not* weak ($\eta_d \neq 0$, otherwise $\hat{\lambda}_{g,d}$ is inconsistent and Theorem 3 inference fails); (iv) measurement error $z_t$ is orthogonal to $v_t$ and carries zero risk premium.

### 2.4 Barillas & Shanken (2017), GRS (1989) & BKRS (2020)

**Maximum squared Sharpe ratio.** For traded excess-return factors $F \in \mathbb{R}^{K \times T}$ with sample mean $\bar{f}$ and MLE covariance $\hat{\Sigma}_f = \frac{1}{T}\sum_t (f_t - \bar{f})(f_t - \bar{f})'$:

$$\widehat{\operatorname{Sh}}^2(F) = \bar{f}'\hat{\Sigma}_f^{-1}\bar{f}, \qquad \widehat{\operatorname{Sh}}^2_{\text{unbiased}}(F) = \frac{T - K - 2}{T}\widehat{\operatorname{Sh}}^2(F) - \frac{K}{T}.$$

**Nested spanning & GRS identity.** In $f_{2,t} = \alpha + B f_{1,t} + \varepsilon_t$ ($K_1$ benchmark factors, $K_2$ excluded factors), the exact Schur-complement identity gives:

$$\Delta\widehat{\operatorname{Sh}}^2 = \widehat{\operatorname{Sh}}^2(F_1, F_2) - \widehat{\operatorname{Sh}}^2(F_1) \equiv \hat{\alpha}'\hat{\Sigma}_\varepsilon^{-1}\hat{\alpha}.$$

Under multivariate normality and i.i.d. returns, the exact finite-sample Gibbons-Ross-Shanken (1989) statistic is:

$$F_{\text{GRS}} = \frac{T - K_1 - K_2}{K_2} \cdot \frac{\Delta\widehat{\operatorname{Sh}}^2}{1 + \widehat{\operatorname{Sh}}^2(F_1)} \sim F(K_2, T - K_1 - K_2).$$

For heteroskedastic or serially correlated returns, `barillas_shanken_hac_spanning_test` forms the exact Schur-complement influence series $\hat{\psi}_{\alpha,t} = [1 - \hat{w}_1'(f_{1,t} - \bar{f}_1)]\hat{\varepsilon}_t$ (where $\hat{w}_1 = \hat{\Sigma}_1^{-1}\bar{f}_1$) and computes the GMM-HAC Wald statistic $\hat{\alpha}'\widehat{\operatorname{Var}}_{\text{HAC}}(\hat{\alpha})^{-1}\hat{\alpha} \xrightarrow{d} \chi^2_{K_2}$.

**Non-nested comparison (BKRS 2020).** For $\hat{\Delta}_{AB} = \widehat{\operatorname{Sh}}^2(F_A) - \widehat{\operatorname{Sh}}^2(F_B)$, `barillas_shanken_non_nested_test` uses the pairwise delta-method influence series:

$$d_t = \left(2 u_{A,t} - u_{A,t}^2 + \widehat{\operatorname{Sh}}^2_A\right) - \left(2 u_{B,t} - u_{B,t}^2 + \widehat{\operatorname{Sh}}^2_B\right), \qquad u_{m,t} = (f_{m,t} - \bar{f}_m)'\hat{\Sigma}_m^{-1}\bar{f}_m,$$

and flags `is_degenerate_nested = true` when $\operatorname{Var}(d_t) \le 10^{-14}$ (e.g., identical SDF spans).

**Key nuance.** GRS and Barillas-Shanken apply strictly to **traded** excess-return portfolios. Never pass non-traded macro innovations (e.g., CPI inflation changes) directly as benchmark/test factors in `squared_sharpe` without first forming factor-mimicking portfolios.

### 2.5 Harvey, Liu & Zhu (2016) & Romano-Wolf (2005) Multiple Testing

Given $M$ test statistics $t_1, \dots, t_M$, effective test count $M_{\text{eff}} \ge M$ (modeling unpublished file-drawer tests via `total_tests_override`), and sorted raw $p$-values $p_{(1)} \le \dots \le p_{(M)}$:

- **Bonferroni (FWER):** $p_{(i)}^{\text{Bonf}} = \min(1, M_{\text{eff}} p_{(i)})$.
- **Holm (1979, step-down FWER):** $p_{(i)}^{\text{Holm}} = \min\!\left(1, \max_{j \le i} (M_{\text{eff}} - j + 1) p_{(j)}\right)$.
- **Benjamini & Hochberg (1995, step-up FDR):** $p_{(i)}^{\text{BH}} = \min\!\left(1, \min_{j \ge i} \frac{M_{\text{eff}}}{j} p_{(j)}\right)$.
- **Benjamini, Hochberg & Yekutieli (2001, arbitrary-dependence FDR):**

$$p_{(i)}^{\text{BHY}} = \min\!\left(1, \min_{j \ge i} \frac{M_{\text{eff}} \, c(M_{\text{eff}})}{j} p_{(j)}\right), \qquad c(M_{\text{eff}}) = \sum_{j=1}^{M_{\text{eff}}} \frac{1}{j}.$$

`harmonic_number` sums $c(M_{\text{eff}})$ in reverse using Neumaier compensated summation (Euler-Maclaurin for $M_{\text{eff}} > 10^7$).

**Haircut Sharpe ratio.** Given annualized sample Sharpe $\widehat{\text{SR}}$ over $T_{\text{yr}}$ years, implied $t$-statistic $t = \widehat{\text{SR}}\sqrt{T_{\text{yr}}}$, and adjusted $p$-value $p^{\text{adj}}$, `hlz_haircut_sharpe` inverts the normal tail: $\widehat{\text{SR}}^{\text{adj}} = \Phi^{-1}(1 - p^{\text{adj}}/2) / \sqrt{T_{\text{yr}}}$ (clamped to `0.0` when $p^{\text{adj}} = 1$).

**Romano & Wolf (2005) step-down FWER.** For an $M \times T$ return matrix, `romano_wolf_stepdown_fwer` recenters each row under $H_{0,i}: \mathbb{E}[g_{i,t}] = 0$ and multiplies each period's cross-section $g_{\cdot,t}$ by a common Rademacher sign $\varepsilon_t^{(b)} \in \{-1, +1\}$, preserving exact contemporaneous cross-factor correlation without assuming independence.

---

## 3. Common Econometric Pitfalls & Failure Modes

1. **Omitted-factor & errors-in-variables (EIV) bias in naive 2-pass Fama-MacBeth.**
   In Study 1A below, naive single-factor 2-pass FM has positive bias (`+9.09` to `+13.29 bps/month`) and catastrophic 95% CI coverage (`0.345 -> 0.275 -> 0.180` as `N, T` grow from `60` to `240`)! Coverage *worsens* with sample size because omitted-factor bias remains $O(1)$ while naive cross-sectional standard errors shrink as $O(1/\sqrt{N})$. Giglio-Xiu 3-pass keeps 95% HAC coverage at `0.940–0.950` across all sample sizes.

2. **Weak or unspanned candidate factors in 3-Pass.**
   When $\eta_d = 0$, Pass 3 still yields sample $R^2_{g,d} \approx K/T$ (Study 1A `G_WEAK`: `0.048, 0.023, 0.013` vs theoretical `3/60=0.050, 3/120=0.025, 3/240=0.0125`), and `is_weak_warning` fires `93.5%–99.5%` of the time. Never report $\hat{\lambda}_{g,d}$ or its $t$-stat when `is_weak_warning == true`; report only that the factor is unspanned by the test assets.

3. **Underspecified latent dimension $K$ in 3-Pass.**
   In the Part 2 worked exercise, `Policy_Carbon` loads primarily on latent factors 3 and 4. At `k = 1` and `k = 2`, its estimated premium collapses to `8.20–8.27 bps` (`R²_g = 0.041`). Once `k >= 3`, it jumps to the true plateau `27.82 / 27.83 / 27.63 / 26.70 bps` (`R²_g = 0.139–0.141`). Always inspect `three_pass_sensitivity_grid`.

4. **Rank-deficient covariance cliffs in PCA / IC.**
   Pure-real affine term-structure panels have exact low rank. On the 1961–2026 NY Fed ACM Treasury term premia panel (`N = 10` maturities $\times$ `T = 785` months, zero synthetic rows), $\hat{\mu}_1 = 3.909 \times 10^{-6}$, $\hat{\mu}_5 = 2.131 \times 10^{-11}$, and $\hat{\mu}_6 = 3.154 \times 10^{-22}$. `factor-core` guards against rescaling null eigenvalues: calling `asymptotic_pca` with `k = 6` returns `Err(FactorError::NumericalInstability)`. Always set `k_max` strictly inside the positive-eigenvalue subspace (`k_max = 3` for ACM).

5. **Non-null residual inflation in KPS (2019) characteristic bootstrap tests.**
   In `test_ipca_characteristic`, imposing $H_0: \gamma_{\beta,\ell} = 0$ puts the dropped characteristic's entire factor exposure into the null residual $d_{\ell,t} = x_{\ell,t} - (W_t \hat{\Gamma}_\beta^{(0)} \hat{f}_t^{(0)})_\ell$. When a characteristic is *dominant* (`||γ_{β,ℓ}||^2` close to `1.0`, such as `0.8039` in Part 2), multiplying factor-scale null residuals by wild Student-$t_5$ draws creates a synthetic dominant factor along row $\ell$, driving bootstrap statistics toward the orthonormal cap `1.0` and yielding *severely conservative* $p$-values (`p = 1.0000`). Use `test_ipca_characteristic` primarily to screen *marginal/candidate* characteristics; complement with cross-validation or out-of-sample $R^2_{\text{pred}}$ ablation when testing dominant characteristics.

6. **Finite-sample $\widehat{\operatorname{Sh}}^2$ inflation & Wald $\chi^2$ over-rejection.**
   In Study 1B ($K_1 = 3, K_2 = 2, \operatorname{Sh}^2(F_1) = 0.06$), sample MLE $\widehat{\operatorname{Sh}}^2$ is biased upward by `+0.0630` (+105%!) at $T = 60$, whereas `sh2_unbiased` reduces bias to `+0.0028`. Asymptotic Wald $\chi^2$ over-rejects at $T = 60$ (`0.065`) and GMM-HAC Wald over-rejects even more (`0.096`), whereas exact finite-sample GRS $F(K_2, T - K_1 - K_2)$ holds nominal 5% size (`0.041–0.051`) across all $T \in \{60, 120, 240, 480\}$.

7. **Risk premium $\neq$ incremental spanning alpha $\neq$ multiple-testing survivor.**
   In Part 2, `Policy_Carbon` carries a significant 3-pass risk premium (`+27.83 bps/mo`, $t_{\text{HAC}} = +3.51$, BHY rejects across $M_{\text{eff}} = 155$). Yet adding `Policy_Carbon` + `Spurious_Noise` to `(Market, Value_HML, Macro_Inflation)` yields $\Delta\widehat{\operatorname{Sh}}^2 = 0.0055$ (GRS $F = 0.755$, $p = 0.4711$), Romano-Wolf `RW_p = 0.817`, and its annualized standalone Sharpe ratio (`0.160`) incurs a `-100%` BHY haircut (`0.000`)! A spanned factor can carry a genuine positive risk premium while adding zero incremental tangency value.

8. **File-drawer bias ($M_{\text{eff}} > M$) & correlated tests.**
   In Study 1C ($M = 200, M_1 = 20, \rho = 0.25$), naive $|t| > 1.96$ produces FWER `0.996–1.000` and FDR `0.276–0.370`. BHY controls FDR strictly at `0.010–0.018` even under cross-factor correlation, while achieving `0.807` power by $T = 360$. If a paper screens 20 published factors drawn from an estimated 300-factor literature search, set `total_tests_override = Some(300)`.

9. **Look-ahead bias & characteristic scaling in IPCA.**
   Passing contemporaneous characteristics `Z_{t+1}` or unstandardized raw dollar market caps causes severe ill-conditioning in $W_t = \frac{1}{N_t} Z_t' Z_t$. Use `CharacteristicTransform::CrossSectionalRank` (KPS 2019 `[-0.5, 0.5]` convention) or `CrossSectionalZScore` on strictly lagged firm characteristics.

---

## 4. Diagnostic Interpretation Guide (Anchored to Live `phd_replication` Output)

Every number below is reproduced verbatim by running `cargo run --release --example phd_replication` (**6.54 s** wall-clock on 16 threads, zero external crates).

### 4.1 Monte Carlo Benchmarks (`Part 1` — Pure Controlled DGPs)

**Study 1A — Giglio-Xiu (2021) 3-Pass vs. Naive 2-Pass FM** ($R = 200$, $K_{\text{true}} = 3$, $\lambda_{\text{priced}} = 92.80$ bps/mo):

| $(N, T)$ | 3-Pass Bias (bps) | 3-Pass RMSE | 3-Pass Cov$_{95}$ (i.i.d. / HAC) | 3-Pass Power (HAC) | Naive FM Bias | Naive FM RMSE | Naive FM Cov$_{95}$ | Null Size (HAC) | Weak $R^2_g$ / Warn | Exact $K=3$ (`IC_p2` / `ER`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (60, 60) | -4.64 | 43.42 | 0.955 / 0.940 | 0.515 | +9.09 | 52.19 | 0.345 | 0.035 | 0.048 / 0.965 | 0.940 / 0.580 |
| (120, 120) | -2.80 | 30.44 | 0.960 / 0.950 | 0.810 | +8.34 | 36.21 | 0.275 | 0.080 | 0.023 / 0.935 | 1.000 / 0.995 |
| (240, 240) | +0.87 | 21.91 | 0.955 / 0.950 | 0.985 | +13.29 | 29.45 | 0.180 | 0.065 | 0.013 / 0.995 | 1.000 / 1.000 |

**Study 1B — Barillas-Shanken (2017) / GRS (1989)** ($R = 1,000$, $K_1 = 3, K_2 = 2$, $\operatorname{Sh}^2(F_1) = 0.06$, $\Delta\operatorname{Sh}^2_{H_1} = 0.04$):

| $T$ | MLE $\widehat{\operatorname{Sh}}^2$ Bias / RMSE | Unbiased $\widehat{\operatorname{Sh}}^2$ Bias / RMSE | GRS $F$ Size | Wald $\chi^2$ Size | HAC Wald Size | GRS Power | HAC Power |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | +0.0630 / 0.1104 | +0.0028 / 0.0831 | 0.041 | 0.065 | 0.096 | 0.224 | 0.339 |
| 120 | +0.0287 / 0.0612 | +0.0000 / 0.0518 | 0.041 | 0.052 | 0.081 | 0.454 | 0.521 |
| 240 | +0.0142 / 0.0381 | +0.0002 / 0.0346 | 0.051 | 0.059 | 0.069 | 0.764 | 0.786 |
| 480 | +0.0073 / 0.0256 | +0.0004 / 0.0243 | 0.041 | 0.044 | 0.047 | 0.970 | 0.976 |

**Study 1C — Harvey-Liu-Zhu (2016) Multiple Testing** ($R = 250$, $M = 200, M_1 = 20, \rho = 0.25$):

| $T$ | Raw FWER / FDR / Power | BH FDR / Power | BHY FWER / FDR / Power | Holm FWER | Bonf. Power |
|---:|---:|---:|---:|---:|---:|
| 120 | 0.996 / 0.370 / 0.717 | 0.073 / 0.350 | 0.076 / 0.018 / 0.189 | 0.084 | 0.200 |
| 240 | 1.000 / 0.276 / 0.927 | 0.041 / 0.753 | 0.088 / 0.010 / 0.592 | 0.048 | 0.538 |
| 360 | 1.000 / 0.289 / 0.975 | 0.045 / 0.896 | 0.140 / 0.011 / 0.807 | 0.064 | 0.745 |

**Study 1D — Kelly-Pruitt-Su (2019) IPCA** ($R = 50$, $B = 99$ Student-$t_5$ wild bootstrap, $L = 6, K = 2$, $\|\Gamma_{\alpha,H_1}\|_2 = 0.006$):

| $(N, T)$ | Projection RMSE $\|\hat{P}_\beta - P_\beta\|_F$ | $\hat{\Gamma}_\alpha$ L2 RMSE | Size ($H_0$) | Power ($H_1$) |
|---:|---:|---:|---:|---:|
| (80, 60) | 0.0854 | 0.0021 | 0.020 | 1.000 |
| (160, 120) | 0.0411 | 0.0010 | 0.020 | 1.000 |

### 4.2 Reading Output Diagnostics in Practice

- **`pca_total_r2` vs `ipca.total_r2` vs `ipca.predictive_r2`:** In Part 2 (calibrated synthetic panel, *not* CRSP/Compustat), PCA ($K=4$) explains `0.2266` of individual stock return variance, while IPCA ($K=4$, restricted) jumps to `0.6213` because time-varying betas track firm characteristics (`predictive_r2 = 0.0236` is realistic for individual-stock monthly return predictability).
- **`test_ipca_alpha`:** Rejects $H_0: \Gamma_\alpha = 0$ cleanly (`Wald = 0.000012`, `p = 0.0033`) because the DGP contains `alpha_norm = 0.0035`. Note that `Wald` is small in absolute magnitude because monthly returns are small; interpret the bootstrap `p_value`, not the raw squared norm.
- **`barillas_shanken_non_nested_test`:** `IPCA_4F` beats `PCA_4F` by `diff_sh2 = +0.0853` (`HAC p = 0.0096`), showing instrumented factors achieve a strictly higher maximum squared Sharpe ratio.
- **Real-data sanity check (`benchmarks/data/real_acm_term_premia.csv`, pure real NY Fed ACM 1961–2026):** `N = 10` maturities $\times$ `T = 785` months, top-3 cumulative $R^2 = 0.999593$, $\hat{\mu}_1 = 3.909 \times 10^{-6}$, $\hat{\mu}_5 = 2.131 \times 10^{-11}$, $\hat{\mu}_6 = 3.154 \times 10^{-22}$, `PCA k=6 guard triggered = true`.

---

## 5. Migration Cookbook: Stata, R & Python $\to$ `factor-rs`

Build `factor-cli` once (`cargo build --release`). All three wrappers auto-discover `target/release/factor-cli` (or `$FACTOR_CLI_BIN` / `$PATH`) with zero C/PyO3/extendr dependencies.

### 5.1 Stata (`wrappers/stata/factor.ado`)

```stata
adopath + "wrappers/stata"

* 1. Connor-Korajczyk PCA + Bai-Ng / Ahn-Horenstein IC (replaces custom Mata / pcamat)
*    Old: pcamat covmat, comp(5) n(360)
factor pca r1-r100, k(5) kmax(8) demean(ts)
display e(total_r2) "  IC2=" e(k_opt_ic2) "  ER=" e(k_opt_er)

* 2. Kelly-Pruitt-Su IPCA (replaces external Python/Matlab KPS scripts)
factor ipca ret char1-char10, id(permno) time(ym) k(5) alpha
display e(total_r2) "  pred=" e(predictive_r2)
matrix list e(gamma_beta)

* 3. Giglio-Xiu 3-Pass (replaces manual 3-step Mata/regress/newey loop)
*    Posts e(b) and HAC e(V), so standard Stata postestimation works directly:
factor threepass, returns(r1-r100) factors(mkt hml mom carbon) k(5) zerobeta
ereturn display
test carbon = 0

* 4. Harvey-Liu-Zhu Multiple Testing (replaces manual Holm/BH/BHY loops)
factor hlz t_stat, name(factor_name) alpha(0.05)
display "BHY rejected: " r(n_rejected_bhy) "  rank-1 hurdle: " r(t_hurdle_bhy_first)

* 5. Barillas-Shanken / GRS Spanning (replaces manual mvreg + test + F-stat)
factor sharpe, benchmark(mkt smb hml) factors(rmw cma)
display "dSh2=" r(delta_sh2) "  GRS F=" r(grs_f_stat) "  p=" r(p_value)
```

### 5.2 R (`wrappers/r/factor.R`)

```r
source("wrappers/r/factor.R")

# 1. PCA (replaces prcomp / irlba + manual Bai-Ng IC)
#    Old: prcomp(t(R), center = TRUE, scale. = FALSE)
pca <- factor_pca(returns_nt, k = 5L, k_max = 8L, demean = "ts")
pca$total_r2; pca$ic$k_opt_ic2; pca$loadings; pca$factors

# 2. IPCA (replaces custom R ALS loop)
#    panel_df columns: asset_id, period, ret, char1, ..., charL
ipca <- factor_ipca(panel_df, k = 5L, include_alpha = TRUE)
ipca$total_r2; ipca$gamma_beta; ipca$gamma_alpha

# 3. Giglio-Xiu 3-Pass (replaces manual SVD + lm + sandwich::NeweyWest)
gx <- factor_three_pass(returns_nt, factors_dt, k = 5L, zero_beta = FALSE)
gx$diagnostics   # tidy data.frame with risk_premium, std_error_hac, r_squared, is_weak_warning

# 4. HLZ Multiple Testing (replaces p.adjust(p, method = "BY"))
hlz <- factor_hlz(c(MKT = 4.13, HML = 2.66, INF = 3.49, CARBON = 3.51), alpha = 0.05)
hlz$tests        # data.frame with raw_p_value, p_bonferroni, p_holm, p_bh, p_bhy

# 5. Barillas-Shanken / GRS Spanning (replaces manual lm + car/GRS.test)
sh <- factor_sharpe(bench_k1t, test_k2t)
sh$summary       # data.frame with sh2_benchmark, delta_sh2, grs_f_stat, p_value
```

### 5.3 Python (`wrappers/python/factor_py.py`)

```python
import sys
sys.path.insert(0, "wrappers/python")
import factor_py as fp

# 1. PCA (replaces numpy.linalg.eigh / sklearn.decomposition.PCA)
#    Old: evals, evecs = np.linalg.eigh((R.T @ R) / (N * T))
pca = fp.pca(returns_nt, k=5, k_max=8, demean="ts")
print(pca["total_r2"], pca["ic"]["k_opt_ic2"])

# 2. IPCA (replaces pip-installed ipca / custom ALS)
ipca = fp.ipca(returns_nt, chars_tnl, k=5, include_alpha=True)
print(ipca["total_r2"], ipca["gamma_beta"].shape)

# 3. Giglio-Xiu 3-Pass (replaces custom NumPy/statsmodels Newey-West 3-pass)
gx = fp.three_pass(returns_nt, factors_dt, k=5, zero_beta=False, factor_names=names)
print(gx["risk_premia"], gx["std_errors_hac"])

# 4. HLZ Multiple Testing (replaces statsmodels.stats.multitest.multipletests)
hlz = fp.hlz({"MKT": 4.13, "HML": 2.66, "INF": 3.49, "CARBON": 3.51}, alpha=0.05)
print(hlz["n_rejected_bhy"], hlz["hurdles"]["bhy_first_t_hurdle"])

# 5. Barillas-Shanken / GRS Spanning (replaces linearmodels / manual OLS Schur complement)
sh = fp.sharpe(bench_k1t, test_k2t)
print(sh["delta_sh2"], sh["grs_f_stat"], sh["p_value"])
```

### 5.4 Direct CLI & Pure Rust Library

For large-scale replication packages (archival journal code requiring zero Python/R/Stata runtimes), invoke `target/release/factor-cli` directly:

```bash
./target/release/factor-cli estimate --input panel.csv --factors factors.csv -k 5 --k-max 8 --output results.json
./target/release/factor-cli pca --input benchmarks/data/real_acm_term_premia.csv -k 3 --k-max 3 --json --full
./target/release/factor-cli hlz --input benchmarks/data/scale_zoo.csv --alpha 0.05 --json --full
```

For Monte Carlo power studies and custom wild bootstraps, link `factor-core` directly as shown in [`examples/phd_replication.rs`](../examples/phd_replication.rs): compile-time `#![forbid(unsafe_code)]`, zero external crates, strict IEEE-754 `f64`, and parallel thread-schedule-independent `Xoshiro256**` streams (`Rng::fork_jump()`).

---

## 6. Reproducing the Monte Carlo Study, LaTeX Tables & Local CI

```bash
# Run the complete Monte Carlo power study, worked empirical exercise & LaTeX table generator
cargo run --release --example phd_replication

# Full release test suite + worked example
cargo test --workspace --release && cargo run --release --example phd_replication

# Local CI gate (zero .github/workflows, rustfmt, clippy -D warnings, release tests)
bash scripts/verify.sh
```

**Determinism guarantee.** Every simulation and bootstrap in `examples/phd_replication.rs` assigns each replication its own $2^{128}$-jumped `Xoshiro256**` child stream, so output numbers and generated LaTeX tables (`tab:mc_giglio_xiu`, `tab:mc_sharpe_hlz`, `tab:empirical_policy`) are bit-for-bit independent of thread count (`available_parallelism_count()`).

**Note on optional real-data check.** `benchmarks/data/*.csv` is gitignored. When `benchmarks/data/real_acm_term_premia.csv` is present locally (generated via `python3 benchmarks/generate_data.py`), `phd_replication` validates the real 1961–2026 NY Fed ACM rank-5 cliff automatically; when absent, it prints a clean skip notice and completes all synthetic Monte Carlo studies, the empirical-style exercise, and all three LaTeX tables with exit code `0`.

**References.** Complete bibliographic entries appear in [`README.md`](../README.md#academic-references) and [`docs/MATH_SPEC.md`](MATH_SPEC.md#8-academic-references).
