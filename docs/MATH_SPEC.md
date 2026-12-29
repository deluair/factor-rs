# Mathematical & Algorithmic Specification — `factor-rs`

**Crate prefix:** `factor` (`factor-core`, `factor-cli`)
**Scope:** Empirical Asset Pricing in Pure Base Rust (`std` only, strict IEEE-754 `f64`, zero external dependencies)
**Parity Tolerance Target:** $\le 10^{-8}$ absolute/relative accuracy against high-precision reference implementations on eigenvalues, latent/instrumented factor risk premia, total and predictive $R^2$, squared Sharpe ratios, GRS $F$-statistics, and Bonferroni/Holm/BH/BHY adjusted $p$-values.

---

## 0. Global Notation, Dimensions, and Numerical Conventions

### 0.1 Index and Matrix Conventions

| Symbol | Dimension | Meaning |
|---|---|---|
| $N$ | $\mathbb{N}_+$ | Cross-sectional assets (equities or test portfolios), indexed $i = 1, \dots, N$ |
| $T$ | $\mathbb{N}_+$ | Time-series periods (e.g., months), indexed $t = 1, \dots, T$ |
| $L$ | $\mathbb{N}_+$ | Observable firm characteristics (instruments), indexed $\ell = 1, \dots, L$ |
| $K$ (or $p$) | $\mathbb{N}_+$ | Number of latent pricing factors, indexed $k = 1, \dots, K$ |
| $D$ (or $d$) | $\mathbb{N}_+$ | Number of observable candidate factors in Giglio-Xiu 3-pass |
| $M$ | $\mathbb{N}_+$ | Number of tested factor hypotheses in multiple-testing inference |
| $R$ | $\mathbb{R}^{N \times T}$ | Panel of excess returns, entry $R_{i,t} = r_{i,t}$ |
| $Z_t$ | $\mathbb{R}^{N_t \times L}$ | Characteristics known prior to realizing return vector $r_t \in \mathbb{R}^{N_t}$ |
| $F$ (or $V$) | $\mathbb{R}^{K \times T}$ | Matrix of latent factor realizations, column $t$ is $f_t \in \mathbb{R}^K$ |
| $\Lambda$ (or $\beta$) | $\mathbb{R}^{N \times K}$ | Matrix of factor loadings, row $i$ is $\lambda_i' \in \mathbb{R}^{1 \times K}$ |
| $\Gamma_\beta$ | $\mathbb{R}^{L \times K}$ | IPCA mapping from characteristics to factor loadings ($\beta_{i,t} = z_{i,t-1}'\Gamma_\beta$) |
| $\Gamma_\alpha$ | $\mathbb{R}^{L \times 1}$ | IPCA mapping from characteristics to pricing-error alphas ($\alpha_{i,t} = z_{i,t-1}'\Gamma_\alpha$) |
| $G$ | $\mathbb{R}^{D \times T}$ | Matrix of observed candidate factor realizations, column $t$ is $g_t \in \mathbb{R}^D$ |
| $\iota_n$ | $\mathbb{R}^{n \times 1}$ | Vector of ones $(1, \dots, 1)'$ |
| $M_n$ | $\mathbb{R}^{n \times n}$ | Demeaning projection matrix $I_n - \frac{1}{n}\iota_n \iota_n'$ |

**Predictive Timing Convention:** In `EquityPanel`, slice `characteristics[t]` stores $Z_t$ containing firm characteristics observable immediately *before* period $t$'s excess return $r_t$ is realized (corresponding to $z_{i,t-1} \mapsto r_{i,t}$, identically denoted $z_{i,t} \mapsto r_{i,t+1}$ in Kelly, Pruitt & Su 2019). Thus period index $t \in \{0, \dots, T-1\}$ aligns $Z_t$ with $r_t$ with zero implicit lagging inside the solver.

**Storage Layout:** All dense matrices in `factor-core` use contiguous row-major `Vec<f64>` buffers (`data[row * cols + col]`). Vectorization operator $\operatorname{vec}(A)$ in mathematical derivations follows standard **column-major** stacking unless explicitly noted; implementations index directly into `(col_block * L + row_idx)` so Kronecker identities match standard econometric textbooks exactly.

### 0.2 IEEE-754 `f64` Numerical Stability Standards

1. **Compensated Summation (Neumaier 1974):** All inner products, cross-sectional sums, log-likelihoods, and harmonic series $c(M) = \sum_{j=1}^M j^{-1}$ (summed in reverse from $M$ down to $1$) use Neumaier's improved Kahan-Babuška algorithm:
   $$s_{\text{new}} = s + x_k, \qquad c \leftarrow c + \begin{cases} (s - s_{\text{new}}) + x_k & |s| \ge |x_k|, \\ (x_k - s_{\text{new}}) + s & |s| < |x_k|, \end{cases} \qquad \hat{S} = s + c.$$
2. **Online Moments (Welford 1962):** Sample means and variances avoid catastrophic cancellation via:
   $$\delta_k = x_k - \mu_{k-1}, \qquad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \qquad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k).$$
3. **Log-Sum-Exp:** For any vector $x \in \mathbb{R}^n$, with $m = \max_i x_i$:
   $$\operatorname{LSE}(x) = m + \ln\!\left(\sum_{i=1}^n \exp(x_i - m)\right).$$
4. **Input Validation:** Every public entrypoint validates finiteness (`is_finite()`), strict dimension compatibility, and rank/positive-definiteness conditions, returning `Err(FactorError::...)` with zero panics (`unwrap`/`expect` strictly forbidden in library code).

---

## 1. Numerical Linear Algebra, Special Functions & HAC Foundations

### 1.1 Direct Decompositions

1. **Cholesky Factorization ($A = L L'$):** For symmetric positive-definite $A \in \mathbb{R}^{n \times n}$, lower-triangular $L$ satisfies:
   $$L_{j,j} = \sqrt{A_{j,j} - \sum_{k=0}^{j-1} L_{j,k}^2}, \qquad L_{i,j} = \frac{1}{L_{j,j}}\!\left(A_{i,j} - \sum_{k=0}^{j-1} L_{i,k} L_{j,k}\right) \quad (i > j).$$
   If $\|A\|_\infty = 0$ or $A_{j,j} - \sum_{k<j} L_{j,k}^2 \le \epsilon_{\text{chol}} \|A\|_\infty$ (default $\epsilon_{\text{chol}} = 10^{-14}$), return `FactorError::NotPositiveDefinite`. Complexity: $\frac{1}{3}n^3$ flops.
2. **LU Decomposition with Partial Pivoting ($P A = L U$):** Column-wise maximum absolute pivot selection; pivot threshold $\tau = \epsilon_{\text{piv}} \|A\|_\infty$ ($\epsilon_{\text{piv}} = 10^{-14}$) guards against singular systems (`FactorError::SingularMatrix`). Complexity: $\frac{2}{3}n^3$ flops.
3. **Householder QR Factorization ($A = Q R$):** For $A \in \mathbb{R}^{m \times n}$ ($m \ge n$), construct reflectors $H_j = I_m - \tau_j v_j v_j'$ with sign choice $\sigma = \operatorname{sgn}(x_0)\|x\|_2$ ($v_0 = x_0 + \sigma$) to avoid cancellation. Thin $Q \in \mathbb{R}^{m \times n}$ and upper triangular $R \in \mathbb{R}^{n \times n}$ satisfy $\|Q'Q - I_n\|_F \le c \cdot m \epsilon_{\text{mach}}$. Complexity: $2mn^2 - \frac{2}{3}n^3$ flops.
4. **OLS & Ridge Solvers:** Unregularized OLS $\min_b \|y - X b\|_2^2$ uses Householder QR (or SVD when rank-deficient); normal-equation SPD systems (IPCA Kronecker blocks, Barillas-Shanken covariance inversions) use Cholesky $L L'$ with automatic fallback to eigendecomposition/LU if near-singular.

### 1.2 Symmetric Eigenvalue Solvers

For symmetric $A = A' \in \mathbb{R}^{n \times n}$, `factor-core` provides two exact, zero-dependency solvers producing sorted eigenpairs $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n$ with orthonormal eigenvectors $Q'Q = I_n$.

#### A. Cyclic Jacobi Algorithm (Exact Full Spectrum)

Jacobi sweeps over all $n(n-1)/2$ upper-triangular pairs $(p, q)$ ($p < q$). Define off-diagonal Frobenius norm $\operatorname{off}(A) = \sqrt{2 \sum_{p < q} A_{pq}^2}$. Skip rotation if $|A_{pq}| \le \epsilon_{\text{rot}} \|A\|_F$ (threshold strategy during early sweeps). For nonzero $A_{pq}$, compute exact cancellation-free Givens rotation parameters:
$$\tau = \frac{A_{qq} - A_{pp}}{2 A_{pq}}, \qquad t = \frac{\operatorname{sgn}(\tau)}{|\tau| + \sqrt{1 + \tau^2}}, \qquad c = \frac{1}{\sqrt{1 + t^2}}, \qquad s = t c, \qquad \rho = \frac{s}{1 + c}.$$
Apply the similarity transform $A \leftarrow J(p,q,\theta)' A J(p,q,\theta)$ using Rutishauser updates:
$$A'_{pp} = A_{pp} - t A_{pq}, \qquad A'_{qq} = A_{qq} + t A_{pq}, \qquad A'_{pq} = A'_{qp} = 0,$$
and for all $k \notin \{p, q\}$:
$$A'_{kp} = A_{kp} - s(A_{kq} + \rho A_{kp}), \qquad A'_{kq} = A_{kq} + s(A_{kp} - \rho A_{kq}),$$
updating eigenvector columns identically: $Q'_{kp} = Q_{kp} - s(Q_{kq} + \rho Q_{kp})$, $Q'_{kq} = Q_{kq} + s(Q_{kp} - \rho Q_{kq})$.

- **Convergence Criterion:** $\operatorname{off}(A) \le \text{tol} \cdot \|A\|_F$ (default $\text{tol} = 10^{-13}$, internal $10^{-14}$, max 100 sweeps; scale-invariant across arbitrary covariance magnitudes; quadratic asymptotic convergence typically completes in 6–10 sweeps).
- **Complexity:** $O(n^3)$ per full spectrum ($\approx 6$–$10$ sweeps $\times 2n^3$ flops). Optimal for $n \le 400$ (e.g., $T = 360$ in Connor-Korajczyk PCA and $L = 10$ or $Lp = 60$ in IPCA).

#### B. Symmetric Lanczos with Full Reorthogonalization (Top-$K$ Large-$n$ Spectrum)

When $n$ is large and only the top $K \ll n$ eigenpairs are required, construct a Krylov basis $Q_m = [q_1, \dots, q_m] \in \mathbb{R}^{n \times m}$ and symmetric tridiagonal $T_m = \operatorname{tridiag}(\beta, \alpha, \beta) \in \mathbb{R}^{m \times m}$ starting from a deterministic unit vector $q_1 \in \mathbb{R}^n$ (seeded via `Xoshiro256StarStar`):

For $j = 1, \dots, m$:
1. $w = A q_j$ (parallelized across row blocks via `std::thread::scope` when $n \ge 256$).
2. If $j > 1$: $w \leftarrow w - \beta_{j-1} q_{j-1}$.
3. $\alpha_j = q_j' w$; $w \leftarrow w - \alpha_j q_j$.
4. **Full Reorthogonalization (Kahan-Parlett Double Modified Gram-Schmidt):** Repeat twice:
   $$h = Q_j' w, \qquad w \leftarrow w - Q_j h.$$
   This guarantees orthogonality $\|Q_m' Q_m - I_m\|_F = O(\epsilon_{\text{mach}})$ and prevents ghost eigenvalues.
5. $\beta_j = \|w\|_2$. If $\beta_j \le \epsilon_{\text{inv}} \|A\|_F$ (invariant subspace found), draw a new unit vector orthogonal to $Q_j$ via double MGS and continue, or terminate if $j \ge K$. Otherwise $q_{j+1} = w / \beta_j$.

Diagonalize the small $m \times m$ tridiagonal matrix $T_m = S \Theta S'$ via implicit-shift tridiagonal QR with Wilkinson shift (or Jacobi on $T_m$). The $i$-th Ritz pair $(\theta_i, u_i = Q_m s_i)$ satisfies the exact residual bound:
$$\|A u_i - \theta_i u_i\|_2 = |\beta_m| \cdot |s_{m, i}|.$$
- **Adaptive Dimension & Thick Restart:** Start with Krylov subspace $m = \min(n, \max(2K + 16, 40))$. If $\max_{1 \le i \le K} |\beta_m| |s_{m,i}| > \text{tol} \cdot \max(\|T_m\|_F, \|A\|_F)$, perform thick restart retaining the top $r = \min(m-2, \max(K+6, 2K))$ Ritz vectors as the invariant start (Wu & Simon 2000), or expand $m$. If $n \le 128$ or $K > n/3$, dispatch automatically to Cyclic Jacobi.
- **Complexity:** $O(m n^2 + m^2 n + m^3)$ for dense $A$ (or $O(m \cdot NT)$ via matrix-free $v \mapsto \frac{1}{NT} R'(R v)$ without forming $R'R$ explicitly).

#### C. Deterministic Eigenvector Sign Normalization

Eigenvectors are identified only up to $\pm 1$. For deterministic reproducibility and $10^{-8}$ cross-language parity, every eigenvector column $q_k$ is sign-normalized by locating the index $i^* = \arg\max_i |q_{i,k}|$ (breaking ties within $10^{-12}$ by smallest index $i$) and negating $q_k \leftarrow -q_k$ whenever $q_{i^*,k} < 0$. (Domain estimators with stronger economic sign rules, such as IPCA's $\bar{f}_k \ge 0$, apply their domain rule on top.)

### 1.3 Special Statistical Functions

All $p$-values and quantiles target relative error $\le 10^{-13}$ across full `f64` range:

1. **Log-Gamma $\ln \Gamma(z)$:** Lanczos approximation ($g = 7$, 9 coefficients) with reflection formula $\Gamma(z)\Gamma(1-z) = \pi / \sin(\pi z)$ for $z < 0.5$.
2. **Regularized Incomplete Beta $I_x(a, b)$:**
   $$I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1} (1-t)^{b-1}\,dt, \qquad B(a,b) = \exp(\ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a+b)).$$
   Using symmetry $I_x(a, b) = 1 - I_{1-x}(b, a)$ when $x > \frac{a+1}{a+b+2}$, evaluate via the modified Lentz continued fraction (Press et al. 2007, §6.4), converging to $10^{-15}$ in $< 100$ iterations.
3. **Standard Normal $\Phi(z)$ and Quantile $\Phi^{-1}(p)$:**
   - Upper tail $1 - \Phi(z) = \frac{1}{2}\operatorname{erfc}(z / \sqrt{2})$ evaluated via Cody's rational Chebyshev approximation for $\operatorname{erfc}$ (preserving sub-normal tail precision for extreme $|t| \in [6, 37]$).
   - Quantile $\Phi^{-1}(p)$ via Acklam's minimax rational approximation followed by one Halley refinement step:
     $$z_{n+1} = z_n - \frac{e_n}{1 + \frac{1}{2} z_n e_n}, \qquad e_n = \frac{\Phi(z_n) - p}{\phi(z_n)}.$$
4. **Student-$t$ Distribution ($\nu > 0$):**
   - Two-sided $p$-value: $p_{\text{2-sided}}(t; \nu) = I_{\frac{\nu}{\nu + t^2}}\!\left(\frac{\nu}{2}, \frac{1}{2}\right)$.
   - Quantile $t_{1-\alpha/2, \nu}$: Hill/Cornish-Fisher asymptotic initial guess refined by safeguarded Newton-Raphson on $\ln p_{\text{2-sided}}(t; \nu) = \ln \alpha$ (log-scale Newton prevents underflow when $\alpha / (M c(M)) \ll 10^{-8}$!).
5. **$F$-Distribution ($d_1 > 0, d_2 > 0$):**
   - Upper-tail $p$-value: $P(F_{d_1, d_2} \ge f) = I_{\frac{d_2}{d_2 + d_1 f}}\!\left(\frac{d_2}{2}, \frac{d_1}{2}\right)$ for $f \ge 0$.
6. **$\chi^2$ Distribution ($\nu > 0$):**
   - Upper-tail $p$-value via regularized upper incomplete gamma $Q(\nu/2, x/2)$ (series for $x/2 < \nu/2 + 1$, Lentz continued fraction otherwise).

### 1.4 Newey-West (1987) HAC Long-Run Covariance Estimator

Given a mean-zero (or demeaned) vector time series $\{\psi_t\}_{t=1}^T \subset \mathbb{R}^d$, define sample autocovariances:
$$\hat{\Gamma}_j = \frac{1}{T} \sum_{t=j+1}^T \psi_t \psi_{t-j}' \in \mathbb{R}^{d \times d}, \qquad j = 0, 1, \dots, L_{\text{lag}}.$$
With Bartlett kernel weights $w(j, L_{\text{lag}}) = 1 - \frac{j}{L_{\text{lag}} + 1}$ (guaranteeing positive semi-definiteness of $\hat{\Omega}$):
$$\hat{\Omega}_{\text{HAC}} = c_{\text{dof}} \left[\hat{\Gamma}_0 + \sum_{j=1}^{L_{\text{lag}}} \left(1 - \frac{j}{L_{\text{lag}} + 1}\right)\left(\hat{\Gamma}_j + \hat{\Gamma}_j'\right)\right],$$
where default automatic bandwidth is the Newey-West (1994) rule $L_{\text{lag}} = \lfloor 4 (T / 100)^{2/9} \rfloor$ (user-overridable), and optional small-sample degrees-of-freedom multiplier $c_{\text{dof}} = \frac{T}{T - k}$ (default $c_{\text{dof}} = 1$ for asymptotic parity unless enabled).

### 1.5 Deterministic PRNG (`rng.rs`)

- **Seeding:** `SplitMix64` expands a single `u64` seed into 4 non-zero 64-bit state words.
- **Generator:** `Xoshiro256StarStar` (Blackman & Vigna 2021), period $2^{256} - 1$, supporting exact `jump()` ($2^{128}$ steps) so multi-threaded bootstrap workers inside `std::thread::scope` receive provably disjoint, deterministic streams independent of thread scheduling order.
- **Uniform `f64`:** `(next_u64() >> 11) as f64 * 2.0_f64.powi(-53)` $\in [0, 1)$.
- **Gaussian `f64`:** Box-Muller transform with guard $u_1 = \max(u, 2^{-53})$ and cached spare variate.
- **Student-$t_\nu$:** Ratio $Z / \sqrt{V / \nu}$ where $Z \sim \mathcal{N}(0,1)$ and $V \sim \chi^2_\nu$ via Marsaglia-Tsang (2000) Gamma generator ($\text{Gamma}(\nu/2, 2)$).

---

## 2. Connor & Korajczyk (1986, JFE) Asymptotic PCA & Factor Count Selection

### 2.1 Statistical Model

Consider a cross-sectional panel of $N$ asset excess returns over $T$ periods governed by an approximate $K$-factor structure (Chamberlain & Rothschild 1983; Connor & Korajczyk 1986; Bai 2003):
$$r_{i,t} = \lambda_i' f_t + e_{i,t}, \qquad i = 1, \dots, N, \; t = 1, \dots, T,$$
or in matrix form:
$$R = \Lambda F + E, \qquad R \in \mathbb{R}^{N \times T}, \; \Lambda \in \mathbb{R}^{N \times K}, \; F \in \mathbb{R}^{K \times T}, \; E \in \mathbb{R}^{N \times T}.$$
Depending on `DemeanMode`:
- `None`: $\tilde{R} = R$ (standard Connor-Korajczyk 1986 on raw excess returns, preserving risk-premia mean information in $\Lambda F$).
- `TimeSeries`: $\tilde{R} = R M_T$ (used in Giglio-Xiu Pass 1 to extract zero-mean innovations $v_t$).
- `CrossSection`: $\tilde{R} = M_N R$.
- `Double`: $\tilde{R} = M_N R M_T$.

### 2.2 Dual Asymptotic PCA Estimator

The least-squares objective minimizes the Frobenius reconstruction error:
$$\min_{\Lambda \in \mathbb{R}^{N \times K},\, F \in \mathbb{R}^{K \times T}} \frac{1}{NT} \|\tilde{R} - \Lambda F\|_F^2$$
subject to one of two standard identification normalizations:
1. **`FactorsOrthogonal` (Connor-Korajczyk 1986 / Bai-Ng 2002 default):**
   $$\frac{1}{T} \hat{F} \hat{F}' = I_K, \qquad \frac{1}{N} \hat{\Lambda}' \hat{\Lambda} = D_K = \operatorname{diag}(\hat{\mu}_1, \dots, \hat{\mu}_K), \qquad \hat{\mu}_1 \ge \dots \ge \hat{\mu}_K > 0.$$
2. **`LoadingsOrthogonal` (Bai 2003 loadings-normalized convention):**
   $$\frac{1}{N} \hat{\Lambda}' \hat{\Lambda} = I_K, \qquad \frac{1}{T} \hat{F} \hat{F}' = D_K = \operatorname{diag}(\hat{\mu}_1, \dots, \hat{\mu}_K).$$

Because $\tilde{R}'\tilde{R} \in \mathbb{R}^{T \times T}$ and $\tilde{R}\tilde{R}' \in \mathbb{R}^{N \times N}$ share the exact same nonzero eigenvalues $\hat{\mu}_1 \ge \dots \ge \hat{\mu}_r$ ($r = \min(N, T)$), the estimator automatically selects the smaller Gram matrix:

- **Case 1 ($T \le N$, Connor-Korajczyk cross-sectional dual):**
  Form the $T \times T$ cross-sectional outer-product matrix:
  $$\Omega_T = \frac{1}{NT} \tilde{R}' \tilde{R} \in \mathbb{R}^{T \times T}.$$
  Compute top-$K$ eigenpairs $\{(\hat{\mu}_k, u_k)\}_{k=1}^K$ of $\Omega_T$ via Cyclic Jacobi or Symmetric Lanczos, where $U_K = [u_1, \dots, u_K] \in \mathbb{R}^{T \times K}$ satisfies $U_K' U_K = I_K$.
  Under `FactorsOrthogonal`:
  $$\hat{F} = \sqrt{T}\, U_K' \in \mathbb{R}^{K \times T}, \qquad \hat{\Lambda} = \frac{1}{T} \tilde{R} \hat{F}' = \frac{1}{\sqrt{T}} \tilde{R} U_K \in \mathbb{R}^{N \times K}.$$
  Check normalization: $\frac{1}{T}\hat{F}\hat{F}' = U_K' U_K = I_K$ and $\frac{1}{N}\hat{\Lambda}'\hat{\Lambda} = \frac{1}{NT} U_K' \tilde{R}' \tilde{R} U_K = U_K' \Omega_T U_K = D_K$. Exact.
  Under `LoadingsOrthogonal` (for $\hat{\mu}_k > 0$):
  $$\hat{\Lambda}_{\text{lo}} = \hat{\Lambda} D_K^{-1/2}, \qquad \hat{F}_{\text{lo}} = D_K^{1/2} \hat{F}.$$

- **Case 2 ($N < T$, Standard $N \times N$ covariance dual):**
  Form $\Omega_N = \frac{1}{NT} \tilde{R} \tilde{R}' \in \mathbb{R}^{N \times N}$, extract top-$K$ eigenpairs $\{(\hat{\mu}_k, v_k)\}_{k=1}^K$ with $V_K' V_K = I_K$.
  Under `LoadingsOrthogonal`:
  $$\hat{\Lambda}_{\text{lo}} = \sqrt{N}\, V_K \in \mathbb{R}^{N \times K}, \qquad \hat{F}_{\text{lo}} = \frac{1}{N} \hat{\Lambda}_{\text{lo}}' \tilde{R} = \frac{1}{\sqrt{N}} V_K' \tilde{R} \in \mathbb{R}^{K \times T}.$$
  Under `FactorsOrthogonal` (for $\hat{\mu}_k > 0$):
  $$\hat{F} = D_K^{-1/2} \hat{F}_{\text{lo}}, \qquad \hat{\Lambda} = \hat{\Lambda}_{\text{lo}} D_K^{1/2}.$$

### 2.3 Variance Decomposition and Fit Statistics

Let $\hat{E} = \tilde{R} - \hat{\Lambda} \hat{F}$ and total sum of squares $\text{TSS} = \|\tilde{R}\|_F^2 = NT \sum_{j=1}^{\min(N,T)} \hat{\mu}_j$.
- **Explained variance ratio of factor $k$:** $\text{EVR}_k = \frac{\hat{\mu}_k}{\sum_{j=1}^{\min(N,T)} \hat{\mu}_j}$.
- **Total panel $R^2$:**
  $$R^2_{\text{total}}(K) = 1 - \frac{\|\tilde{R} - \hat{\Lambda}\hat{F}\|_F^2}{\|\tilde{R}\|_F^2} = \sum_{k=1}^K \text{EVR}_k.$$
- **Asset-level $R^2_i$:** $R^2_i = 1 - \frac{\sum_{t=1}^T \hat{e}_{i,t}^2}{\sum_{t=1}^T \tilde{r}_{i,t}^2}$ (for $\sum_t \tilde{r}_{i,t}^2 > 0$).
- **Residual variance:** $V(K) = \frac{1}{NT} \|\tilde{R} - \hat{\Lambda}\hat{F}\|_F^2 = \frac{\text{TSS}}{NT} - \sum_{k=1}^K \hat{\mu}_k$.

### 2.4 Factor Count Selection: Bai & Ng (2002) and Ahn & Horenstein (2013)

Given a candidate ceiling $k_{\max} < \min(N, T)$ (default $\min(15, \lfloor \min(N,T)/3 \rfloor)$), define $V(k) = \frac{1}{NT}\|\tilde{R} - \hat{\Lambda}_k \hat{F}_k\|_F^2$ for $k = 0, 1, \dots, k_{\max}$ (with $V(0) = \frac{1}{NT}\|\tilde{R}\|_F^2$), $\hat{\sigma}^2 = V(k_{\max})$, and $C_{NT}^2 = \min(N, T)$.

**Bai & Ng (2002, Econometrica) Panel Information Criteria:**
$$IC_{p1}(k) = \ln V(k) + k \left(\frac{N+T}{NT}\right) \ln\!\left(\frac{NT}{N+T}\right),$$
$$IC_{p2}(k) = \ln V(k) + k \left(\frac{N+T}{NT}\right) \ln C_{NT}^2,$$
$$IC_{p3}(k) = \ln V(k) + k \frac{\ln C_{NT}^2}{C_{NT}^2}.$$
The corresponding $PC_{pj}(k)$ criteria replace $\ln V(k)$ with $V(k)$ and multiply each penalty term by $\hat{\sigma}^2$:
$$PC_{pj}(k) = V(k) + k \hat{\sigma}^2 g_j(N, T), \qquad j \in \{1, 2, 3\}.$$
The selected factor count is $\hat{k}_{IC_j} = \arg\min_{0 \le k \le k_{\max}} IC_{pj}(k)$.

**Ahn & Horenstein (2013, Econometrica) Eigenvalue Ratio ($ER$) & Growth Ratio ($GR$):**
With sorted eigenvalues $\hat{\mu}_1 \ge \dots \ge \hat{\mu}_{k_{\max}+1}$ of $\Omega$:
$$ER(k) = \frac{\hat{\mu}_k}{\hat{\mu}_{k+1}}, \qquad GR(k) = \frac{\ln\!\left(1 + \hat{\mu}_k / V(k)\right)}{\ln\!\left(1 + \hat{\mu}_{k+1} / V(k+1)\right)}, \qquad k = 1, \dots, k_{\max},$$
with mock eigenvalue $\hat{\mu}_0 = V(0) / \ln(\min(N, T))$ if $k = 0$ is evaluated. Selected factor count: $\hat{k}_{ER} = \arg\max_{1 \le k \le k_{\max}} ER(k)$, $\hat{k}_{GR} = \arg\max_{1 \le k \le k_{\max}} GR(k)$.

### 2.5 Unbalanced Panels (Connor & Korajczyk 1987 / Stock & Watson 2002)

When an observation mask $O \in \{0, 1\}^{N \times T}$ indicates missing returns, Connor & Korajczyk (1987) define the pairwise cross-sectional second-moment matrix:
$$(\Omega_T^{\text{unbal}})_{t,s} = \frac{1}{N_{t,s}} \sum_{i : O_{i,t} = O_{i,s} = 1} \tilde{r}_{i,t} \tilde{r}_{i,s}, \qquad N_{t,s} = \sum_{i=1}^N O_{i,t} O_{i,s}.$$
If $N_{t,s} = 0$ for any pair $(t, s)$ or $\Omega_T^{\text{unbal}}$ loses positive semi-definiteness, iterative Stock-Watson (2002) EM imputation alternates $\tilde{r}_{i,t}^{(m)} = (\hat{\Lambda}^{(m-1)}\hat{F}^{(m-1)})_{i,t}$ on missing entries $(O_{i,t}=0)$ with exact PCA on the completed panel until $\|\hat{\Lambda}^{(m)}\hat{F}^{(m)} - \hat{\Lambda}^{(m-1)}\hat{F}^{(m-1)}\|_F / \|\hat{\Lambda}^{(m)}\hat{F}^{(m)}\|_F < 10^{-10}$.

### 2.6 Asymptotic Theory, Edge Cases, and Complexity

- **Consistency Rate (Bai 2003):** Under strong factors and weak cross-sectional/serial error dependence, $\frac{1}{T}\|\hat{F} - H F\|_F^2 = O_p(\delta_{NT}^{-2})$ where $\delta_{NT} = \min(\sqrt{N}, \sqrt{T})$.
- **Edge Cases:** Reject $K = 0$, $K \ge \min(N, T)$ when computing $V(K)$ with zero residual (guard $\ln V(k)$ against $V(k) \le 0$ by flooring at $\epsilon_{\text{mach}}$ or disallowing $k_{\max} \ge \operatorname{rank}(\tilde{R})$), degenerate zero eigenvalues (warn/error on `LoadingsOrthogonal` rescale by $\hat{\mu}_k^{-1/2}$ if $\hat{\mu}_k \le 10^{-14}$), and all-zero return panels (`TSS == 0`).
- **Complexity:** Forming $\Omega_T$ costs $O(N T^2)$ flops (parallelized across blocks via `std::thread::scope`); eigendecomposition costs $O(T^3)$ (Jacobi) or $O(m T^2)$ (Lanczos). For $N = 500, T = 360$, $NT^2 \approx 6.48 \times 10^7$ flops ($< 20\text{ ms}$ in release Rust).

---

## 3. Kelly, Pruitt & Su (2019, JFE) Instrumented PCA (IPCA)

### 3.1 Model Specification

IPCA allows factor loadings (and optionally mispricing alphas) to vary dynamically as linear functions of observable $L$-dimensional firm characteristics $z_{i,t} \in \mathbb{R}^L$ (typically including a constant column $1$ or cross-sectionally ranked/standardized characteristics):
$$r_{i,t+1} = \alpha_{i,t} + \beta_{i,t}' f_{t+1} + \varepsilon_{i,t+1},$$
$$\alpha_{i,t} = z_{i,t}' \Gamma_\alpha + \nu_{\alpha,i,t}, \qquad \beta_{i,t} = z_{i,t}' \Gamma_\beta + \nu_{\beta,i,t},$$
where $\Gamma_\beta \in \mathbb{R}^{L \times K}$, $\Gamma_\alpha \in \mathbb{R}^{L \times 1}$, and $f_{t+1} \in \mathbb{R}^K$. Stacking all $N_t$ active stocks in period $t$ into $r_{t+1} \in \mathbb{R}^{N_t}$ and $Z_t \in \mathbb{R}^{N_t \times L}$:
$$r_{t+1} = Z_t \Gamma_\alpha + Z_t \Gamma_\beta f_{t+1} + \varepsilon_{t+1}^*.$$
- **Restricted IPCA (`include_alpha = false`):** $\Gamma_\alpha \equiv 0$, $p = K$, $\Gamma = \Gamma_\beta \in \mathbb{R}^{L \times K}$, $\tilde{f}_{t+1} = f_{t+1} \in \mathbb{R}^K$.
- **Unrestricted IPCA (`include_alpha = true`):** $\Gamma_\alpha \in \mathbb{R}^L$ free, $p = K + 1$, $\Gamma = [\Gamma_\beta, \Gamma_\alpha] \in \mathbb{R}^{L \times (K+1)}$, $\tilde{f}_{t+1} = [f_{t+1}', 1]' \in \mathbb{R}^{K+1}$.

### 3.2 Objective Function and Managed-Portfolio Sufficiency Theorem

IPCA solves the nonlinear panel least-squares problem (with optional Tikhonov stabilization $\rho \ge 0$, default $\rho = 0$):
$$\mathcal{L}(\Gamma, F) = \sum_{t=1}^T \left\| r_{t+1} - Z_t \Gamma \tilde{f}_{t+1} \right\|_2^2 + \rho \|\Gamma\|_F^2.$$

**Managed-Portfolio Reduction (KPS 2019, Section 2.1):** For each period $t = 1, \dots, T$, precompute the $L$-vector of characteristic-managed portfolio returns and the $L \times L$ characteristic second-moment matrix:
$$x_{t+1} = \frac{1}{N_t} Z_t' r_{t+1} \in \mathbb{R}^L, \qquad W_t = \frac{1}{N_t} Z_t' Z_t \in \mathbb{R}^{L \times L}.$$
Expanding the objective:
$$\mathcal{L}(\Gamma, F) = \sum_{t=1}^T \|r_{t+1}\|_2^2 - 2 \sum_{t=1}^T N_t \tilde{f}_{t+1}' \Gamma' x_{t+1} + \sum_{t=1}^T N_t \tilde{f}_{t+1}' \Gamma' W_t \Gamma \tilde{f}_{t+1} + \rho \|\Gamma\|_F^2.$$
Because $\sum_t \|r_{t+1}\|_2^2$ is constant with respect to $(\Gamma, F)$, the first-order conditions depend **exclusively** on $\{(x_{t+1}, W_t, N_t)\}_{t=1}^T$. Precomputing $(x_{t+1}, W_t)$ once reduces each ALS iteration from $O(NTLK)$ to $O(TL^2K + L^3 K^3)$—over $50\times$ faster on $N = 500$ while yielding bit-for-bit identical FOCs up to floating-point associativity!

### 3.3 Exact Alternating Least Squares (ALS) FOCs and Block Hessians

#### Step A: Update Factors $f_{t+1}$ Given $\Gamma = (\Gamma_\beta, \Gamma_\alpha)$

For each period $t = 1, \dots, T$ independently (parallelizable over $t$):
$$\nabla_{f_{t+1}} \mathcal{L} = 2 N_t \left[ \Gamma_\beta' W_t \Gamma_\beta f_{t+1} - \Gamma_\beta'(x_{t+1} - W_t \Gamma_\alpha) \right] = 0,$$
$$H_{f,t} = \nabla^2_{f_{t+1}} \mathcal{L} = 2 N_t \Gamma_\beta' W_t \Gamma_\beta \in \mathbb{R}^{K \times K} \quad (\text{symmetric PSD}).$$
Thus the exact closed-form update is the $K \times K$ SPD linear system:
$$\left(\Gamma_\beta' W_t \Gamma_\beta\right) f_{t+1} = \Gamma_\beta' (x_{t+1} - W_t \Gamma_\alpha).$$
(In the restricted model, $\Gamma_\alpha = 0$ so RHS is $\Gamma_\beta' x_{t+1}$.)

#### Step B: Update $\Gamma$ Given $F = \{f_{t+1}\}_{t=1}^T$

Using the Kronecker identity $Z_t \Gamma \tilde{f}_{t+1} = (\tilde{f}_{t+1}' \otimes Z_t)\operatorname{vec}(\Gamma)$ with $\gamma = \operatorname{vec}(\Gamma) \in \mathbb{R}^{Lp}$ (where block $k \in \{0, \dots, p-1\}$ holds column $k$ of $\Gamma$, length $L$):
$$\nabla_{\gamma} \mathcal{L} = 2 \left[\sum_{t=1}^T N_t \left(\tilde{f}_{t+1}\tilde{f}_{t+1}' \otimes W_t\right) + \rho I_{Lp}\right] \gamma - 2 \sum_{t=1}^T N_t \operatorname{vec}\!\left(x_{t+1} \tilde{f}_{t+1}'\right) = 0,$$
$$H_{\Gamma} = \nabla^2_{\gamma} \mathcal{L} = 2 \left[\sum_{t=1}^T N_t \left(\tilde{f}_{t+1}\tilde{f}_{t+1}' \otimes W_t\right) + \rho I_{Lp}\right] \in \mathbb{R}^{Lp \times Lp} \quad (\text{symmetric PSD}).$$
In block form, the $(a, b)$ block of size $L \times L$ ($0 \le a, b < p$) of the LHS matrix $A_\Gamma$ is:
$$(A_\Gamma)_{[a,b]} = \sum_{t=1}^T N_t \tilde{f}_{a,t+1} \tilde{f}_{b,t+1} W_t + \rho \delta_{ab} I_L,$$
and block $a$ of the RHS vector $b_\Gamma \in \mathbb{R}^{Lp}$ is:
$$(b_\Gamma)_{[a]} = \sum_{t=1}^T N_t \tilde{f}_{a,t+1} x_{t+1}.$$
Solve $A_\Gamma \gamma = b_\Gamma$ via Cholesky factorization ($O((Lp)^3/3)$ flops; for $L=10, K=5, p=6$, $Lp = 60$ takes $< 50\,\mu\text{s}$).

### 3.4 Exact Identification and Canonical Normalization

Because $\Gamma_\alpha + \Gamma_\beta f_{t+1} = (\Gamma_\alpha - \Gamma_\beta c) + (\Gamma_\beta R)(R^{-1}(f_{t+1} + c))$ for any nonsingular $R \in \mathbb{R}^{K \times K}$ and shift $c \in \mathbb{R}^K$, each ALS iteration (and final output) imposes the canonical KPS (2019, Section 2.1 & Appendix A) normalization in exact order:

1. **Orthonormalize $\Gamma_\beta$:** Compute thin QR (or Cholesky $R_1' R_1 = \Gamma_\beta'\Gamma_\beta$) such that $\Gamma_\beta = Q R_1$ with $Q \in \mathbb{R}^{L \times K}, Q'Q = I_K$. Update $\Gamma_\beta \leftarrow Q$ and $F \leftarrow R_1 F$.
2. **Orthogonalize $\Gamma_\alpha \perp \Gamma_\beta$ (if `include_alpha = true`):**
   Compute $\delta = \Gamma_\beta' \Gamma_\alpha \in \mathbb{R}^K$. Set:
   $$\Gamma_\alpha \leftarrow \Gamma_\alpha - \Gamma_\beta \delta, \qquad f_{t+1} \leftarrow f_{t+1} + \delta \quad (\forall t = 1, \dots, T).$$
   This preserves $Z_t \Gamma_\alpha + Z_t \Gamma_\beta f_{t+1}$ identically while enforcing $\Gamma_\beta' \Gamma_\alpha = 0$.
3. **Diagonalize Factor Second-Moment Matrix:**
   Form $M_F = \frac{1}{T} F F' \in \mathbb{R}^{K \times K}$ and eigendecompose $M_F = U D U'$ with eigenvalues ordered descending $d_1 \ge \dots \ge d_K \ge 0$ and $U'U = I_K$. Update:
   $$\Gamma_\beta \leftarrow \Gamma_\beta U, \qquad F \leftarrow U' F.$$
   Observe that $\Gamma_\beta' \Gamma_\beta = U' Q' Q U = I_K$, $\Gamma_\beta' \Gamma_\alpha = U' (Q' \Gamma_\alpha) = 0$ (preserved!), and $\frac{1}{T} F F' = D$ is diagonal descending.
4. **Canonical Sign Orientation:** For each factor $k = 1, \dots, K$, compute $\bar{f}_k = \frac{1}{T}\sum_{t=1}^T f_{k,t+1}$. If $\bar{f}_k < -10^{-14}$ (or $|\bar{f}_k| \le 10^{-14}$ and the largest-magnitude element of column $k$ of $\Gamma_\beta$ is negative), negate column $k$ of $\Gamma_\beta$ and row $k$ of $F$.

### 3.5 Initialization, Convergence, and Goodness-of-Fit Metrics

- **Initialization:** Form the $L \times T$ matrix of managed portfolio returns $X = [x_1, \dots, x_T]$. Compute the top-$K$ left singular vectors $U_K \in \mathbb{R}^{L \times K}$ of $X$ via eigendecomposition of $\frac{1}{T} X X'$. Set $\Gamma_\beta^{(0)} = U_K$, $\Gamma_\alpha^{(0)} = 0$, and compute $F^{(0)}$ via Step A.
- **Convergence Criterion:** At iteration $m$, after applying canonical normalization:
  $$\Delta^{(m)} = \max\!\left(\|\Gamma_\beta^{(m)} - \Gamma_\beta^{(m-1)}\|_\infty,\; \|\Gamma_\alpha^{(m)} - \Gamma_\alpha^{(m-1)}\|_\infty,\; \|F^{(m)} - F^{(m-1)}\|_\infty\right) < \text{tol},$$
  with default $\text{tol} = 10^{-10}$ (well below the $10^{-8}$ parity target) and `max_iter = 2000`. Monotonic decrease $\mathcal{L}^{(m)} \le \mathcal{L}^{(m-1)} + 10^{-12} \mathcal{L}^{(0)}$ is checked at every iteration.
- **Panel & Managed-Portfolio $R^2$ (KPS 2019, eqs. 8–9):**
  Let $\bar{f} = \frac{1}{T}\sum_{t=1}^T \hat{f}_{t+1}$ and $\hat{r}_{i,t+1} = z_{i,t}'(\hat{\Gamma}_\alpha + \hat{\Gamma}_\beta \hat{f}_{t+1})$, $\hat{r}^{\text{pred}}_{i,t+1} = z_{i,t}'(\hat{\Gamma}_\alpha + \hat{\Gamma}_\beta \bar{f})$:
  $$R^2_{\text{total}} = 1 - \frac{\sum_{t=1}^T \sum_{i \in \mathcal{I}_t} (r_{i,t+1} - \hat{r}_{i,t+1})^2}{\sum_{t=1}^T \sum_{i \in \mathcal{I}_t} r_{i,t+1}^2}, \qquad R^2_{\text{pred}} = 1 - \frac{\sum_{t=1}^T \sum_{i \in \mathcal{I}_t} (r_{i,t+1} - \hat{r}^{\text{pred}}_{i,t+1})^2}{\sum_{t=1}^T \sum_{i \in \mathcal{I}_t} r_{i,t+1}^2}.$$
  Analogously on managed portfolios $x_{t+1} \in \mathbb{R}^L$ with $\hat{x}_{t+1} = W_t(\hat{\Gamma}_\alpha + \hat{\Gamma}_\beta \hat{f}_{t+1})$ and $\hat{x}^{\text{pred}}_{t+1} = W_t(\hat{\Gamma}_\alpha + \hat{\Gamma}_\beta \bar{f})$:
  $$R^2_{\text{total}, x} = 1 - \frac{\sum_{t=1}^T \|x_{t+1} - \hat{x}_{t+1}\|_2^2}{\sum_{t=1}^T \|x_{t+1}\|_2^2}, \qquad R^2_{\text{pred}, x} = 1 - \frac{\sum_{t=1}^T \|x_{t+1} - \hat{x}^{\text{pred}}_{t+1}\|_2^2}{\sum_{t=1}^T \|x_{t+1}\|_2^2}.$$

### 3.6 Wild Residual Bootstrap Inference (KPS 2019, Section 2.2)

1. **Test of Zero Pricing Errors $H_0: \Gamma_\alpha = 0$:**
   - Compute unrestricted estimate $\hat{\Gamma}_\alpha$ and test statistic $W_\alpha = \hat{\Gamma}_\alpha' \hat{\Gamma}_\alpha$.
   - Estimate the restricted model ($\Gamma_\alpha = 0$) to obtain $(\hat{\Gamma}_{\beta,0}, \hat{F}_0)$ and managed-portfolio residuals $\hat{d}_{t+1} = x_{t+1} - W_t \hat{\Gamma}_{\beta,0} \hat{f}_{0,t+1} \in \mathbb{R}^L$ for $t = 1, \dots, T$.
   - For each bootstrap draw $b = 1, \dots, B$ (parallelized via `std::thread::scope` with jumped `Xoshiro256StarStar` streams):
     - Draw independent time indices $q_t^{(b)} \sim \operatorname{Unif}\{1, \dots, T\}$ and wild multipliers $\xi_t^{(b)}$ with mean $0$ and unit variance (KPS 2019 default: Student-$t_5$ rescaled by $\sqrt{3/5}$ so $\operatorname{Var}(\xi_t^{(b)}) = 1$; also supporting Rademacher $\pm 1$, Mammen two-point, and $\mathcal{N}(0,1)$).
     - Construct pseudo managed portfolios $\tilde{x}_{t+1}^{(b)} = W_t \hat{\Gamma}_{\beta,0} \hat{f}_{0,t+1} + \xi_t^{(b)} \hat{d}_{q_t^{(b)}}$ keeping $\{W_t, N_t\}$ fixed.
     - Re-estimate unrestricted IPCA on $\{(\tilde{x}_{t+1}^{(b)}, W_t, N_t)\}$ to obtain $\hat{\Gamma}_\alpha^{(b)}$ and $W_\alpha^{(b)} = \|\hat{\Gamma}_\alpha^{(b)}\|_2^2$.
   - Bootstrap $p$-value: $p_{\text{boot}} = \frac{1 + \sum_{b=1}^B \mathbf{1}(W_\alpha^{(b)} \ge W_\alpha)}{B + 1}$ (exact finite-sample validity; raw proportion $\frac{1}{B}\sum \mathbf{1}(\cdot)$ converges identically as $B \to \infty$).

2. **Test of Characteristic Significance $H_0: \gamma_{\beta,\ell} = 0$ (row $\ell$ of $\Gamma_\beta$ is zero):**
   - Test statistic $W_{\beta,\ell} = \hat{\gamma}_{\beta,\ell} \hat{\gamma}_{\beta,\ell}' = \sum_{k=1}^K \hat{\Gamma}_{\beta,\ell,k}^2$.
   - Estimate constrained model with row $\ell$ of $\Gamma_\beta$ fixed to $0$ (by solving Step B over the remaining $(L-1)p$ parameters), form residuals $\hat{d}_{t+1}^{(-\ell)}$, resample identically as above, re-estimate unconstrained IPCA, and compute $p_\ell = \frac{1 + \sum_{b=1}^B \mathbf{1}(W_{\beta,\ell}^{(b)} \ge W_{\beta,\ell})}{B + 1}$.

### 3.7 Edge Cases and Algorithmic Complexity

- **Edge Cases:** Require $1 \le K \le L$ (and $L \ge 1$); guard against collinear characteristics ($W_t$ rank-deficient: allow optional `ridge_penalty > 0`, otherwise return `FactorError::SingularMatrix` or `NotPositiveDefinite`); require $N_t \ge 1$ for every active period $t$; handle cross-sectional characteristic standardization (`CrossSectionalRank` mapping cross-sectional ranks to $[-0.5, 0.5]$ as in KPS 2019, or `CrossSectionalZScore`).
- **Complexity:** Precomputing managed portfolios: $O(N T L^2)$. Per ALS iteration: Step A costs $O(T(L^2 K + L K^2 + K^3))$; Step B costs $O(T L^2 p^2 + (Lp)^3)$. Total for $N=500, T=360, L=10, K=5$, 50 iterations: $\approx 1.8 \times 10^7$ precompute flops + $50 \times 2.5 \times 10^6 \approx 1.4 \times 10^8$ flops ($< 30\text{ ms}$ single-threaded).

---

## 4. Giglio & Xiu (2021, JPE) 3-Pass Omitted-Factor-Robust Risk Premia Estimator

### 4.1 Model and Rotation/Omitted-Factor Invariance

Test-asset excess returns $r_t \in \mathbb{R}^N$ and observed candidate factors $g_t \in \mathbb{R}^D$ follow the linear factor economy (Giglio & Xiu 2021, JPE, eqs. 1–3):
$$r_t = \gamma_0 \iota_N + \beta \gamma + \beta v_t + u_t, \qquad \mathbb{E}[v_t] = 0, \quad \mathbb{E}[u_t] = 0,$$
$$g_t = \mu_g + \eta v_t + z_t, \qquad \mathbb{E}[z_t] = 0, \quad \mathbb{E}[z_t \mid v_t] = 0,$$
where $v_t \in \mathbb{R}^p$ contains **all** true latent pricing factors (including factors unobserved or omitted by the researcher), $\gamma \in \mathbb{R}^p$ is the vector of latent factor risk premia, $\gamma_0 \in \mathbb{R}$ is an optional zero-beta excess return ($\gamma_0 = 0$ in the baseline excess-return specification), $\eta \in \mathbb{R}^{D \times p}$ maps latent pricing factors to $g_t$, and $z_t \in \mathbb{R}^D$ is measurement error orthogonal to $v_t$.

The true risk premium of candidate factors $g_t$ is defined as:
$$\lambda_g = \eta \gamma \in \mathbb{R}^D.$$

**Invariance Theorem (GX 2021, Proposition 1):** For any nonsingular rotation $H \in \mathbb{R}^{p \times p}$, transforming $v_t \mapsto H v_t$, $\beta \mapsto \beta H^{-1}$, $\gamma \mapsto H \gamma$, and $\eta \mapsto \eta H^{-1}$ leaves both observable distributions $(r_t, g_t)$ and the target parameter invariant:
$$(\eta H^{-1})(H \gamma) = \eta \gamma = \lambda_g.$$
Consequently, even when $g_t$ is contaminated by substantial measurement error $z_t$ and the researcher omits $p - 1$ control factors from the test specification, recovering the latent factor space $\operatorname{span}(V)$ from $R$ eliminates both omitted-variable bias and classical errors-in-variables attenuation bias.

### 4.2 Exact Three-Pass Estimator

Let $\bar{r} = \frac{1}{T} R \iota_T \in \mathbb{R}^N$, $\bar{R} = R M_T \in \mathbb{R}^{N \times T}$ (time-demeaned test-asset returns), and $\bar{G} = G M_T \in \mathbb{R}^{D \times T}$ (time-demeaned candidate factors). Choose latent factor dimension $\hat{p} = K$ (fixed or selected via Bai-Ng / Ahn-Horenstein).

- **Pass 1 (PCA Extraction of Latent Factors and Loadings):**
  Apply Connor-Korajczyk Asymptotic PCA (`DemeanMode::TimeSeries`, `FactorsOrthogonal`) to $\bar{R}$ for top $K$ factors:
  $$\hat{V} = \sqrt{T}\, U_K' \in \mathbb{R}^{K \times T} \quad \left(\frac{1}{T}\hat{V}\hat{V}' = I_K\right), \qquad \hat{\beta} = \frac{1}{T} \bar{R} \hat{V}' \in \mathbb{R}^{N \times K}.$$
  Note that $\hat{V} \iota_T = 0$ identically because $\bar{R} \iota_T = 0$.

- **Pass 2 (Cross-Sectional Regression for Latent Risk Premia):**
  - *Baseline (`include_zero_beta = false`):*
    $$\hat{\gamma} = (\hat{\beta}' \hat{\beta})^{-1} \hat{\beta}' \bar{r} \in \mathbb{R}^K.$$
    Under Pass 1 normalization, $\hat{\beta}'\hat{\beta} = N \operatorname{diag}(\hat{\mu}_1, \dots, \hat{\mu}_K)$ is already diagonal! (Still solved cleanly via QR/Cholesky in general.)
  - *Zero-Beta Extension (`include_zero_beta = true`):*
    Let $\tilde{\beta} = [\iota_N, \hat{\beta}] \in \mathbb{R}^{N \times (K+1)}$ and solve:
    $$\begin{bmatrix} \hat{\gamma}_0 \\ \hat{\gamma} \end{bmatrix} = (\tilde{\beta}' \tilde{\beta})^{-1} \tilde{\beta}' \bar{r}.$$
  Pricing errors and cross-sectional fit:
  $$\hat{\alpha}_N = \bar{r} - \hat{\gamma}_0 \iota_N - \hat{\beta}\hat{\gamma} \in \mathbb{R}^N, \qquad R^2_{\text{CS}} = 1 - \frac{\|\hat{\alpha}_N\|_2^2}{\|M_N \bar{r}\|_2^2} \quad (\text{or } 1 - \|\hat{\alpha}_N\|_2^2 / \|\bar{r}\|_2^2 \text{ when } \gamma_0 = 0).$$
  Both uncentered and centered $R^2_{\text{CS}}$ are documented; `cross_sectional_r2` uses $1 - \|\hat{\alpha}_N\|_2^2 / \|\bar{r}\|_2^2$ when `include_zero_beta = false` and $1 - \|\hat{\alpha}_N\|_2^2 / \|M_N \bar{r}\|_2^2$ when `include_zero_beta = true`.

- **Pass 3 (Time-Series Projection of Candidate Factors onto Latent Space):**
  $$\hat{\eta} = \bar{G} \hat{V}' (\hat{V} \hat{V}')^{-1} = \frac{1}{T} \bar{G} \hat{V}' \in \mathbb{R}^{D \times K}.$$
  Denoised (factor-mimicking) candidate series and measurement-error residuals:
  $$\hat{G}_{\text{denoised}} = \hat{\eta} \hat{V} \in \mathbb{R}^{D \times T}, \qquad \hat{Z} = \bar{G} - \hat{\eta} \hat{V} \in \mathbb{R}^{D \times T}.$$

- **Final 3-Pass Risk Premia Estimate:**
  $$\hat{\lambda}_g = \hat{\eta} \hat{\gamma} \in \mathbb{R}^D.$$

### 4.3 Asymptotic Distribution, Influence Function, and HAC Inference

Under Giglio & Xiu (2021, Theorems 2–3) as $N, T \to \infty$ with $\sqrt{T}/N \to 0$, expanding $\hat{\lambda}_g - \lambda_g = \eta(\hat{\gamma} - \gamma) + (\hat{\eta} - \eta)\gamma + o_p(T^{-1/2})$ yields the exact first-order asymptotic expansion:
$$\sqrt{T}(\hat{\lambda}_g - \lambda_g) = \frac{1}{\sqrt{T}} \sum_{t=1}^T \psi_t + o_p(1), \qquad \psi_t = \eta v_t + z_t \left(\gamma' \Sigma_v^{-1} v_t\right) \in \mathbb{R}^D.$$
Notice that this expansion holds both with $\gamma_0 = 0$ and with estimated $\hat{\gamma}_0$ (by Frisch-Waugh-Lovell on $M_N \bar{r}$). Using the sample plug-in influence series (noting $\hat{\Sigma}_v = \frac{1}{T}\hat{V}\hat{V}' = I_K$):
$$\hat{\psi}_t = \hat{\eta} \hat{v}_t + \hat{z}_t \left(\hat{\gamma}' \hat{\Sigma}_v^{-1} \hat{v}_t\right) \in \mathbb{R}^D, \qquad t = 1, \dots, T.$$
By Pass 1 demeaning ($\sum_t \hat{v}_t = 0$) and Pass 3 OLS orthogonality ($\sum_t \hat{z}_t \hat{v}_t' = 0$), $\frac{1}{T}\sum_{t=1}^T \hat{\psi}_t = 0$ holds identically.

1. **i.i.d. / Homoskedastic Independence Covariance (`avar_iid`):**
   With $\hat{\Sigma}_v = \frac{1}{T}\hat{V}\hat{V}'$ and $\hat{\Sigma}_z = \frac{1}{T - K - 1}\hat{Z}\hat{Z}'$ (DOF-adjusted; MLE uses $1/T$, documented explicitly via `small_sample_dof`):
   $$\hat{\Sigma}_{\lambda}^{\text{iid}} = \hat{\eta} \hat{\Sigma}_v \hat{\eta}' + \left(\hat{\gamma}' \hat{\Sigma}_v^{-1} \hat{\gamma}\right) \hat{\Sigma}_z, \qquad \widehat{\operatorname{Var}}_{\text{iid}}(\hat{\lambda}_g) = \frac{1}{T} \hat{\Sigma}_{\lambda}^{\text{iid}}.$$
   Observe the key economic implication: when $g_t$ is measured without error ($\hat{Z} = 0$), $\hat{\Sigma}_\lambda^{\text{iid}} = \hat{\eta}\hat{\Sigma}_v\hat{\eta}' = \hat{\Sigma}_g$, whereas noisy factors incur the Shanken-style penalty $(\hat{\gamma}'\hat{\Sigma}_v^{-1}\hat{\gamma})\hat{\Sigma}_z$ proportional to the latent SDF's squared Sharpe ratio.
2. **Heteroskedasticity and Autocorrelation Consistent Covariance (`avar_hac`):**
   Apply the Newey-West (1987) Bartlett-kernel HAC estimator (§1.4) directly to $\{\hat{\psi}_t\}_{t=1}^T$:
   $$\hat{\Sigma}_{\lambda}^{\text{HAC}} = \hat{\Gamma}_{\psi,0} + \sum_{j=1}^{L_{\text{lag}}} \left(1 - \frac{j}{L_{\text{lag}} + 1}\right)\left(\hat{\Gamma}_{\psi,j} + \hat{\Gamma}_{\psi,j}'\right), \qquad \widehat{\operatorname{Var}}_{\text{HAC}}(\hat{\lambda}_g) = \frac{1}{T} \hat{\Sigma}_{\lambda}^{\text{HAC}}.$$
   Standard errors for candidate factor $d$: $\text{SE}_d = \sqrt{(\widehat{\operatorname{Var}}(\hat{\lambda}_g))_{d,d}}$, $t_d = \hat{\lambda}_{g,d} / \text{SE}_d$, two-sided $p_d = 2(1 - \Phi(|t_d|))$.

### 4.4 Weak-Factor Diagnostics and $K$-Sensitivity Grid

If candidate factor $d$ is weakly spanned by the extracted latent factors ($\eta_d \approx 0$), Pass 3 suffers weak identification (Giglio, Xiu & Zhang 2025). For each candidate factor $d$:
- **Spanning $R^2$:**
  $$R^2_{g,d} = 1 - \frac{\sum_{t=1}^T \hat{z}_{d,t}^2}{\sum_{t=1}^T \bar{g}_{d,t}^2} \in [0, 1].$$
- **Weak-Factor $F$-test ($H_0: \eta_d = 0$):**
  $$F_d = \frac{R^2_{g,d} / K}{(1 - R^2_{g,d}) / (T - K - 1)} \sim F(K, T - K - 1), \qquad W_d = K F_d \approx \chi^2_K.$$
  Flag `is_weak_warning = true` if $R^2_{g,d} < \tau_{\text{weak}}$ (default $0.05$) or $p_{\text{weak},d} > 0.05$.
- **$K$-Sensitivity Grid (`three_pass_sensitivity_grid`):** Re-evaluate $\hat{\lambda}_g(k)$ and $R^2_g(k)$ over $k = 1, \dots, K_{\max}$ to verify stabilization once $k \ge p_{\text{true}}$.

### 4.5 Edge Cases and Complexity

- **Edge Cases:** Require $1 \le K < \min(N - \mathbf{1}_{\gamma_0}, T - 1)$; reject zero-variance candidate factors ($\|\bar{G}_d\|_2 = 0$); reject degenerate collinear $\tilde{\beta}$ when `include_zero_beta = true` (e.g., if $\iota_N \in \operatorname{col}(\hat{\beta})$).
- **Complexity:** Dominated by Pass 1 PCA: $O(NT\min(N,T) + \min(N,T)^3)$. Pass 2 costs $O(N K^2 + K^3)$; Pass 3 costs $O(D K T)$; HAC costs $O(L_{\text{lag}} D^2 T)$.

---

## 5. Harvey, Liu & Zhu (2016, RFS) Factor Zoo Multiple Testing

### 5.1 Setup and Raw $p$-Values

Consider $M$ tested candidate factors (or strategies) with test statistics $t_1, \dots, t_M \in \mathbb{R}$. To model the unobserved "file drawer" of unpublished tests (Harvey, Liu & Zhu 2016, Section 2), allow effective test count $M_{\text{eff}} \ge M$ (default $M_{\text{eff}} = M$).

For each factor $i \in \{1, \dots, M\}$, compute the raw $p$-value under either `StandardNormal` or `StudentT { df: \nu_i }`:
$$p_i = \begin{cases} 2\left(1 - \Phi(|t_i|)\right) = \operatorname{erfc}\!\left(\frac{|t_i|}{\sqrt{2}}\right) & \text{Normal, two-sided}, \\ I_{\frac{\nu_i}{\nu_i + t_i^2}}\!\left(\frac{\nu_i}{2}, \frac{1}{2}\right) & \text{Student-}t_{\nu_i}\text{, two-sided}. \end{cases}$$
(For one-sided upper-tail tests, $p_i = 1 - F(t_i)$.)

Sort hypotheses by ascending raw $p$-value (breaking exact ties by descending $|t_i|$, then original index for strict determinism):
$$p_{(1)} \le p_{(2)} \le \dots \le p_{(M)}, \qquad \text{rank } i \in \{1, \dots, M\}.$$

### 5.2 Exact Multiple-Testing Procedures and Adjusted $p$-Values

Let $\alpha \in (0, 1)$ denote the nominal significance / FWER / FDR target (typically $0.05$ or $0.01$), and let $M_{\text{eff}} \ge M$.

1. **Bonferroni (FWER control under arbitrary dependence):**
   - Step cutoff: $\alpha^{\text{Bonf}} = \frac{\alpha}{M_{\text{eff}}}$.
   - Adjusted $p$-value:
     $$p^{\text{Bonf}}_{(i)} = \min\!\left(1,\; M_{\text{eff}} \cdot p_{(i)}\right).$$
   - Reject $H_{0,(i)}$ iff $p^{\text{Bonf}}_{(i)} \le \alpha$.

2. **Holm (1979) Step-Down (FWER control under arbitrary dependence, uniformly more powerful than Bonferroni):**
   - Sequential cutoffs: $\alpha^{\text{Holm}}_i = \frac{\alpha}{M_{\text{eff}} - i + 1}$ for $i = 1, \dots, M$.
   - Monotonic adjusted $p$-values (forward cumulative maximum):
     $$p^{\text{Holm}}_{(i)} = \min\!\left(1,\; \max_{1 \le j \le i} \left[(M_{\text{eff}} - j + 1) \cdot p_{(j)}\right]\right).$$
   - Reject $H_{0,(i)}$ iff $p^{\text{Holm}}_{(i)} \le \alpha$ (equivalently $i \le k^*$ where $k^*$ is the largest index such that $p_{(j)} \le \alpha / (M_{\text{eff}} - j + 1)$ for all $j \le k^*$).

3. **Benjamini & Hochberg (1995, JRSS-B) Step-Up (FDR control under independence or PRDS):**
   - Sequential cutoffs: $\alpha^{\text{BH}}_i = \frac{i}{M_{\text{eff}}} \alpha$.
   - Monotonic adjusted $p$-values (backward cumulative minimum):
     $$p^{\text{BH}}_{(i)} = \min\!\left(1,\; \min_{i \le j \le M} \left[\frac{M_{\text{eff}}}{j} \cdot p_{(j)}\right]\right).$$
   - Reject $H_{0,(i)}$ iff $p^{\text{BH}}_{(i)} \le \alpha$ (equivalently $i \le k^* = \max\{j : p_{(j)} \le \frac{j}{M_{\text{eff}}}\alpha\}$).

4. **Benjamini, Hochberg & Yekutieli (BHY, 2001, AoS) Step-Up (FDR control under arbitrary correlation — HLZ 2016 baseline):**
   - Harmonic dependence constant (computed in reverse from $M_{\text{eff}}$ down to $1$ with Neumaier summation):
     $$c(M_{\text{eff}}) = \sum_{j=1}^{M_{\text{eff}}} \frac{1}{j}.$$
   - Sequential cutoffs: $\alpha^{\text{BHY}}_i = \frac{i}{M_{\text{eff}} \cdot c(M_{\text{eff}})} \alpha$.
   - Monotonic adjusted $p$-values (backward cumulative minimum):
     $$p^{\text{BHY}}_{(i)} = \min\!\left(1,\; \min_{i \le j \le M} \left[\frac{M_{\text{eff}} \cdot c(M_{\text{eff}})}{j} \cdot p_{(j)}\right]\right).$$
   - Reject $H_{0,(i)}$ iff $p^{\text{BHY}}_{(i)} \le \alpha$.

**Universal Ordering Invariant:** For every hypothesis $i \in \{1, \dots, M\}$, the adjusted $p$-values satisfy:
$$p_{(i)} \le p^{\text{BH}}_{(i)} \le p^{\text{BHY}}_{(i)}, \qquad p_{(i)} \le p^{\text{Holm}}_{(i)} \le p^{\text{Bonf}}_{(i)}.$$
And each adjusted vector is non-decreasing in rank: $p^{\text{method}}_{(1)} \le p^{\text{method}}_{(2)} \le \dots \le p^{\text{method}}_{(M)} \le 1$.

### 5.3 Implied $t$-Statistic Hurdles and Haircut Sharpe Ratios

For two-sided tests with inverse CDF $Q(u) = F^{-1}(u)$ (`Normal` or `StudentT`):
- **Bonferroni $t$-hurdle:** $t^*_{\text{Bonf}}(M, \alpha) = Q\!\left(1 - \frac{\alpha}{2 M}\right)$.
- **Holm weakest-rank $t$-hurdle (rank $M$):** $Q(1 - \alpha/2)$; strongest-rank (rank $1$) equals $t^*_{\text{Bonf}}$.
- **BHY rank-$i$ $t$-hurdle:**
  $$t^*_{\text{BHY}}(i; M, \alpha) = Q\!\left(1 - \frac{i \cdot \alpha}{2 M c(M)}\right).$$
  We report rank-1 ($i=1$), median-rank ($i = \lceil M/2 \rceil$), and last-rank ($i = M$) BHY hurdles, plus the **HLZ empirical implied $t$-hurdle** defined as the smallest $|t_{(i)}|$ among BHY-rejected factors (or $t^*_{\text{BHY}}(1; M, \alpha)$ when zero factors pass).

**Harvey & Liu (2015) / HLZ Haircut Sharpe Ratio:**
Given an annualized sample Sharpe ratio $\widehat{\text{SR}} > 0$ estimated over $T_{\text{yr}}$ years (with implied $t$-statistic $t = \widehat{\text{SR}} \sqrt{T_{\text{yr}}}$ and raw two-sided $p = 2(1 - \Phi(t))$), for each adjustment method producing $p_{\text{adj}} \in (0, 1]$:
$$t_{\text{adj}} = \begin{cases} \Phi^{-1}\!\left(1 - \frac{p_{\text{adj}}}{2}\right) & p_{\text{adj}} < 1, \\ 0 & p_{\text{adj}} \ge 1, \end{cases} \qquad \widehat{\text{SR}}_{\text{haircut}} = \frac{t_{\text{adj}}}{\sqrt{T_{\text{yr}}}}, \qquad \text{Haircut \%} = 1 - \frac{\widehat{\text{SR}}_{\text{haircut}}}{\widehat{\text{SR}}}.$$

### 5.4 Edge Cases and Complexity

- **Edge Cases:** Reject $M = 0$, $\alpha \notin (0, 1)$, $M_{\text{eff}} < M$, non-finite $t_i$, or $\nu_i \le 0$. For $M = M_{\text{eff}} = 1$, $c(1) = 1$ and all four methods yield identical $p_{\text{adj}} = p_{\text{raw}}$. For extreme $|t_i| > 37$ where $\operatorname{erfc}(|t_i|/\sqrt{2})$ underflows below $10^{-300}$, preserve ordering by $|t_i|$ and cleanly saturate $p_{\text{raw}} \to 0.0$ without `NaN`.
- **Complexity:** $O(M \log M)$ sorting + $O(M)$ single-pass forward/backward sweeps + $O(M_{\text{eff}})$ reverse harmonic sum (or Euler-Maclaurin asymptotic expansion for $M_{\text{eff}} > 10^7$: $c(M) = \ln M + \gamma_E + \frac{1}{2M} - \frac{1}{12M^2} + \frac{1}{120M^4}$, accurate to $< 10^{-15}$).

---

## 6. Barillas & Shanken (2017, RFS) Squared Sharpe Alpha Test & GRS Spanning Test

### 6.1 Maximum Squared Sharpe Ratio and Covariance Scaling Conventions

Let $F \in \mathbb{R}^{K \times T}$ denote excess returns of $K$ tradable factors over $T$ periods, with sample mean $\bar{f} = \frac{1}{T}\sum_{t=1}^T f_t \in \mathbb{R}^K$ and **MLE sample covariance matrix**:
$$\hat{\Sigma}_f = \frac{1}{T} \sum_{t=1}^T (f_t - \bar{f})(f_t - \bar{f})' \in \mathbb{R}^{K \times K}.$$
(The unbiased sample covariance is $S_f = \frac{T}{T-1}\hat{\Sigma}_f$.)

1. **Sample Maximum Squared Sharpe Ratio (MLE convention, GRS 1989 & Barillas-Shanken 2017):**
   $$\widehat{\operatorname{Sh}}^2(F) = \bar{f}' \hat{\Sigma}_f^{-1} \bar{f}, \qquad \widehat{\operatorname{Sh}}(F) = \sqrt{\widehat{\operatorname{Sh}}^2(F)}, \qquad \widehat{\operatorname{Sh}}_{\text{ann}}(F) = \sqrt{A} \cdot \widehat{\operatorname{Sh}}(F),$$
   where $A$ is the annualization factor ($A = 12$ for monthly returns, $A = 252$ for daily). The mean-variance tangency portfolio weights (normalized to $\iota_K' w^* = 1$ when $\iota_K' \hat{\Sigma}_f^{-1} \bar{f} \neq 0$, otherwise raw $\hat{\Sigma}_f^{-1}\bar{f}$) are $w^* \propto \hat{\Sigma}_f^{-1} \bar{f}$.
2. **Exact Small-Sample Unbiased Squared Sharpe Ratio (Barillas, Kan, Robotti & Shanken 2020, JFQA):**
   Under Gaussian i.i.d. factor returns ($T > K + 2$), since $T \hat{\Sigma}_f \sim W_K(T-1, \Sigma_f)$ independently of $\bar{f} \sim \mathcal{N}(\mu, \Sigma_f/T)$ and $\mathbb{E}[(T \hat{\Sigma}_f)^{-1}] = \frac{1}{T-K-2}\Sigma_f^{-1}$:
   $$\mathbb{E}\!\left[\widehat{\operatorname{Sh}}^2(F)\right] = \frac{T}{T - K - 2}\left(\operatorname{Sh}^2(F) + \frac{K}{T}\right) \implies \widehat{\operatorname{Sh}}^2_{\text{unbiased}}(F) = \frac{T - K - 2}{T} \widehat{\operatorname{Sh}}^2(F) - \frac{K}{T}.$$
   (Equivalently in terms of $\widehat{\operatorname{Sh}}^2_S = \bar{f}' S_f^{-1} \bar{f} = \frac{T-1}{T}\widehat{\operatorname{Sh}}^2(F)$: $\widehat{\operatorname{Sh}}^2_{\text{unbiased}} = \frac{T-K-2}{T-1}\widehat{\operatorname{Sh}}^2_S - \frac{K}{T}$.)

### 6.2 Nested Model Comparison: Spanning Identity & Exact GRS $F$-Test

To test whether a nested benchmark model $F_1 \in \mathbb{R}^{K_1 \times T}$ spans an additional set of excluded factors (or test assets) $F_2 \in \mathbb{R}^{K_2 \times T}$, estimate the multivariate OLS spanning regression:
$$f_{2,t} = \alpha + B f_{1,t} + \varepsilon_t, \qquad t = 1, \dots, T,$$
obtaining $\hat{\alpha} \in \mathbb{R}^{K_2}$, $\hat{B} \in \mathbb{R}^{K_2 \times K_1}$, residuals $\hat{\varepsilon}_t = f_{2,t} - \hat{\alpha} - \hat{B} f_{1,t}$, and MLE residual covariance $\hat{\Sigma}_\varepsilon = \frac{1}{T}\sum_{t=1}^T \hat{\varepsilon}_t \hat{\varepsilon}_t'$.

**Barillas & Shanken (2017, RFS, eq. 2) / Jobson-Korkie Exact Algebraic Identity:**
By block Schur-complement inversion of the joint covariance matrix of $F_{12} = [F_1', F_2']'$, the gain in maximum squared Sharpe ratio from adding $F_2$ to $F_1$ equals the Mahalanobis squared alpha:
$$\Delta \widehat{\operatorname{Sh}}^2 = \widehat{\operatorname{Sh}}^2(F_1, F_2) - \widehat{\operatorname{Sh}}^2(F_1) \equiv \hat{\alpha}' \hat{\Sigma}_\varepsilon^{-1} \hat{\alpha} \ge 0.$$
Notice this identity is **algebraically exact** in finite samples (verified to $< 10^{-13}$ in unit tests!).

**Exact Finite-Sample GRS / Barillas-Shanken $F$-Test ($H_0: \alpha = 0 \iff \Delta \operatorname{Sh}^2 = 0$):**
Under i.i.d. multivariate normality and $T > K_1 + K_2$, since $T \hat{\Sigma}_\varepsilon \sim W_{K_2}(T - K_1 - 1, \Sigma_\varepsilon)$ and $\hat{\alpha} \mid F_1 \sim \mathcal{N}\!\left(0, \frac{1 + \widehat{\operatorname{Sh}}^2(F_1)}{T}\Sigma_\varepsilon\right)$:
$$F_{\text{GRS}} = \frac{T - K_1 - K_2}{K_2} \cdot \frac{\hat{\alpha}' \hat{\Sigma}_\varepsilon^{-1} \hat{\alpha}}{1 + \widehat{\operatorname{Sh}}^2(F_1)} = \frac{T - K_1 - K_2}{K_2} \cdot \frac{\widehat{\operatorname{Sh}}^2(F_1, F_2) - \widehat{\operatorname{Sh}}^2(F_1)}{1 + \widehat{\operatorname{Sh}}^2(F_1)} \sim F(K_2, T - K_1 - K_2).$$
Asymptotic Wald $\chi^2$ counterpart:
$$W_{\chi^2} = T \cdot \frac{\widehat{\operatorname{Sh}}^2(F_1, F_2) - \widehat{\operatorname{Sh}}^2(F_1)}{1 + \widehat{\operatorname{Sh}}^2(F_1)} \xrightarrow{d} \chi^2_{K_2}.$$
Individual spanning alpha OLS standard errors use the exact DOF-adjusted residual variance $s_{\varepsilon,j}^2 = \frac{1}{T - K_1 - 1}\sum_{t=1}^T \hat{\varepsilon}_{j,t}^2$:
$$\text{SE}(\hat{\alpha}_j) = \sqrt{s_{\varepsilon,j}^2 \cdot \frac{1 + \widehat{\operatorname{Sh}}^2(F_1)}{T}}, \qquad t(\hat{\alpha}_j) = \frac{\hat{\alpha}_j}{\text{SE}(\hat{\alpha}_j)} \sim t_{T - K_1 - 1}.$$
(For $K_2 = 1$, $F_{\text{GRS}} \equiv t(\hat{\alpha}_1)^2$ identically!)

### 6.3 Non-Nested Model Comparison (Barillas, Kan, Robotti & Shanken 2020, JFQA)

Consider two non-nested traded factor models $A$ ($F_A \in \mathbb{R}^{K_A \times T}$) and $B$ ($F_B \in \mathbb{R}^{K_B \times T}$) with union $U = F_A \cup F_B$. We test $H_0: \Delta_{AB} = \operatorname{Sh}^2(F_A) - \operatorname{Sh}^2(F_B) = 0$.

1. **Nested-in-Union Spanning Diagnostics (Barillas & Shanken 2017):**
   Run both spanning tests $A \subset U$ ($F_{A \text{ vs } U}$) and $B \subset U$ ($F_{B \text{ vs } U}$). Model $A$ dominates if $A$ spans $B$ (fail to reject $A \subset U$) while $B$ fails to span $A$ (reject $B \subset U$).
2. **Direct Asymptotic Difference Test ($\hat{\Delta}_{AB} = \widehat{\operatorname{Sh}}^2(F_A) - \widehat{\operatorname{Sh}}^2(F_B)$):**
   For any model $m \in \{A, B\}$, differentiate $\theta_m = \mu_m' \Sigma_m^{-1} \mu_m$ via the delta method:
   $$d\theta_m = 2 \mu_m' \Sigma_m^{-1} d\mu_m - \mu_m' \Sigma_m^{-1} (d\Sigma_m) \Sigma_m^{-1} \mu_m = \frac{1}{T} \sum_{t=1}^T \left(2 u_{m,t} - u_{m,t}^2 + \theta_m\right),$$
   where $u_{m,t} = (f_{m,t} - \bar{f}_m)' \hat{\Sigma}_m^{-1} \bar{f}_m$ satisfies $\frac{1}{T}\sum_t u_{m,t} = 0$ and $\frac{1}{T}\sum_t u_{m,t}^2 = \widehat{\operatorname{Sh}}^2(F_m)$.
   Define the zero-mean pairwise influence series:
   $$\hat{d}_t = \left(2 \hat{u}_{A,t} - \hat{u}_{A,t}^2 + \widehat{\operatorname{Sh}}^2_A\right) - \left(2 \hat{u}_{B,t} - \hat{u}_{B,t}^2 + \widehat{\operatorname{Sh}}^2_B\right), \qquad t = 1, \dots, T.$$
   When models $A$ and $B$ are strictly non-nested and non-identical ($v_d = \operatorname{Var}(d_t) > 0$):
   $$\sqrt{T}\left(\hat{\Delta}_{AB} - \Delta_{AB}\right) \xrightarrow{d} \mathcal{N}(0, v_d),$$
   where $\hat{v}_{d,\text{iid}} = \frac{1}{T}\sum_{t=1}^T \hat{d}_t^2$ (robust to non-normality under i.i.d.) and $\hat{v}_{d,\text{HAC}}$ applies Newey-West (§1.4) to $\{\hat{d}_t\}$.
   $$z_{\text{iid}} = \frac{\sqrt{T}\,\hat{\Delta}_{AB}}{\sqrt{\hat{v}_{d,\text{iid}}}}, \qquad z_{\text{HAC}} = \frac{\sqrt{T}\,\hat{\Delta}_{AB}}{\sqrt{\hat{v}_{d,\text{HAC}}}}, \qquad p = 2\left(1 - \Phi(|z|)\right).$$
   If $\hat{v}_{d,\text{iid}} \le 10^{-14}$ (degenerate identical/collinear SDFs), return a diagnostic flag and rely on the exact GRS spanning tests.

### 6.4 Edge Cases and Complexity

- **Edge Cases:** Require $T > K_1 + K_2$ for GRS $F$-test (`FactorError::InsufficientObservations`); require $T > K + 2$ for unbiased $\widehat{\operatorname{Sh}}^2_{\text{unbiased}}$; reject singular/collinear factor covariance matrices $\hat{\Sigma}_f$ or $\hat{\Sigma}_\varepsilon$ (`FactorError::NotPositiveDefinite` / `SingularMatrix`); handle $K_1 = 0$ cleanly (testing $\mu_{F_2} = 0$ via Hotelling's $T^2$ where $\widehat{\operatorname{Sh}}^2(\emptyset) = 0$).
- **Complexity:** $O(T(K_1 + K_2)^2 + (K_1 + K_2)^3)$ per test—microseconds for typical $K \le 20, T = 360$.

---

## 7. Benchmark Dataset DGP Specification & Parity Contract

To eliminate any synthetic/placeholder numbers and provide deterministic, reproducible cross-language parity testing (Rust vs NumPy/SciPy/statsmodels reference):

### 7.1 Benchmark Dimensions

| Dataset | $N$ (Stocks) | $T$ (Months) | $L$ (Characteristics) | $K$ (True Latent Factors) | Purpose |
|---|---:|---:|---:|---:|---|
| **Full Benchmark** | 500 | 360 | 10 | 5 | Performance, scaling, and multi-core throughput |
| **Parity Dataset** | 100 | 120 | 10 | 5 | Exact $\le 10^{-8}$ numerical parity against Python/SciPy reference |

### 7.2 Synthetic Equity Panel Data Generating Process (DGP)

1. **Characteristics ($Z_t \in \mathbb{R}^{N \times L}$):**
   - Column 0 is constant $1$ (or optional intercept) when configured; columns $1, \dots, L-1$ follow stationary persistent AR(1) processes per stock:
     $$c_{i,\ell,t} = \phi_\ell c_{i,\ell,t-1} + \sqrt{1 - \phi_\ell^2}\, \eta_{i,\ell,t}, \qquad \phi_\ell \in [0.85, 0.98], \; \eta_{i,\ell,t} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1),$$
     cross-sectionally standardized (zero mean, unit variance, or uniform cross-sectional rank in $[-0.5, 0.5]$) at each month $t$.
2. **True Characteristic-to-Loading Mapping ($\Gamma_\beta \in \mathbb{R}^{L \times K}$):**
   Constructed with orthonormal columns ($\Gamma_\beta'\Gamma_\beta = I_K$) and controlled alpha vector $\Gamma_\alpha \in \mathbb{R}^L$ ($\Gamma_\alpha = 0$ under exact pricing null; nonzero orthogonal $\Gamma_\alpha \perp \Gamma_\beta$ for power / alpha-test benchmarks).
3. **True Latent Factors ($F \in \mathbb{R}^{K \times T}$):**
   $$f_t = \lambda_{\text{true}} + v_t, \qquad v_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \Sigma_v),$$
   with distinct monthly factor risk premia $\lambda_{\text{true}} \in \mathbb{R}^K$ (e.g., annualized Sharpe ratios in $[0.3, 0.9]$) and strictly separated factor variances $\operatorname{diag}(\Sigma_v)$ so eigenvalues are well-separated (no ambiguous degenerate subspace rotation!).
4. **Excess Returns ($R \in \mathbb{R}^{N \times T}$):**
   $$r_{i,t} = z_{i,t}' \Gamma_\alpha + z_{i,t}' \Gamma_\beta f_t + \varepsilon_{i,t}, \qquad \varepsilon_{i,t} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\varepsilon,i}^2),$$
   with heterogeneous idiosyncratic volatilities $\sigma_{\varepsilon,i} \in [0.04, 0.10]$ (monthly), yielding realistic individual-stock $R^2 \in [15\%, 35\%]$.
5. **Giglio-Xiu Observable Candidate Factors ($G \in \mathbb{R}^{D \times T}$):**
   Generated as $g_t = \mu_g + \eta_{\text{true}} v_t + z_t$ where $z_t \sim \mathcal{N}(0, \Sigma_z)$ includes strong factors ($R^2_g \approx 0.70$), noisy factors ($R^2_g \approx 0.25$), and a pure-noise weak factor ($\eta_d = 0$, $R^2_g \approx 0$), with exact ground-truth risk premia $\lambda_{g,\text{true}} = \eta_{\text{true}} \lambda_{\text{true}}$.
6. **Harvey-Liu-Zhu Factor Zoo ($M = 315$ or $M = 200$):**
   Mix of true priced factors ($15\%$ signal) and pure null data-mined factors ($85\%$ noise, cross-sectionally correlated) producing exact $t$-statistics for Bonferroni/Holm/BH/BHY parity validation.

### 7.3 Parity Tolerance Matrix

| Quantity | Estimator | Tolerance Target |
|---|---|---|
| Top-$K$ eigenvalues $\hat{\mu}_1, \dots, \hat{\mu}_K$ | Connor-Korajczyk PCA | $\le 10^{-8}$ (abs/rel) |
| Bai-Ng $IC_{p1}, IC_{p2}, IC_{p3}$ & panel $R^2$ | Connor-Korajczyk PCA | $\le 10^{-8}$ |
| Subspace projection $\|\hat{\Gamma}_\beta \hat{\Gamma}_\beta' - \hat{\Gamma}_{\beta,\text{ref}} \hat{\Gamma}_{\beta,\text{ref}}'\|_F$ | Kelly-Pruitt-Su IPCA | $\le 10^{-8}$ |
| Total $R^2$ and Predictive $R^2$ (asset & managed) | Kelly-Pruitt-Su IPCA | $\le 10^{-8}$ |
| 3-Pass risk premia $\hat{\lambda}_g$, $\text{SE}_{\text{iid}}$, $\text{SE}_{\text{HAC}}$, $R^2_g$ | Giglio-Xiu 3-Pass | $\le 10^{-8}$ |
| Raw $p$-values, Bonferroni/Holm/BH/BHY adjusted $p$-values, $t$-hurdles | Harvey-Liu-Zhu | $\le 10^{-8}$ |
| $\widehat{\operatorname{Sh}}^2$, $\widehat{\operatorname{Sh}}^2_{\text{unbiased}}$, GRS $F$-stat & $p$-value, non-nested $z$ | Barillas-Shanken | $\le 10^{-8}$ |

---

## 8. Academic References

1. **Ahn, S. C., & Horenstein, A. R. (2013).** Eigenvalue ratio test for the number of factors. *Econometrica*, 81(3), 1203–1227.
2. **Bai, J. (2003).** Inferential theory for factor models of large dimensions. *Econometrica*, 71(1), 135–171.
3. **Bai, J., & Ng, S. (2002).** Determining the number of factors in approximate factor models. *Econometrica*, 70(1), 191–221.
4. **Barillas, F., & Shanken, J. (2017).** Which alpha? *The Review of Financial Studies*, 30(4), 1316–1338. *(Also: Barillas, F., & Shanken, J. (2018). Comparing asset pricing models. The Journal of Finance, 73(2), 715–754.)*
5. **Barillas, F., Kan, R., Robotti, C., & Shanken, J. (2020).** Model comparison with Sharpe ratios. *Journal of Financial and Quantitative Analysis*, 55(6), 1840–1874.
6. **Benjamini, Y., & Hochberg, Y. (1995).** Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
7. **Benjamini, Y., & Yekutieli, D. (2001).** The control of the false discovery rate in multiple testing under dependency. *The Annals of Statistics*, 29(4), 1165–1188.
8. **Blackman, D., & Vigna, S. (2021).** Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4), Article 36.
9. **Chamberlain, G., & Rothschild, M. (1983).** Arbitrage, factor structure, and mean-variance analysis on large asset markets. *Econometrica*, 51(5), 1281–1304.
10. **Connor, G., & Korajczyk, R. A. (1986).** Performance measurement with the arbitrage pricing theory: A new framework for analysis. *Journal of Financial Economics*, 15(3), 373–394.
11. **Connor, G., & Korajczyk, R. A. (1987).** Estimating pervasive economic factors with missing observations. Working Paper, Northwestern University.
12. **Gibbons, M. R., Ross, S. A., & Shanken, J. (1989).** A test of the efficiency of a given portfolio. *Econometrica*, 57(5), 1121–1152.
13. **Giglio, S., & Xiu, D. (2021).** Asset pricing with omitted factors. *Journal of Political Economy*, 129(7), 1947–1990.
14. **Giglio, S., Xiu, D., & Zhang, D. (2025).** Test assets and weak factors. *The Journal of Finance*, 80(1), 259–319.
15. **Golub, G. H., & Van Loan, C. F. (2013).** *Matrix Computations* (4th ed.). Johns Hopkins University Press.
16. **Harvey, C. R., & Liu, Y. (2015).** Backtesting. *The Journal of Portfolio Management*, 42(1), 13–28.
17. **Harvey, C. R., Liu, Y., & Zhu, H. (2016).** ... and the cross-section of expected returns. *The Review of Financial Studies*, 29(1), 5–68.
18. **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
19. **Kelly, B. T., Pruitt, S., & Su, Y. (2019).** Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics*, 134(3), 501–524.
20. **Neumaier, A. (1974).** Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. *Zeitschrift für Angewandte Mathematik und Mechanik*, 54(1), 39–51.
21. **Newey, W. K., & West, K. D. (1987).** A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
22. **Newey, W. K., & West, K. D. (1994).** Automatic lag selection in covariance matrix estimation. *The Review of Economic Studies*, 61(4), 631–653.
23. **Stock, J. H., & Watson, M. W. (2002).** Forecasting using principal components from a large number of predictors. *Journal of the American Statistical Association*, 97(460), 1167–1179.
24. **Welford, B. P. (1962).** Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420.
25. **Wu, K., & Simon, H. (2000).** Thick-restart Lanczos method for large symmetric eigenvalue problems. *SIAM Journal on Matrix Analysis and Applications*, 22(2), 602–616.
