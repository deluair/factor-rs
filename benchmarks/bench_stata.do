*! Independent StataNow 19.5 SE Reference Oracle & Benchmark for factor-rs (Stage 5b)
*!
*! Uses ONLY built-in StataNow 19.5 SE commands (import delimited, sort, regress,
*! newey, pcamat, tsset, timer, file) and compiled Mata (zero SSC packages).
*!
*! Implements the exact mathematical specifications in docs/MATH_SPEC.md and
*! benchmarks/bench_python.py:
*!   1. Connor-Korajczyk (1986) Asymptotic PCA + Bai-Ng (2002) & Ahn-Horenstein (2013)
*!   2. Kelly-Pruitt-Su (2019) Instrumented PCA (IPCA) via managed-portfolio ALS
*!      (restricted & unrestricted, canonical normalization)
*!   3. Giglio-Xiu (2021) 3-Pass omitted-factor-robust risk premia estimator + HAC SEs
*!   4. Harvey-Liu-Zhu (2016) Bonferroni / Holm / BH / BHY multiple testing & t-hurdles
*!   5. Barillas-Shanken (2017) squared Sharpe, GRS spanning, HAC spanning & BKRS (2020)
*!
*! Evaluates parity.csv (+ parity_factors.csv), scale.csv (+ scale_factors.csv),
*! parity_zoo.csv, scale_zoo.csv, and real_acm_term_premia.csv.
*! Writes clean valid JSON to benchmarks/stata_results.json via Stata `file open`/`file write`.

version 19.5
clear all
set more off
set seed 42
set type double
timer clear

timer on 99

* ---------------------------------------------------------------------------
* Resolve Paths (supports running from repo root or benchmarks/ directory)
* ---------------------------------------------------------------------------
local _data_dir "benchmarks/data"
local _out_json "benchmarks/stata_results.json"
capture confirm file "`_data_dir'/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local _data_dir "data"
        local _out_json "stata_results.json"
    }
    else {
        display as error "ERROR: Cannot find benchmarks/data/parity.csv"
        exit 601
    }
}
confirm file "`_data_dir'/parity_factors.csv"
confirm file "`_data_dir'/scale.csv"
confirm file "`_data_dir'/scale_factors.csv"
confirm file "`_data_dir'/parity_zoo.csv"
confirm file "`_data_dir'/scale_zoo.csv"
confirm file "`_data_dir'/real_acm_term_premia.csv"

* ---------------------------------------------------------------------------
* Compiled Mata Library: JSON Buffer, Numerical Helpers, and All 5 Estimators
* ---------------------------------------------------------------------------
quietly {
mata:
mata clear
mata set matastrict on

struct JsonBuf {
    string colvector lines
    real scalar n
    real scalar cap
}

struct PanelData {
    real matrix returns      // N x T
    real matrix z_by_t       // (T * N) x L, sorted by (period, asset_id)
    real scalar n_assets
    real scalar n_periods
    real scalar n_chars
    string colvector asset_ids
    string colvector char_names
}

struct WideMatData {
    real matrix mat          // R x C
    string colvector row_ids
    string colvector col_ids
}

struct InfoCritRes {
    real scalar k_max
    real scalar k_opt_ic1
    real scalar k_opt_ic2
    real scalar k_opt_ic3
    real scalar k_opt_er
    real scalar k_opt_gr
    real colvector mse_by_k
    real colvector ic_p1
    real colvector ic_p2
    real colvector ic_p3
    real colvector pc_p1
    real colvector pc_p2
    real colvector pc_p3
    real colvector er_ratio
    real colvector gr_ratio
}

struct PcaRes {
    real scalar n_assets
    real scalar n_periods
    real scalar k
    string scalar dual_form
    real colvector eigenvalues
    real colvector evr
    real colvector cvr
    real scalar total_r2
    real scalar sigma_sq_hat
    real matrix loadings     // N x K
    real matrix factors      // K x T
    real colvector asset_r2  // N x 1
    real scalar has_ic
    struct InfoCritRes scalar ic
}

struct ManagedRes {
    real matrix x_t          // T x L
    real matrix w_flat       // T x (L*L)
    real rowvector n_counts  // 1 x T
    real scalar total_ss
}

struct IpcaRes {
    real scalar converged
    real scalar iterations
    real scalar final_diff
    real scalar total_r2
    real scalar predictive_r2
    real scalar managed_total_r2
    real scalar managed_predictive_r2
    real colvector factor_means
    real scalar initial_objective
    real scalar final_objective
    real matrix gamma_beta   // L x K
    real scalar has_alpha
    real colvector gamma_alpha // L x 1
    real matrix factor_cov   // K x K
    real matrix factors      // K x T
}

struct PremiaRes {
    real colvector mean
    real colvector se_iid
    real colvector se_hac
    real colvector t_stat_iid
    real colvector t_stat_hac
    real colvector p_value_iid
    real colvector p_value_hac
}

struct SharpeRes {
    real scalar k_factors
    real scalar t_obs
    real scalar sh2_sample
    real scalar has_unbiased
    real scalar sh2_unbiased
    real scalar sharpe_sample
    real scalar sharpe_annualized
    real colvector tangency_weights
    real colvector mean_returns
    real matrix cov_mle
    real scalar has_spanning
    real scalar k1
    real scalar k2
    real scalar sh2_benchmark
    real scalar sh2_combined
    real scalar delta_sh2
    real scalar grs_f_stat
    real scalar df1
    real scalar df2
    real scalar grs_p_value
    real scalar wald_chi2_stat
    real scalar wald_chi2_pvalue
    real colvector alphas
    real colvector alpha_se_ols
    real colvector alpha_t_ols
    real matrix betas        // k2 x k1
    real colvector alpha_se_hac
    real colvector alpha_t_hac
    real colvector alpha_p_hac
    real scalar wald_hac_stat
    real scalar wald_hac_pvalue
    real scalar sh2_a
    real scalar sh2_b
    real scalar diff_sh2
    real scalar se_diff_iid
    real scalar se_diff_hac
    real scalar z_stat_iid
    real scalar z_stat_hac
    real scalar p_value_iid
    real scalar p_value_hac
    real scalar is_degenerate_nested
}

struct HlzRes {
    real scalar m_effective
    real scalar alpha
    real scalar c_m
    real scalar n_rejected_raw
    real scalar n_rejected_bonferroni
    real scalar n_rejected_holm
    real scalar n_rejected_bh
    real scalar n_rejected_bhy
    real scalar single_test_t_hurdle
    real scalar bonferroni_p_cutoff
    real scalar bonferroni_t_hurdle
    real scalar holm_min_t_hurdle
    real scalar bh_first_t_hurdle
    real scalar bhy_first_t_hurdle
    real scalar bhy_median_t_hurdle
    real scalar bhy_last_t_hurdle
    real scalar empirical_bhy_t_hurdle
    string colvector names
    real colvector rank_of
    real colvector t_stats
    real colvector raw_p
    real colvector p_bonf
    real colvector p_holm
    real colvector p_bh
    real colvector p_bhy
    real colvector rej_bonf
    real colvector rej_holm
    real colvector rej_bh
    real colvector rej_bhy
}

struct ThreePassRes {
    real scalar n_factors
    real colvector latent_risk_premia
    real scalar has_zero_beta
    real scalar zero_beta_rate
    real colvector risk_premia
    real scalar cross_sectional_r2
    real scalar pca_total_r2
    string colvector cand_names
    real colvector se_iid
    real colvector se_hac
    real colvector t_iid
    real colvector t_hac
    real colvector p_iid
    real colvector p_hac
    real matrix eta          // D x K
    real colvector r_squared
    real colvector weak_f_stat
    real colvector weak_f_pvalue
    real colvector is_weak_warning
    real colvector measurement_error_var
    real matrix cov_iid
    real matrix cov_hac
    real matrix v_hat        // K x T (saved for Stata builtin cross-check)
    real matrix beta_hat     // N x K (saved for Stata builtin cross-check)
}

struct PipelineOut {
    struct PcaRes scalar pca
    struct IpcaRes scalar ipca_r
    struct IpcaRes scalar ipca_u
    struct PremiaRes scalar premia
    struct SharpeRes scalar sharpe
    struct HlzRes scalar hlz_assets
    struct ThreePassRes scalar three_pass
    real rowvector stage_ms // 8 stages
}

// ---------------------------------------------------------------------------
// JSON Serialization Helpers (strict RFC 8259, chunked lines for Stata file write)
// ---------------------------------------------------------------------------
void jb_init(struct JsonBuf scalar jb)
{
    jb.cap = 1024
    jb.lines = J(jb.cap, 1, "")
    jb.n = 0
}

void jb_push(struct JsonBuf scalar jb, string scalar line)
{
    string colvector tmp
    if (jb.n >= jb.cap) {
        tmp = J(jb.cap * 2, 1, "")
        tmp[1..jb.n] = jb.lines[1..jb.n]
        jb.lines = tmp
        jb.cap = jb.cap * 2
    }
    jb.n = jb.n + 1
    jb.lines[jb.n] = line
}

string scalar jb_ind(real scalar level)
{
    real scalar i
    string scalar s
    s = ""
    for (i = 1; i <= level; i++) {
        s = s + "  "
    }
    return(s)
}

string scalar json_esc(string scalar s)
{
    string scalar q, b, r
    q = char(34)
    b = char(92)
    r = subinstr(s, b, b + b, .)
    r = subinstr(r, q, b + q, .)
    r = subinstr(r, char(8), b + "b", .)
    r = subinstr(r, char(12), b + "f", .)
    r = subinstr(r, char(10), b + "n", .)
    r = subinstr(r, char(13), b + "r", .)
    r = subinstr(r, char(9), b + "t", .)
    return(q + r + q)
}

string scalar json_num(real scalar x)
{
    string scalar s
    if (missing(x) | abs(x) >= 1e308) return("null")
    if (x == 0.0) return("0.0")
    s = strtrim(strofreal(x, "%25.16e"))
    if (substr(s, 1, 1) == ".") s = "0" + s
    else if (substr(s, 1, 2) == "-.") s = "-0." + substr(s, 3, .)
    return(s)
}

string scalar json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%21.0f")))
}

string scalar json_bool(real scalar b)
{
    return(b ? "true" : "false")
}

void jb_kv_raw(struct JsonBuf scalar jb, real scalar ind, string scalar k,
               string scalar v, real scalar comma)
{
    string scalar c
    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc(k) + ": " + v + c)
}

string scalar vec_inline(real colvector v)
{
    real scalar i, n
    string scalar s
    n = rows(v)
    if (n == 0) return("[]")
    s = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) s = s + ", "
        s = s + json_num(v[i])
    }
    return(s + "]")
}

void jb_kv_vec(struct JsonBuf scalar jb, real scalar ind, string scalar k,
               real colvector v, real scalar comma)
{
    real scalar n, i, chunk
    string scalar c, line, pad
    c = comma ? "," : ""
    n = rows(v)
    if (n <= 16) {
        jb_kv_raw(jb, ind, k, vec_inline(v), comma)
        return
    }
    pad = jb_ind(ind + 1)
    jb_push(jb, jb_ind(ind) + json_esc(k) + ": [")
    line = pad
    chunk = 0
    for (i = 1; i <= n; i++) {
        line = line + json_num(v[i])
        if (i < n) line = line + ", "
        chunk = chunk + 1
        if (chunk == 16 | i == n) {
            jb_push(jb, line)
            line = pad
            chunk = 0
        }
    }
    jb_push(jb, jb_ind(ind) + "]" + c)
}

void jb_kv_mat(struct JsonBuf scalar jb, real scalar ind, string scalar k,
               real matrix M, real scalar comma)
{
    real scalar nr, nc, r, c_idx, chunk
    string scalar comma_s, pad_r, pad_e, line, row_comma
    comma_s = comma ? "," : ""
    nr = rows(M)
    nc = cols(M)
    if (nr == 0) {
        jb_kv_raw(jb, ind, k, "[]", comma)
        return
    }
    jb_push(jb, jb_ind(ind) + json_esc(k) + ": [")
    pad_r = jb_ind(ind + 1)
    pad_e = jb_ind(ind + 2)
    for (r = 1; r <= nr; r++) {
        row_comma = (r < nr) ? "," : ""
        if (nc <= 16) {
            jb_push(jb, pad_r + vec_inline(M[r, .]') + row_comma)
        }
        else {
            jb_push(jb, pad_r + "[")
            line = pad_e
            chunk = 0
            for (c_idx = 1; c_idx <= nc; c_idx++) {
                line = line + json_num(M[r, c_idx])
                if (c_idx < nc) line = line + ", "
                chunk = chunk + 1
                if (chunk == 16 | c_idx == nc) {
                    jb_push(jb, line)
                    line = pad_e
                    chunk = 0
                }
            }
            jb_push(jb, pad_r + "]" + row_comma)
        }
    }
    jb_push(jb, jb_ind(ind) + "]" + comma_s)
}

// ---------------------------------------------------------------------------
// Numerical & Linear Algebra Helpers
// ---------------------------------------------------------------------------
real scalar median_col(real colvector x)
{
    real scalar n, mid
    real colvector s
    n = rows(x)
    if (n == 0) return(.)
    s = sort(x, 1)
    if (mod(n, 2) == 1) return(s[(n + 1) / 2])
    mid = n / 2
    return(0.5 * (s[mid] + s[mid + 1]))
}

real scalar argmin_idx(real colvector v)
{
    real scalar i, n, best_i, best_v
    n = rows(v)
    best_i = 1
    best_v = v[1]
    for (i = 2; i <= n; i++) {
        if (v[i] < best_v) {
            best_v = v[i]
            best_i = i
        }
    }
    return(best_i)
}

real scalar argmax_idx(real colvector v)
{
    real scalar i, n, best_i, best_v
    n = rows(v)
    best_i = 1
    best_v = v[1]
    for (i = 2; i <= n; i++) {
        if (v[i] > best_v) {
            best_v = v[i]
            best_i = i
        }
    }
    return(best_i)
}

real matrix sign_normalize_columns(real matrix Q)
{
    real matrix Qout
    real colvector abscol
    real scalar c, r, ncols, nrows, maxabs, thresh
    Qout = Q
    nrows = rows(Qout)
    ncols = cols(Qout)
    for (c = 1; c <= ncols; c++) {
        abscol = abs(Qout[., c])
        maxabs = max(abscol)
        thresh = maxabs - 1e-12
        for (r = 1; r <= nrows; r++) {
            if (abscol[r] >= thresh) {
                if (Qout[r, c] < 0.0) {
                    Qout[., c] = -Qout[., c]
                }
                break
            }
        }
    }
    return(Qout)
}

real matrix spd_solve(real matrix A, real matrix B)
{
    real matrix Asym, L, Y
    Asym = 0.5 * (A + A')
    L = cholesky(Asym)
    if (!hasmissing(L)) {
        Y = solvelower(L, B)
        return(solveupper(L', Y))
    }
    return(lusolve(Asym, B))
}

real scalar newey_west_default_lags(real scalar t_obs)
{
    real scalar raw
    if (t_obs <= 1) return(0)
    raw = floor(4.0 * ((t_obs / 100.0)^(2.0 / 9.0)))
    return(min((raw, t_obs - 1)))
}

real matrix newey_west_cov(real matrix psi, real scalar demean, real scalar max_lags_in)
{
    real scalar t_obs, d, lags, lag, w, inv_t
    real matrix work, omega, g_l
    real colvector row_means
    d = rows(psi)
    t_obs = cols(psi)
    if (demean) {
        row_means = rowsum(psi) / t_obs
        work = psi :- row_means
    }
    else {
        work = psi
    }
    if (max_lags_in < 0) {
        lags = newey_west_default_lags(t_obs)
    }
    else {
        lags = min((max_lags_in, t_obs - 1))
    }
    inv_t = 1.0 / t_obs
    omega = (work * work') * inv_t
    for (lag = 1; lag <= lags; lag++) {
        w = 1.0 - lag / (lags + 1.0)
        g_l = (work[., (lag + 1)..t_obs] * work[., 1..(t_obs - lag)]') * inv_t
        omega = omega + w * (g_l + g_l')
    }
    return(0.5 * (omega + omega'))
}

// ---------------------------------------------------------------------------
// Data Extraction from Active Stata Dataset
// ---------------------------------------------------------------------------
struct PanelData scalar extract_long_panel_from_stata()
{
    struct PanelData scalar pd
    string scalar vname, p1
    string colvector pvec, avec, all_vars, char_vars
    real scalar nvar, i, total_rows, n_a, n_t, l_cnt, ret_idx
    real colvector r_vec

    nvar = st_nvar()
    all_vars = J(nvar, 1, "")
    char_vars = J(0, 1, "")
    for (i = 1; i <= nvar; i++) {
        vname = st_varname(i)
        all_vars[i] = vname
        if (vname != "asset_id" & vname != "period" & vname != "ret") {
            char_vars = char_vars \ vname
        }
    }
    pvec = st_sdata(., "period")
    total_rows = rows(pvec)
    p1 = pvec[1]
    n_a = sum(pvec :== p1)
    if (n_a <= 0 | mod(total_rows, n_a) != 0) {
        _error(498, "Panel is not balanced after sorting by period asset_id")
    }
    n_t = total_rows / n_a
    l_cnt = rows(char_vars)

    avec = st_sdata((1::n_a), "asset_id")
    r_vec = st_data(., "ret")
    pd.returns = rowshape(r_vec, n_t)'
    pd.z_by_t = st_data(., char_vars')
    pd.n_assets = n_a
    pd.n_periods = n_t
    pd.n_chars = l_cnt
    pd.asset_ids = avec
    pd.char_names = char_vars
    return(pd)
}

struct WideMatData scalar extract_wide_from_stata()
{
    struct WideMatData scalar wd
    real scalar nvar, i, skip
    string rowvector num_vars, col_lbls
    string scalar lbl

    nvar = st_nvar()
    skip = 0
    for (i = 1; i <= nvar; i++) {
        if (st_isnumvar(i)) {
            break
        }
        skip = i
    }
    if (skip > 0) {
        wd.row_ids = st_sdata(., 1)
    }
    else {
        wd.row_ids = J(st_nobs(), 1, "")
        for (i = 1; i <= st_nobs(); i++) {
            wd.row_ids[i] = sprintf("ROW_%g", i)
        }
    }
    num_vars = J(1, nvar - skip, "")
    col_lbls = J(1, nvar - skip, "")
    for (i = skip + 1; i <= nvar; i++) {
        num_vars[i - skip] = st_varname(i)
        lbl = st_varlabel(i)
        col_lbls[i - skip] = (lbl != "") ? lbl : st_varname(i)
    }
    wd.col_ids = col_lbls'
    wd.mat = st_data(., num_vars)
    return(wd)
}

// ---------------------------------------------------------------------------
// 1. Connor & Korajczyk (1986) Asymptotic PCA + Bai-Ng & Ahn-Horenstein
// ---------------------------------------------------------------------------
struct PcaRes scalar asymptotic_pca_mata(real matrix returns,
                                         real scalar k,
                                         real scalar demean_mode,
                                         real scalar k_max_ic)
{
    struct PcaRes scalar res
    real scalar n_a, n_t, nt, tss, total_var, rss, sqrt_t, sqrt_n, j
    real scalar nf, tf, c_nt_sq, g1, g2, g3, rem, sigma_sq, v_prev
    real matrix r_tilde, omega, evecs_all, evecs, u_k, v_k, factors, loadings, resid
    real rowvector evals_row, s_row
    real colvector evals, top_evals, evr, cvr, tss_i, rss_i, asset_r2
    real colvector v_all, mse_by_k, ln_v, ks, ic1, ic2, ic3, pc1, pc2, pc3, mu_k, mu_next, er, gr, den

    n_a = rows(returns)
    n_t = cols(returns)
    if (demean_mode == 0) {
        r_tilde = returns
    }
    else if (demean_mode == 1) {
        r_tilde = returns :- (rowsum(returns) / n_t)
    }
    else if (demean_mode == 2) {
        r_tilde = returns :- (colsum(returns) / n_a)
    }
    else {
        r_tilde = returns :- (rowsum(returns) / n_t) :- (colsum(returns) / n_a) :+ (sum(returns) / (n_a * n_t))
    }

    nt = n_a * n_t
    tss = sum(r_tilde :* r_tilde)
    total_var = tss / nt

    evecs_all = .
    evals_row = .
    if (n_t <= n_a) {
        res.dual_form = "small_t"
        omega = (r_tilde' * r_tilde) / nt
        omega = 0.5 * (omega + omega')
        symeigensystem(omega, evecs_all, evals_row)
        evals = evals_row'
        for (j = 1; j <= rows(evals); j++) {
            if (evals[j] < 0.0 & evals[j] > -1e-12) evals[j] = 0.0
        }
        evecs = sign_normalize_columns(evecs_all)
        u_k = evecs[., 1..k]
        sqrt_t = sqrt(n_t)
        factors = sqrt_t * u_k'
        loadings = (r_tilde * u_k) / sqrt_t
    }
    else {
        res.dual_form = "small_n"
        omega = (r_tilde * r_tilde') / nt
        omega = 0.5 * (omega + omega')
        symeigensystem(omega, evecs_all, evals_row)
        evals = evals_row'
        for (j = 1; j <= rows(evals); j++) {
            if (evals[j] < 0.0 & evals[j] > -1e-12) evals[j] = 0.0
        }
        evecs = sign_normalize_columns(evecs_all)
        v_k = evecs[., 1..k]
        sqrt_n = sqrt(n_a)
        s_row = sqrt(evals[1..k])'
        loadings = (sqrt_n * v_k) :* s_row
        factors = ((v_k' * r_tilde) / sqrt_n) :/ s_row'
    }

    top_evals = evals[1..k]
    evr = top_evals / total_var
    for (j = 1; j <= k; j++) {
        if (evr[j] < 0.0) evr[j] = 0.0
        if (evr[j] > 1.0) evr[j] = 1.0
    }
    cvr = runningsum(evr)
    for (j = 1; j <= k; j++) {
        if (cvr[j] > 1.0) cvr[j] = 1.0
    }

    resid = r_tilde - loadings * factors
    rss = sum(resid :* resid)
    res.total_r2 = 1.0 - rss / tss
    res.sigma_sq_hat = rss / nt

    tss_i = rowsum(r_tilde :* r_tilde)
    rss_i = rowsum(resid :* resid)
    asset_r2 = J(n_a, 1, 0.0)
    for (j = 1; j <= n_a; j++) {
        if (tss_i[j] > 0.0) asset_r2[j] = 1.0 - rss_i[j] / tss_i[j]
    }

    res.n_assets = n_a
    res.n_periods = n_t
    res.k = k
    res.eigenvalues = top_evals
    res.evr = evr
    res.cvr = cvr
    res.loadings = loadings
    res.factors = factors
    res.asset_r2 = asset_r2
    res.has_ic = 0

    if (k_max_ic > 0) {
        v_all = J(k_max_ic + 2, 1, 0.0)
        rem = total_var
        v_all[1] = max((rem, 1e-300))
        for (j = 1; j <= k_max_ic + 1; j++) {
            rem = max((rem - max((evals[j], 0.0)), 1e-300))
            v_all[j + 1] = rem
        }
        mse_by_k = v_all[1..(k_max_ic + 1)]
        sigma_sq = mse_by_k[k_max_ic + 1]

        nf = n_a
        tf = n_t
        c_nt_sq = min((nf, tf))
        g1 = ((nf + tf) / (nf * tf)) * ln((nf * tf) / (nf + tf))
        g2 = ((nf + tf) / (nf * tf)) * ln(c_nt_sq)
        g3 = ln(c_nt_sq) / c_nt_sq
        ks = (0::k_max_ic)
        ln_v = ln(mse_by_k)

        ic1 = ln_v + ks * g1
        ic2 = ln_v + ks * g2
        ic3 = ln_v + ks * g3
        pc1 = mse_by_k + ks * sigma_sq * g1
        pc2 = mse_by_k + ks * sigma_sq * g2
        pc3 = mse_by_k + ks * sigma_sq * g3

        mu_k = J(k_max_ic, 1, 0.0)
        mu_next = J(k_max_ic, 1, 0.0)
        for (j = 1; j <= k_max_ic; j++) {
            mu_k[j] = max((evals[j], 0.0))
            mu_next[j] = max((evals[j + 1], 1e-300))
        }
        er = mu_k :/ mu_next
        gr = J(k_max_ic, 1, 0.0)
        for (j = 1; j <= k_max_ic; j++) {
            v_prev = max((ln(1.0 + mu_next[j] / v_all[j + 2]), 1e-300))
            gr[j] = ln(1.0 + mu_k[j] / v_all[j + 1]) / v_prev
        }

        res.has_ic = 1
        res.ic.k_max = k_max_ic
        res.ic.k_opt_ic1 = argmin_idx(ic1) - 1
        res.ic.k_opt_ic2 = argmin_idx(ic2) - 1
        res.ic.k_opt_ic3 = argmin_idx(ic3) - 1
        res.ic.k_opt_er = argmax_idx(er)
        res.ic.k_opt_gr = argmax_idx(gr)
        res.ic.mse_by_k = mse_by_k
        res.ic.ic_p1 = ic1
        res.ic.ic_p2 = ic2
        res.ic.ic_p3 = ic3
        res.ic.pc_p1 = pc1
        res.ic.pc_p2 = pc2
        res.ic.pc_p3 = pc3
        res.ic.er_ratio = er
        res.ic.gr_ratio = gr
    }
    return(res)
}

// ---------------------------------------------------------------------------
// 2. Kelly, Pruitt & Su (2019) IPCA via Managed-Portfolio ALS
// ---------------------------------------------------------------------------
struct ManagedRes scalar build_managed_portfolios_mata(real matrix returns,
                                                       real matrix z_by_t)
{
    struct ManagedRes scalar mr
    real scalar n_a, n_t, l_cnt, t_idx, r0, r1, inv_n
    real matrix z_t, w_t
    real colvector r_t

    n_a = rows(returns)
    n_t = cols(returns)
    l_cnt = cols(z_by_t)
    inv_n = 1.0 / n_a

    mr.x_t = J(n_t, l_cnt, 0.0)
    mr.w_flat = J(n_t, l_cnt * l_cnt, 0.0)
    mr.n_counts = J(1, n_t, n_a)
    mr.total_ss = sum(returns :* returns)

    for (t_idx = 1; t_idx <= n_t; t_idx++) {
        r0 = (t_idx - 1) * n_a + 1
        r1 = t_idx * n_a
        z_t = z_by_t[|r0, 1 \ r1, l_cnt|]
        r_t = returns[., t_idx]
        mr.x_t[t_idx, .] = (r_t' * z_t) * inv_n
        w_t = (z_t' * z_t) * inv_n
        mr.w_flat[t_idx, .] = rowshape(w_t, 1)
    }
    return(mr)
}

void ipca_canonical_normalize(real matrix gb,
                              real colvector ga,
                              real matrix factors,
                              real scalar has_alpha,
                              real scalar has_prev_gb,
                              real matrix prev_gb)
{
    real scalar l_cnt, k, t_obs, j, r, maxabs, thresh, flip
    real matrix q_full, r_full, r1, m_f, u_all, u
    real rowvector evals_mf
    real colvector delta, means, abscol

    l_cnt = rows(gb)
    k = cols(gb)
    t_obs = cols(factors)

    q_full = .
    r_full = .
    qrd(gb, q_full, r_full)
    gb = q_full[., 1..k]
    r1 = r_full[1..k, .]
    factors = r1 * factors

    if (has_alpha) {
        delta = gb' * ga
        ga = ga - gb * delta
        factors = factors :+ delta
    }

    m_f = (factors * factors') / t_obs
    m_f = 0.5 * (m_f + m_f')
    u_all = .
    evals_mf = .
    symeigensystem(m_f, u_all, evals_mf)
    u = sign_normalize_columns(u_all)
    gb = gb * u
    factors = u' * factors

    means = rowsum(factors) / t_obs
    for (j = 1; j <= k; j++) {
        flip = 0
        if (has_prev_gb) {
            if (abs(means[j]) <= 1e-6) {
                flip = ((gb[., j]' * prev_gb[., j]) < 0.0)
            }
            else {
                flip = (means[j] < 0.0)
            }
        }
        else {
            if (means[j] < -1e-14) {
                flip = 1
            }
            else if (abs(means[j]) <= 1e-14) {
                abscol = abs(gb[., j])
                maxabs = max(abscol)
                thresh = maxabs - 1e-12
                for (r = 1; r <= l_cnt; r++) {
                    if (abscol[r] >= thresh) {
                        flip = (gb[r, j] < 0.0)
                        break
                    }
                }
            }
        }
        if (flip) {
            gb[., j] = -gb[., j]
            factors[j, .] = -factors[j, .]
        }
    }
}

real matrix ipca_update_factors(real matrix x_t,
                                real matrix w_flat,
                                real matrix gb,
                                real colvector ga,
                                real scalar has_alpha)
{
    real scalar t_obs, l_cnt, k, t_idx
    real matrix f_out, w_t, h_t
    real colvector rhs_l, b_k

    t_obs = rows(x_t)
    l_cnt = cols(x_t)
    k = cols(gb)
    f_out = J(k, t_obs, 0.0)

    for (t_idx = 1; t_idx <= t_obs; t_idx++) {
        w_t = rowshape(w_flat[t_idx, .], l_cnt)
        h_t = gb' * w_t * gb
        if (has_alpha) {
            rhs_l = x_t[t_idx, .]' - w_t * ga
        }
        else {
            rhs_l = x_t[t_idx, .]'
        }
        b_k = gb' * rhs_l
        f_out[., t_idx] = spd_solve(h_t, b_k)
    }
    return(f_out)
}

real scalar ipca_objective(real matrix x_t,
                           real matrix w_flat,
                           real rowvector n_counts,
                           real scalar total_ss,
                           real matrix gb,
                           real colvector ga,
                           real matrix factors,
                           real scalar has_alpha)
{
    real scalar t_obs, l_cnt, t_idx, acc, lin_term, quad_term
    real matrix theta, w_t
    real colvector th_t, wth

    t_obs = rows(x_t)
    l_cnt = cols(x_t)
    theta = (gb * factors)'
    if (has_alpha) {
        theta = theta :+ ga'
    }
    acc = 0.0
    for (t_idx = 1; t_idx <= t_obs; t_idx++) {
        w_t = rowshape(w_flat[t_idx, .], l_cnt)
        th_t = theta[t_idx, .]'
        wth = w_t * th_t
        lin_term = th_t' * x_t[t_idx, .]'
        quad_term = th_t' * wth
        acc = acc + n_counts[t_idx] * (quad_term - 2.0 * lin_term)
    }
    return(max((0.0, total_ss + acc)))
}

struct IpcaRes scalar fit_ipca_managed_mata(struct ManagedRes scalar mr,
                                            real scalar k,
                                            real scalar include_alpha,
                                            real scalar max_iter,
                                            real scalar tol)
{
    struct IpcaRes scalar res
    real scalar t_obs, l_cnt, p, it, diff, a, b, r0, r1, c0, c1, t_idx
    real scalar panel_rss, panel_pred_rss, m_tss, th_x, th_wx
    real matrix g_x, q_all, q, gb, prev_gb, factors, prev_f, f_tilde, nf_tilde
    real matrix a_mat, w_ab, gamma_cols, w_t, theta_tot, wx_tot, wx_pred
    real rowvector l_gx, ff_ab, ones_row
    real colvector ga, prev_ga, rhs, gamma_vec, factor_means, theta_pred_row, th_t, wth, wthp

    t_obs = rows(mr.x_t)
    l_cnt = cols(mr.x_t)
    p = include_alpha ? (k + 1) : k

    g_x = (mr.x_t' * mr.x_t) / t_obs
    g_x = 0.5 * (g_x + g_x')
    q_all = .
    l_gx = .
    symeigensystem(g_x, q_all, l_gx)
    q = sign_normalize_columns(q_all)
    gb = q[., 1..k]
    ga = include_alpha ? J(l_cnt, 1, 0.0) : J(0, 1, 0.0)

    factors = ipca_update_factors(mr.x_t, mr.w_flat, gb, ga, include_alpha)
    ipca_canonical_normalize(gb, ga, factors, include_alpha, 0, gb)

    res.initial_objective = ipca_objective(mr.x_t, mr.w_flat, mr.n_counts, mr.total_ss, gb, ga, factors, include_alpha)
    ones_row = J(1, t_obs, 1.0)
    res.converged = 0
    res.iterations = 0
    res.final_diff = .

    for (it = 1; it <= max_iter; it++) {
        prev_gb = gb
        prev_ga = ga
        prev_f = factors

        f_tilde = include_alpha ? (factors \ ones_row) : factors
        nf_tilde = f_tilde :* mr.n_counts
        rhs = rowshape(nf_tilde * mr.x_t, p * l_cnt)

        a_mat = J(p * l_cnt, p * l_cnt, 0.0)
        for (a = 1; a <= p; a++) {
            for (b = a; b <= p; b++) {
                ff_ab = nf_tilde[a, .] :* f_tilde[b, .]
                w_ab = rowshape(ff_ab * mr.w_flat, l_cnt)
                r0 = (a - 1) * l_cnt + 1
                r1 = a * l_cnt
                c0 = (b - 1) * l_cnt + 1
                c1 = b * l_cnt
                a_mat[|r0, c0 \ r1, c1|] = w_ab
                if (b > a) {
                    a_mat[|c0, r0 \ c1, r1|] = w_ab'
                }
            }
        }

        gamma_vec = spd_solve(a_mat, rhs)
        gamma_cols = rowshape(gamma_vec, p)'
        gb = gamma_cols[., 1..k]
        if (include_alpha) {
            ga = gamma_cols[., k + 1]
        }

        factors = ipca_update_factors(mr.x_t, mr.w_flat, gb, ga, include_alpha)
        ipca_canonical_normalize(gb, ga, factors, include_alpha, 1, prev_gb)

        diff = max((max(abs(gb - prev_gb)), max(abs(factors - prev_f))))
        if (include_alpha) {
            diff = max((diff, max(abs(ga - prev_ga))))
        }

        res.final_diff = diff
        res.iterations = it
        if (diff < tol) {
            res.converged = 1
            break
        }
    }

    ipca_canonical_normalize(gb, ga, factors, include_alpha, 0, gb)
    res.final_objective = ipca_objective(mr.x_t, mr.w_flat, mr.n_counts, mr.total_ss, gb, ga, factors, include_alpha)

    factor_means = rowsum(factors) / t_obs
    res.factor_means = factor_means
    res.factor_cov = variance(factors')
    res.gamma_beta = gb
    res.has_alpha = include_alpha
    res.gamma_alpha = ga
    res.factors = factors

    theta_tot = (gb * factors)'
    theta_pred_row = (gb * factor_means)
    if (include_alpha) {
        theta_tot = theta_tot :+ ga'
        theta_pred_row = theta_pred_row + ga
    }

    wx_tot = J(t_obs, l_cnt, 0.0)
    wx_pred = J(t_obs, l_cnt, 0.0)
    panel_rss = mr.total_ss
    panel_pred_rss = mr.total_ss

    for (t_idx = 1; t_idx <= t_obs; t_idx++) {
        w_t = rowshape(mr.w_flat[t_idx, .], l_cnt)
        th_t = theta_tot[t_idx, .]'
        wth = w_t * th_t
        wthp = w_t * theta_pred_row
        wx_tot[t_idx, .] = wth'
        wx_pred[t_idx, .] = wthp'

        th_wx = th_t' * wth
        th_x = th_t' * mr.x_t[t_idx, .]'
        panel_rss = panel_rss + mr.n_counts[t_idx] * (th_wx - 2.0 * th_x)

        th_wx = theta_pred_row' * wthp
        th_x = theta_pred_row' * mr.x_t[t_idx, .]'
        panel_pred_rss = panel_pred_rss + mr.n_counts[t_idx] * (th_wx - 2.0 * th_x)
    }

    res.total_r2 = 1.0 - panel_rss / mr.total_ss
    res.predictive_r2 = 1.0 - panel_pred_rss / mr.total_ss
    m_tss = sum(mr.x_t :* mr.x_t)
    res.managed_total_r2 = 1.0 - sum((mr.x_t - wx_tot) :* (mr.x_t - wx_tot)) / m_tss
    res.managed_predictive_r2 = 1.0 - sum((mr.x_t - wx_pred) :* (mr.x_t - wx_pred)) / m_tss

    return(res)
}

// ---------------------------------------------------------------------------
// 3. PCA Factor Premia Inference (i.i.d. + Newey-West HAC)
// ---------------------------------------------------------------------------
struct PremiaRes scalar pca_factor_premia_mata(real matrix factors)
{
    struct PremiaRes scalar pr
    real scalar k, t_obs, j
    real matrix omega_hac, f_cov
    real colvector means, se_iid, se_hac, t_iid, t_hac, p_iid, p_hac

    k = rows(factors)
    t_obs = cols(factors)
    omega_hac = newey_west_cov(factors, 1, -1)
    means = rowsum(factors) / t_obs
    f_cov = variance(factors')
    se_iid = sqrt(rowmax((diagonal(f_cov), J(k, 1, 0.0))) / t_obs)
    se_hac = sqrt(rowmax((diagonal(omega_hac), J(k, 1, 0.0))) / t_obs)

    t_iid = J(k, 1, 0.0)
    t_hac = J(k, 1, 0.0)
    p_iid = J(k, 1, 1.0)
    p_hac = J(k, 1, 1.0)

    for (j = 1; j <= k; j++) {
        if (se_iid[j] > 1e-15) {
            t_iid[j] = means[j] / se_iid[j]
            p_iid[j] = 2.0 * ttail(t_obs - 1, abs(t_iid[j]))
        }
        if (se_hac[j] > 1e-15) {
            t_hac[j] = means[j] / se_hac[j]
            p_hac[j] = 2.0 * normal(-abs(t_hac[j]))
        }
    }

    pr.mean = means
    pr.se_iid = se_iid
    pr.se_hac = se_hac
    pr.t_stat_iid = t_iid
    pr.t_stat_hac = t_hac
    pr.p_value_iid = p_iid
    pr.p_value_hac = p_hac
    return(pr)
}

// ---------------------------------------------------------------------------
// 4. Barillas-Shanken (2017) Squared Sharpe, GRS Spanning, HAC & BKRS (2020)
// ---------------------------------------------------------------------------
void squared_sharpe_raw(real matrix factors,
                        real scalar sh2_out,
                        real colvector raw_w_out,
                        real colvector means_out,
                        real matrix cov_mle_out)
{
    real scalar t_obs
    real matrix centered
    t_obs = cols(factors)
    means_out = rowsum(factors) / t_obs
    centered = factors :- means_out
    cov_mle_out = (centered * centered') / t_obs
    cov_mle_out = 0.5 * (cov_mle_out + cov_mle_out')
    raw_w_out = spd_solve(cov_mle_out, means_out)
    sh2_out = max((0.0, means_out' * raw_w_out))
}

struct SharpeRes scalar sharpe_suite_mata(real matrix factors, real scalar annualization)
{
    struct SharpeRes scalar sr
    real scalar k, t_obs, sh2, w_sum, sh2_b, sh2_a, se_mult, v_iid, v_hac, j
    real colvector raw_w, means, w1, m1, wa, ma, inv_e_alpha
    real rowvector u1, ua, ub, d_series
    real matrix cov_mle, f1, f2, x_mat, coef, resid, sigma_e, psi_a, alpha_cov_hac

    k = rows(factors)
    t_obs = cols(factors)
    sh2 = 0.0
    raw_w = .
    means = .
    cov_mle = .
    squared_sharpe_raw(factors, sh2, raw_w, means, cov_mle)

    sr.k_factors = k
    sr.t_obs = t_obs
    sr.sh2_sample = sh2
    if (t_obs > k + 2) {
        sr.has_unbiased = 1
        sr.sh2_unbiased = ((t_obs - k - 2) / t_obs) * sh2 - (k / t_obs)
    }
    else {
        sr.has_unbiased = 0
        sr.sh2_unbiased = .
    }
    sr.sharpe_sample = sqrt(sh2)
    sr.sharpe_annualized = sqrt(annualization * sh2)
    w_sum = sum(raw_w)
    sr.tangency_weights = (abs(w_sum) > 1e-14) ? (raw_w / w_sum) : raw_w
    sr.mean_returns = means
    sr.cov_mle = cov_mle
    sr.has_spanning = 0

    if (k >= 2 & t_obs > k + 1) {
        sr.has_spanning = 1
        sr.k1 = max((1, floor(k / 2)))
        sr.k2 = k - sr.k1
        f1 = factors[1..sr.k1, .]
        f2 = factors[(sr.k1 + 1)..k, .]

        sh2_b = 0.0; w1 = .; m1 = .; cov_mle = .
        squared_sharpe_raw(f1, sh2_b, w1, m1, cov_mle)
        sh2_a = 0.0; wa = .; ma = .; cov_mle = .
        squared_sharpe_raw(f2, sh2_a, wa, ma, cov_mle)

        x_mat = (J(t_obs, 1, 1.0), f1')
        coef = qrsolve(x_mat, f2')
        sr.alphas = coef[1, .]'
        sr.betas = coef[2..(sr.k1 + 1), .]'
        resid = (f2' - x_mat * coef)'
        sigma_e = (resid * resid') / t_obs
        sigma_e = 0.5 * (sigma_e + sigma_e')

        inv_e_alpha = spd_solve(sigma_e, sr.alphas)
        sr.delta_sh2 = max((0.0, sr.alphas' * inv_e_alpha))
        sr.sh2_benchmark = sh2_b
        sr.sh2_combined = sh2_b + sr.delta_sh2

        se_mult = (1.0 + sh2_b) / (t_obs - sr.k1 - 1)
        sr.alpha_se_ols = sqrt(rowmax((diagonal(sigma_e) * se_mult, J(sr.k2, 1, 0.0))))
        sr.alpha_t_ols = J(sr.k2, 1, 0.0)
        for (j = 1; j <= sr.k2; j++) {
            if (sr.alpha_se_ols[j] > 1e-15) sr.alpha_t_ols[j] = sr.alphas[j] / sr.alpha_se_ols[j]
        }

        sr.df1 = sr.k2
        sr.df2 = t_obs - sr.k1 - sr.k2
        sr.grs_f_stat = (sr.df2 / sr.df1) * (sr.delta_sh2 / (1.0 + sh2_b))
        sr.grs_p_value = Ftail(sr.df1, sr.df2, sr.grs_f_stat)
        sr.wald_chi2_stat = t_obs * (sr.delta_sh2 / (1.0 + sh2_b))
        sr.wald_chi2_pvalue = chi2tail(sr.df1, sr.wald_chi2_stat)

        u1 = w1' * (f1 :- m1)
        psi_a = resid :* (1.0 :- u1)
        alpha_cov_hac = newey_west_cov(psi_a, 0, -1) / t_obs
        sr.alpha_se_hac = sqrt(rowmax((diagonal(alpha_cov_hac), J(sr.k2, 1, 0.0))))
        sr.alpha_t_hac = J(sr.k2, 1, 0.0)
        sr.alpha_p_hac = J(sr.k2, 1, 1.0)
        for (j = 1; j <= sr.k2; j++) {
            if (sr.alpha_se_hac[j] > 1e-15) {
                sr.alpha_t_hac[j] = sr.alphas[j] / sr.alpha_se_hac[j]
                sr.alpha_p_hac[j] = 2.0 * normal(-abs(sr.alpha_t_hac[j]))
            }
        }
        sr.wald_hac_stat = max((0.0, sr.alphas' * spd_solve(alpha_cov_hac, sr.alphas)))
        sr.wald_hac_pvalue = chi2tail(sr.df1, sr.wald_hac_stat)

        ua = w1' * (f1 :- m1)
        ub = wa' * (f2 :- ma)
        sr.sh2_a = sh2_b
        sr.sh2_b = sh2_a
        sr.diff_sh2 = sh2_b - sh2_a
        d_series = (2.0 * ua - ua :* ua :+ sh2_b) - (2.0 * ub - ub :* ub :+ sh2_a)
        v_iid = mean((d_series :* d_series)')
        v_hac = max((0.0, newey_west_cov(d_series, 0, -1)[1, 1]))
        sr.se_diff_iid = sqrt(v_iid / t_obs)
        sr.se_diff_hac = sqrt(v_hac / t_obs)
        sr.z_stat_iid = (sr.se_diff_iid > 1e-15) ? (sr.diff_sh2 / sr.se_diff_iid) : 0.0
        sr.z_stat_hac = (sr.se_diff_hac > 1e-15) ? (sr.diff_sh2 / sr.se_diff_hac) : 0.0
        sr.p_value_iid = (sr.se_diff_iid > 1e-15) ? (2.0 * normal(-abs(sr.z_stat_iid))) : 1.0
        sr.p_value_hac = (sr.se_diff_hac > 1e-15) ? (2.0 * normal(-abs(sr.z_stat_hac))) : 1.0
        sr.is_degenerate_nested = (v_iid <= 1e-14)
    }
    return(sr)
}

// ---------------------------------------------------------------------------
// 5. Harvey, Liu & Zhu (2016) Multiple Testing & Implied t-Hurdles
// ---------------------------------------------------------------------------
real scalar harmonic_number_mata(real scalar m)
{
    real scalar j, s, c, x, t_sum
    s = 0.0
    c = 0.0
    for (j = m; j >= 1; j--) {
        x = 1.0 / j
        t_sum = s + x
        if (abs(s) >= abs(x)) {
            c = c + ((s - t_sum) + x)
        }
        else {
            c = c + ((x - t_sum) + s)
        }
        s = t_sum
    }
    return(s + c)
}

real scalar hlz_crit_t(real scalar p_cut)
{
    real scalar q
    q = 0.5 * p_cut
    if (q >= 0.5) return(0.0)
    return(-invnormal(q))
}

struct HlzRes scalar evaluate_hlz_mata(string colvector names,
                                       real colvector t_stats,
                                       real scalar alpha)
{
    struct HlzRes scalar hz
    real scalar m, c_m, i, r_idx, orig, cur, med_rank, emp_min, any_bhy
    real colvector abs_t, raw_p, ord, p_s, p_bonf_s, p_holm_s, p_bh_s, p_bhy_s

    m = rows(t_stats)
    c_m = harmonic_number_mata(m)
    abs_t = abs(t_stats)
    raw_p = 2.0 * normal(-abs_t)
    raw_p = rowmin((rowmax((raw_p, J(m, 1, 0.0))), J(m, 1, 1.0)))

    ord = order((raw_p, -abs_t, (1::m)), (1, 2, 3))
    p_s = raw_p[ord]

    p_bonf_s = rowmin((J(m, 1, 1.0), m * p_s))

    p_holm_s = J(m, 1, 0.0)
    cur = 0.0
    for (i = 1; i <= m; i++) {
        cur = max((cur, (m - i + 1.0) * p_s[i]))
        p_holm_s[i] = min((1.0, cur))
    }

    p_bh_s = J(m, 1, 0.0)
    cur = 1.0
    for (i = m; i >= 1; i--) {
        cur = min((cur, (m / i) * p_s[i]))
        p_bh_s[i] = cur
    }

    p_bhy_s = J(m, 1, 0.0)
    cur = 1.0
    for (i = m; i >= 1; i--) {
        cur = min((cur, ((m * c_m) / i) * p_s[i]))
        p_bhy_s[i] = cur
    }

    hz.rank_of = J(m, 1, 0)
    hz.p_bonf = J(m, 1, 0.0)
    hz.p_holm = J(m, 1, 0.0)
    hz.p_bh = J(m, 1, 0.0)
    hz.p_bhy = J(m, 1, 0.0)
    for (r_idx = 1; r_idx <= m; r_idx++) {
        orig = ord[r_idx]
        hz.rank_of[orig] = r_idx
        hz.p_bonf[orig] = p_bonf_s[r_idx]
        hz.p_holm[orig] = p_holm_s[r_idx]
        hz.p_bh[orig] = p_bh_s[r_idx]
        hz.p_bhy[orig] = p_bhy_s[r_idx]
    }

    hz.rej_bonf = (hz.p_bonf :<= alpha)
    hz.rej_holm = (hz.p_holm :<= alpha)
    hz.rej_bh = (hz.p_bh :<= alpha)
    hz.rej_bhy = (hz.p_bhy :<= alpha)

    hz.m_effective = m
    hz.alpha = alpha
    hz.c_m = c_m
    hz.names = names
    hz.t_stats = t_stats
    hz.raw_p = raw_p

    hz.n_rejected_raw = sum(raw_p :<= alpha)
    hz.n_rejected_bonferroni = sum(hz.rej_bonf)
    hz.n_rejected_holm = sum(hz.rej_holm)
    hz.n_rejected_bh = sum(hz.rej_bh)
    hz.n_rejected_bhy = sum(hz.rej_bhy)

    hz.single_test_t_hurdle = hlz_crit_t(alpha)
    hz.bonferroni_p_cutoff = alpha / m
    hz.bonferroni_t_hurdle = hlz_crit_t(alpha / m)
    hz.holm_min_t_hurdle = hlz_crit_t(alpha)
    hz.bh_first_t_hurdle = hlz_crit_t(alpha / m)
    hz.bhy_first_t_hurdle = hlz_crit_t(alpha / (m * c_m))
    med_rank = floor((m + 1) / 2)
    hz.bhy_median_t_hurdle = hlz_crit_t((med_rank * alpha) / (m * c_m))
    hz.bhy_last_t_hurdle = hlz_crit_t(alpha / c_m)

    any_bhy = 0
    emp_min = .
    for (i = 1; i <= m; i++) {
        if (hz.rej_bhy[i]) {
            if (!any_bhy | abs_t[i] < emp_min) {
                emp_min = abs_t[i]
                any_bhy = 1
            }
        }
    }
    hz.empirical_bhy_t_hurdle = any_bhy ? emp_min : hz.bhy_first_t_hurdle
    return(hz)
}

struct HlzRes scalar asset_means_hlz_mata(real matrix returns,
                                         string colvector asset_ids,
                                         real scalar alpha)
{
    real scalar n_a, n_t, i
    real colvector means, sds, se, t_stats
    n_a = rows(returns)
    n_t = cols(returns)
    means = rowsum(returns) / n_t
    sds = sqrt(diagonal(variance(returns')))
    se = sds / sqrt(n_t)
    t_stats = J(n_a, 1, 0.0)
    for (i = 1; i <= n_a; i++) {
        if (se[i] > 1e-15) t_stats[i] = means[i] / se[i]
    }
    return(evaluate_hlz_mata(asset_ids, t_stats, alpha))
}

// ---------------------------------------------------------------------------
// 6. Giglio & Xiu (2021, JPE) 3-Pass Omitted-Factor-Robust Estimator
// ---------------------------------------------------------------------------
struct ThreePassRes scalar giglio_xiu_three_pass_mata(real matrix returns,
                                                       real matrix candidates,
                                                       string colvector cand_names,
                                                       real scalar k,
                                                       real scalar include_zero_beta)
{
    struct ThreePassRes scalar gx
    struct PcaRes scalar pca1
    real scalar n_a, n_t, n_cand, inv_t, gamma_sq, df1, df2, d, rss_g, r2_g, wf, wp
    real matrix g_bar, x_cs, eta, g_denoised, z_hat, sigma_z, cov_iid, cov_hac, psi
    real colvector r_bar, g_tss, coef, gamma, alpha_n, risk_premia
    real rowvector s_t

    n_a = rows(returns)
    n_t = cols(returns)
    n_cand = rows(candidates)
    r_bar = rowsum(returns) / n_t
    g_bar = candidates :- (rowsum(candidates) / n_t)
    g_tss = rowsum(g_bar :* g_bar)

    // Pass 1: Time-demeaned PCA
    pca1 = asymptotic_pca_mata(returns, k, 1, 0)
    gx.v_hat = pca1.factors
    gx.beta_hat = pca1.loadings
    gx.pca_total_r2 = pca1.total_r2

    // Pass 2: Cross-sectional regression
    if (include_zero_beta) {
        x_cs = (J(n_a, 1, 1.0), pca1.loadings)
        coef = qrsolve(x_cs, r_bar)
        gx.has_zero_beta = 1
        gx.zero_beta_rate = coef[1]
        gamma = coef[2..(k + 1)]
        alpha_n = r_bar - x_cs * coef
        gx.cross_sectional_r2 = 1.0 - sum(alpha_n :* alpha_n) / sum((r_bar :- mean(r_bar)) :* (r_bar :- mean(r_bar)))
    }
    else {
        gamma = qrsolve(pca1.loadings, r_bar)
        gx.has_zero_beta = 0
        gx.zero_beta_rate = .
        alpha_n = r_bar - pca1.loadings * gamma
        gx.cross_sectional_r2 = 1.0 - sum(alpha_n :* alpha_n) / sum(r_bar :* r_bar)
    }

    // Pass 3: Project demeaned candidates onto latent factors
    inv_t = 1.0 / n_t
    eta = (g_bar * pca1.factors') * inv_t
    g_denoised = eta * pca1.factors
    z_hat = g_bar - g_denoised
    risk_premia = eta * gamma

    gamma_sq = gamma' * gamma
    sigma_z = (z_hat * z_hat') * inv_t
    cov_iid = (eta * eta' + gamma_sq * sigma_z) * inv_t
    cov_iid = 0.5 * (cov_iid + cov_iid')

    s_t = gamma' * pca1.factors
    psi = g_denoised + z_hat :* s_t
    cov_hac = newey_west_cov(psi, 0, -1) * inv_t

    df1 = k
    df2 = n_t - k - 1

    gx.n_factors = k
    gx.latent_risk_premia = gamma
    gx.risk_premia = risk_premia
    gx.cand_names = cand_names
    gx.eta = eta
    gx.cov_iid = cov_iid
    gx.cov_hac = cov_hac

    gx.se_iid = J(n_cand, 1, 0.0)
    gx.se_hac = J(n_cand, 1, 0.0)
    gx.t_iid = J(n_cand, 1, 0.0)
    gx.t_hac = J(n_cand, 1, 0.0)
    gx.p_iid = J(n_cand, 1, 1.0)
    gx.p_hac = J(n_cand, 1, 1.0)
    gx.r_squared = J(n_cand, 1, 0.0)
    gx.weak_f_stat = J(n_cand, 1, 0.0)
    gx.weak_f_pvalue = J(n_cand, 1, 0.0)
    gx.is_weak_warning = J(n_cand, 1, 0)
    gx.measurement_error_var = diagonal(sigma_z)

    for (d = 1; d <= n_cand; d++) {
        gx.se_iid[d] = sqrt(max((cov_iid[d, d], 0.0)))
        gx.se_hac[d] = sqrt(max((cov_hac[d, d], 0.0)))
        if (gx.se_iid[d] > 1e-15) {
            gx.t_iid[d] = risk_premia[d] / gx.se_iid[d]
            gx.p_iid[d] = 2.0 * normal(-abs(gx.t_iid[d]))
        }
        if (gx.se_hac[d] > 1e-15) {
            gx.t_hac[d] = risk_premia[d] / gx.se_hac[d]
            gx.p_hac[d] = 2.0 * normal(-abs(gx.t_hac[d]))
        }
        rss_g = sum(z_hat[d, .] :* z_hat[d, .])
        r2_g = max((0.0, min((1.0, 1.0 - rss_g / g_tss[d]))))
        gx.r_squared[d] = r2_g
        if (1.0 - r2_g <= 1e-15) {
            wf = 1e15
            wp = 0.0
        }
        else {
            wf = (r2_g / df1) / ((1.0 - r2_g) / df2)
            wp = Ftail(df1, df2, wf)
        }
        gx.weak_f_stat[d] = wf
        gx.weak_f_pvalue[d] = wp
        gx.is_weak_warning[d] = ((r2_g < 0.05) | (wp > 0.05))
    }
    return(gx)
}

// ---------------------------------------------------------------------------
// Full Long-Panel Pipeline Runner (exact match to bench_python.py)
// ---------------------------------------------------------------------------
struct PipelineOut scalar run_long_pipeline_mata(struct PanelData scalar pd,
                                                  struct WideMatData scalar cand_w,
                                                  real scalar k,
                                                  real scalar alpha)
{
    struct PipelineOut scalar out
    struct ManagedRes scalar mr
    real scalar k_max_ic

    out.stage_ms = J(1, 8, 0.0)
    k_max_ic = min((8, min((pd.n_assets, pd.n_periods)) - 1))

    timer_clear(51); timer_on(51)
    out.pca = asymptotic_pca_mata(pd.returns, k, 0, k_max_ic)
    timer_off(51); out.stage_ms[1] = timer_value(51)[1] * 1000.0

    timer_clear(52); timer_on(52)
    mr = build_managed_portfolios_mata(pd.returns, pd.z_by_t)
    timer_off(52); out.stage_ms[2] = timer_value(52)[1] * 1000.0

    timer_clear(53); timer_on(53)
    out.ipca_r = fit_ipca_managed_mata(mr, k, 0, 2000, 1e-10)
    timer_off(53); out.stage_ms[3] = timer_value(53)[1] * 1000.0

    timer_clear(54); timer_on(54)
    out.ipca_u = fit_ipca_managed_mata(mr, k, 1, 2000, 1e-10)
    timer_off(54); out.stage_ms[4] = timer_value(54)[1] * 1000.0

    timer_clear(55); timer_on(55)
    out.premia = pca_factor_premia_mata(out.pca.factors)
    timer_off(55); out.stage_ms[5] = timer_value(55)[1] * 1000.0

    timer_clear(56); timer_on(56)
    out.sharpe = sharpe_suite_mata(out.ipca_r.factors, 12.0)
    timer_off(56); out.stage_ms[6] = timer_value(56)[1] * 1000.0

    timer_clear(57); timer_on(57)
    out.hlz_assets = asset_means_hlz_mata(pd.returns, pd.asset_ids, alpha)
    timer_off(57); out.stage_ms[7] = timer_value(57)[1] * 1000.0

    timer_clear(58); timer_on(58)
    out.three_pass = giglio_xiu_three_pass_mata(pd.returns, cand_w.mat, cand_w.row_ids, k, 0)
    timer_off(58); out.stage_ms[8] = timer_value(58)[1] * 1000.0

    return(out)
}

// ---------------------------------------------------------------------------
// JSON Serialization for Each Estimator Block (exact python_results.json keys)
// ---------------------------------------------------------------------------
void emit_pca_json(struct JsonBuf scalar jb, real scalar ind, struct PcaRes scalar p, real scalar comma)
{
    string scalar c
    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc("pca") + ": {")
    jb_kv_raw(jb, ind + 1, "n_assets", json_int(p.n_assets), 1)
    jb_kv_raw(jb, ind + 1, "n_periods", json_int(p.n_periods), 1)
    jb_kv_raw(jb, ind + 1, "k", json_int(p.k), 1)
    jb_kv_raw(jb, ind + 1, "dual_form", json_esc(p.dual_form), 1)
    jb_kv_vec(jb, ind + 1, "eigenvalues", p.eigenvalues, 1)
    jb_kv_vec(jb, ind + 1, "explained_variance_ratio", p.evr, 1)
    jb_kv_vec(jb, ind + 1, "cumulative_variance_ratio", p.cvr, 1)
    jb_kv_raw(jb, ind + 1, "total_r2", json_num(p.total_r2), 1)
    jb_kv_raw(jb, ind + 1, "sigma_sq_hat", json_num(p.sigma_sq_hat), 1)
    jb_kv_mat(jb, ind + 1, "loadings", p.loadings, 1)
    jb_kv_mat(jb, ind + 1, "factors", p.factors, 1)
    jb_kv_vec(jb, ind + 1, "asset_r2", p.asset_r2, p.has_ic)
    if (p.has_ic) {
        jb_push(jb, jb_ind(ind + 1) + json_esc("information_criteria") + ": {")
        jb_kv_raw(jb, ind + 2, "k_max", json_int(p.ic.k_max), 1)
        jb_kv_raw(jb, ind + 2, "k_opt_ic1", json_int(p.ic.k_opt_ic1), 1)
        jb_kv_raw(jb, ind + 2, "k_opt_ic2", json_int(p.ic.k_opt_ic2), 1)
        jb_kv_raw(jb, ind + 2, "k_opt_ic3", json_int(p.ic.k_opt_ic3), 1)
        jb_kv_raw(jb, ind + 2, "k_opt_er", json_int(p.ic.k_opt_er), 1)
        jb_kv_raw(jb, ind + 2, "k_opt_gr", json_int(p.ic.k_opt_gr), 1)
        jb_kv_vec(jb, ind + 2, "mse_by_k", p.ic.mse_by_k, 1)
        jb_kv_vec(jb, ind + 2, "ic_p1", p.ic.ic_p1, 1)
        jb_kv_vec(jb, ind + 2, "ic_p2", p.ic.ic_p2, 1)
        jb_kv_vec(jb, ind + 2, "ic_p3", p.ic.ic_p3, 1)
        jb_kv_vec(jb, ind + 2, "pc_p1", p.ic.pc_p1, 1)
        jb_kv_vec(jb, ind + 2, "pc_p2", p.ic.pc_p2, 1)
        jb_kv_vec(jb, ind + 2, "pc_p3", p.ic.pc_p3, 1)
        jb_kv_vec(jb, ind + 2, "er_ratio", p.ic.er_ratio, 1)
        jb_kv_vec(jb, ind + 2, "gr_ratio", p.ic.gr_ratio, 0)
        jb_push(jb, jb_ind(ind + 1) + "}")
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

void emit_ipca_json(struct JsonBuf scalar jb, real scalar ind, string scalar key,
                    struct IpcaRes scalar r, real scalar comma)
{
    string scalar c
    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc(key) + ": {")
    jb_kv_raw(jb, ind + 1, "converged", json_bool(r.converged), 1)
    jb_kv_raw(jb, ind + 1, "iterations", json_int(r.iterations), 1)
    jb_kv_raw(jb, ind + 1, "final_diff", json_num(r.final_diff), 1)
    jb_kv_raw(jb, ind + 1, "total_r2", json_num(r.total_r2), 1)
    jb_kv_raw(jb, ind + 1, "predictive_r2", json_num(r.predictive_r2), 1)
    jb_kv_raw(jb, ind + 1, "managed_total_r2", json_num(r.managed_total_r2), 1)
    jb_kv_raw(jb, ind + 1, "managed_predictive_r2", json_num(r.managed_predictive_r2), 1)
    jb_kv_vec(jb, ind + 1, "factor_means", r.factor_means, 1)
    jb_kv_raw(jb, ind + 1, "initial_objective", json_num(r.initial_objective), 1)
    jb_kv_raw(jb, ind + 1, "final_objective", json_num(r.final_objective), 1)
    jb_kv_mat(jb, ind + 1, "gamma_beta", r.gamma_beta, 1)
    if (r.has_alpha) {
        jb_kv_vec(jb, ind + 1, "gamma_alpha", r.gamma_alpha, 1)
    }
    else {
        jb_kv_raw(jb, ind + 1, "gamma_alpha", "null", 1)
    }
    jb_kv_mat(jb, ind + 1, "factor_cov", r.factor_cov, 0)
    jb_push(jb, jb_ind(ind) + "}" + c)
}

void emit_premia_json(struct JsonBuf scalar jb, real scalar ind, struct PremiaRes scalar pr, real scalar comma)
{
    real scalar k, j
    string scalar c, item_c
    c = comma ? "," : ""
    k = rows(pr.mean)
    jb_push(jb, jb_ind(ind) + json_esc("premia_inference") + ": [")
    for (j = 1; j <= k; j++) {
        item_c = (j < k) ? "," : ""
        jb_push(jb, jb_ind(ind + 1) + "{")
        jb_kv_raw(jb, ind + 2, "factor_index", json_int(j - 1), 1)
        jb_kv_raw(jb, ind + 2, "mean", json_num(pr.mean[j]), 1)
        jb_kv_raw(jb, ind + 2, "se_iid", json_num(pr.se_iid[j]), 1)
        jb_kv_raw(jb, ind + 2, "se_hac", json_num(pr.se_hac[j]), 1)
        jb_kv_raw(jb, ind + 2, "t_stat_iid", json_num(pr.t_stat_iid[j]), 1)
        jb_kv_raw(jb, ind + 2, "t_stat_hac", json_num(pr.t_stat_hac[j]), 1)
        jb_kv_raw(jb, ind + 2, "p_value_iid", json_num(pr.p_value_iid[j]), 1)
        jb_kv_raw(jb, ind + 2, "p_value_hac", json_num(pr.p_value_hac[j]), 0)
        jb_push(jb, jb_ind(ind + 1) + "}" + item_c)
    }
    jb_push(jb, jb_ind(ind) + "]" + c)
}

void emit_sharpe_json(struct JsonBuf scalar jb, real scalar ind, struct SharpeRes scalar sr, real scalar comma)
{
    string scalar c
    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc("sharpe") + ": {")
    jb_push(jb, jb_ind(ind + 1) + json_esc("squared_sharpe") + ": {")
    jb_kv_raw(jb, ind + 2, "k_factors", json_int(sr.k_factors), 1)
    jb_kv_raw(jb, ind + 2, "t_obs", json_int(sr.t_obs), 1)
    jb_kv_raw(jb, ind + 2, "sh2_sample", json_num(sr.sh2_sample), 1)
    jb_kv_raw(jb, ind + 2, "sh2_unbiased", sr.has_unbiased ? json_num(sr.sh2_unbiased) : "null", 1)
    jb_kv_raw(jb, ind + 2, "sharpe_sample", json_num(sr.sharpe_sample), 1)
    jb_kv_raw(jb, ind + 2, "sharpe_annualized", json_num(sr.sharpe_annualized), 1)
    jb_kv_vec(jb, ind + 2, "tangency_weights", sr.tangency_weights, 1)
    jb_kv_vec(jb, ind + 2, "mean_returns", sr.mean_returns, 1)
    jb_kv_mat(jb, ind + 2, "cov_mle", sr.cov_mle, 0)
    jb_push(jb, jb_ind(ind + 1) + "}" + (sr.has_spanning ? "," : ""))

    if (sr.has_spanning) {
        jb_push(jb, jb_ind(ind + 1) + json_esc("spanning_test") + ": {")
        jb_kv_raw(jb, ind + 2, "k1", json_int(sr.k1), 1)
        jb_kv_raw(jb, ind + 2, "k2", json_int(sr.k2), 1)
        jb_kv_raw(jb, ind + 2, "sh2_benchmark", json_num(sr.sh2_benchmark), 1)
        jb_kv_raw(jb, ind + 2, "sh2_combined", json_num(sr.sh2_combined), 1)
        jb_kv_raw(jb, ind + 2, "delta_sh2", json_num(sr.delta_sh2), 1)
        jb_kv_raw(jb, ind + 2, "grs_f_stat", json_num(sr.grs_f_stat), 1)
        jb_kv_raw(jb, ind + 2, "df1", json_int(sr.df1), 1)
        jb_kv_raw(jb, ind + 2, "df2", json_int(sr.df2), 1)
        jb_kv_raw(jb, ind + 2, "p_value", json_num(sr.grs_p_value), 1)
        jb_kv_raw(jb, ind + 2, "wald_chi2_stat", json_num(sr.wald_chi2_stat), 1)
        jb_kv_raw(jb, ind + 2, "wald_chi2_pvalue", json_num(sr.wald_chi2_pvalue), 1)
        jb_kv_vec(jb, ind + 2, "alphas", sr.alphas, 1)
        jb_kv_vec(jb, ind + 2, "alpha_se_ols", sr.alpha_se_ols, 1)
        jb_kv_vec(jb, ind + 2, "alpha_t_ols", sr.alpha_t_ols, 1)
        jb_kv_mat(jb, ind + 2, "betas", sr.betas, 0)
        jb_push(jb, jb_ind(ind + 1) + "},")

        jb_push(jb, jb_ind(ind + 1) + json_esc("hac_spanning_test") + ": {")
        jb_kv_vec(jb, ind + 2, "alpha_se_hac", sr.alpha_se_hac, 1)
        jb_kv_vec(jb, ind + 2, "alpha_t_hac", sr.alpha_t_hac, 1)
        jb_kv_vec(jb, ind + 2, "alpha_p_hac", sr.alpha_p_hac, 1)
        jb_kv_raw(jb, ind + 2, "wald_hac_stat", json_num(sr.wald_hac_stat), 1)
        jb_kv_raw(jb, ind + 2, "wald_hac_pvalue", json_num(sr.wald_hac_pvalue), 0)
        jb_push(jb, jb_ind(ind + 1) + "},")

        jb_push(jb, jb_ind(ind + 1) + json_esc("non_nested_comparison") + ": {")
        jb_kv_raw(jb, ind + 2, "sh2_a", json_num(sr.sh2_a), 1)
        jb_kv_raw(jb, ind + 2, "sh2_b", json_num(sr.sh2_b), 1)
        jb_kv_raw(jb, ind + 2, "diff_sh2", json_num(sr.diff_sh2), 1)
        jb_kv_raw(jb, ind + 2, "se_diff_iid", json_num(sr.se_diff_iid), 1)
        jb_kv_raw(jb, ind + 2, "se_diff_hac", json_num(sr.se_diff_hac), 1)
        jb_kv_raw(jb, ind + 2, "z_stat_iid", json_num(sr.z_stat_iid), 1)
        jb_kv_raw(jb, ind + 2, "z_stat_hac", json_num(sr.z_stat_hac), 1)
        jb_kv_raw(jb, ind + 2, "p_value_iid", json_num(sr.p_value_iid), 1)
        jb_kv_raw(jb, ind + 2, "p_value_hac", json_num(sr.p_value_hac), 1)
        jb_kv_raw(jb, ind + 2, "is_degenerate_nested", json_bool(sr.is_degenerate_nested), 0)
        jb_push(jb, jb_ind(ind + 1) + "}")
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

void emit_hlz_json(struct JsonBuf scalar jb, real scalar ind, string scalar key,
                   struct HlzRes scalar hz, real scalar comma)
{
    real scalar m, i
    string scalar c, item_c
    c = comma ? "," : ""
    m = hz.m_effective
    jb_push(jb, jb_ind(ind) + json_esc(key) + ": {")
    jb_kv_raw(jb, ind + 1, "m_effective", json_int(hz.m_effective), 1)
    jb_kv_raw(jb, ind + 1, "alpha", json_num(hz.alpha), 1)
    jb_kv_raw(jb, ind + 1, "c_m", json_num(hz.c_m), 1)
    jb_kv_raw(jb, ind + 1, "n_rejected_raw", json_int(hz.n_rejected_raw), 1)
    jb_kv_raw(jb, ind + 1, "n_rejected_bonferroni", json_int(hz.n_rejected_bonferroni), 1)
    jb_kv_raw(jb, ind + 1, "n_rejected_holm", json_int(hz.n_rejected_holm), 1)
    jb_kv_raw(jb, ind + 1, "n_rejected_bh", json_int(hz.n_rejected_bh), 1)
    jb_kv_raw(jb, ind + 1, "n_rejected_bhy", json_int(hz.n_rejected_bhy), 1)

    jb_push(jb, jb_ind(ind + 1) + json_esc("hurdles") + ": {")
    jb_kv_raw(jb, ind + 2, "single_test_t_hurdle", json_num(hz.single_test_t_hurdle), 1)
    jb_kv_raw(jb, ind + 2, "bonferroni_p_cutoff", json_num(hz.bonferroni_p_cutoff), 1)
    jb_kv_raw(jb, ind + 2, "bonferroni_t_hurdle", json_num(hz.bonferroni_t_hurdle), 1)
    jb_kv_raw(jb, ind + 2, "holm_min_t_hurdle", json_num(hz.holm_min_t_hurdle), 1)
    jb_kv_raw(jb, ind + 2, "bh_first_t_hurdle", json_num(hz.bh_first_t_hurdle), 1)
    jb_kv_raw(jb, ind + 2, "bhy_first_t_hurdle", json_num(hz.bhy_first_t_hurdle), 1)
    jb_kv_raw(jb, ind + 2, "bhy_median_t_hurdle", json_num(hz.bhy_median_t_hurdle), 1)
    jb_kv_raw(jb, ind + 2, "bhy_last_t_hurdle", json_num(hz.bhy_last_t_hurdle), 1)
    jb_kv_raw(jb, ind + 2, "empirical_bhy_t_hurdle", json_num(hz.empirical_bhy_t_hurdle), 0)
    jb_push(jb, jb_ind(ind + 1) + "},")

    jb_push(jb, jb_ind(ind + 1) + json_esc("tests") + ": [")
    for (i = 1; i <= m; i++) {
        item_c = (i < m) ? "," : ""
        jb_push(jb, jb_ind(ind + 2) + "{")
        jb_kv_raw(jb, ind + 3, "name", json_esc(hz.names[i]), 1)
        jb_kv_raw(jb, ind + 3, "original_index", json_int(i - 1), 1)
        jb_kv_raw(jb, ind + 3, "rank", json_int(hz.rank_of[i]), 1)
        jb_kv_raw(jb, ind + 3, "t_stat", json_num(hz.t_stats[i]), 1)
        jb_kv_raw(jb, ind + 3, "raw_p_value", json_num(hz.raw_p[i]), 1)
        jb_kv_raw(jb, ind + 3, "p_bonferroni", json_num(hz.p_bonf[i]), 1)
        jb_kv_raw(jb, ind + 3, "p_holm", json_num(hz.p_holm[i]), 1)
        jb_kv_raw(jb, ind + 3, "p_bh", json_num(hz.p_bh[i]), 1)
        jb_kv_raw(jb, ind + 3, "p_bhy", json_num(hz.p_bhy[i]), 1)
        jb_kv_raw(jb, ind + 3, "reject_bonferroni", json_bool(hz.rej_bonf[i]), 1)
        jb_kv_raw(jb, ind + 3, "reject_holm", json_bool(hz.rej_holm[i]), 1)
        jb_kv_raw(jb, ind + 3, "reject_bh", json_bool(hz.rej_bh[i]), 1)
        jb_kv_raw(jb, ind + 3, "reject_bhy", json_bool(hz.rej_bhy[i]), 0)
        jb_push(jb, jb_ind(ind + 2) + "}" + item_c)
    }
    jb_push(jb, jb_ind(ind + 1) + "]")
    jb_push(jb, jb_ind(ind) + "}" + c)
}

void emit_three_pass_json(struct JsonBuf scalar jb, real scalar ind,
                          struct ThreePassRes scalar gx, real scalar comma)
{
    real scalar n_c, d
    string scalar c, item_c
    c = comma ? "," : ""
    n_c = rows(gx.cand_names)
    jb_push(jb, jb_ind(ind) + json_esc("three_pass") + ": {")
    jb_kv_raw(jb, ind + 1, "n_factors", json_int(gx.n_factors), 1)
    jb_kv_vec(jb, ind + 1, "latent_risk_premia", gx.latent_risk_premia, 1)
    jb_kv_raw(jb, ind + 1, "zero_beta_rate", gx.has_zero_beta ? json_num(gx.zero_beta_rate) : "null", 1)
    jb_kv_vec(jb, ind + 1, "risk_premia", gx.risk_premia, 1)
    jb_kv_raw(jb, ind + 1, "cross_sectional_r2", json_num(gx.cross_sectional_r2), 1)
    jb_kv_raw(jb, ind + 1, "pca_total_r2", json_num(gx.pca_total_r2), 1)

    jb_push(jb, jb_ind(ind + 1) + json_esc("diagnostics") + ": [")
    for (d = 1; d <= n_c; d++) {
        item_c = (d < n_c) ? "," : ""
        jb_push(jb, jb_ind(ind + 2) + "{")
        jb_kv_raw(jb, ind + 3, "name", json_esc(gx.cand_names[d]), 1)
        jb_kv_raw(jb, ind + 3, "risk_premium", json_num(gx.risk_premia[d]), 1)
        jb_kv_raw(jb, ind + 3, "std_error_iid", json_num(gx.se_iid[d]), 1)
        jb_kv_raw(jb, ind + 3, "std_error_hac", json_num(gx.se_hac[d]), 1)
        jb_kv_raw(jb, ind + 3, "t_stat_iid", json_num(gx.t_iid[d]), 1)
        jb_kv_raw(jb, ind + 3, "t_stat_hac", json_num(gx.t_hac[d]), 1)
        jb_kv_raw(jb, ind + 3, "p_value_iid", json_num(gx.p_iid[d]), 1)
        jb_kv_raw(jb, ind + 3, "p_value_hac", json_num(gx.p_hac[d]), 1)
        jb_kv_vec(jb, ind + 3, "eta", gx.eta[d, .]', 1)
        jb_kv_raw(jb, ind + 3, "r_squared", json_num(gx.r_squared[d]), 1)
        jb_kv_raw(jb, ind + 3, "weak_f_stat", json_num(gx.weak_f_stat[d]), 1)
        jb_kv_raw(jb, ind + 3, "weak_f_pvalue", json_num(gx.weak_f_pvalue[d]), 1)
        jb_kv_raw(jb, ind + 3, "is_weak_warning", json_bool(gx.is_weak_warning[d]), 1)
        jb_kv_raw(jb, ind + 3, "measurement_error_var", json_num(gx.measurement_error_var[d]), 0)
        jb_push(jb, jb_ind(ind + 2) + "}" + item_c)
    }
    jb_push(jb, jb_ind(ind + 1) + "],")
    jb_kv_mat(jb, ind + 1, "cov_iid", gx.cov_iid, 1)
    jb_kv_mat(jb, ind + 1, "cov_hac", gx.cov_hac, 0)
    jb_push(jb, jb_ind(ind) + "}" + c)
}

void emit_pipeline_results_body(struct JsonBuf scalar jb, real scalar ind,
                                real scalar n_chars, struct PipelineOut scalar out)
{
    jb_kv_raw(jb, ind, "n_characteristics", json_int(n_chars), 1)
    emit_pca_json(jb, ind, out.pca, 1)
    emit_ipca_json(jb, ind, "ipca_restricted", out.ipca_r, 1)
    emit_ipca_json(jb, ind, "ipca_unrestricted", out.ipca_u, 1)
    emit_premia_json(jb, ind, out.premia, 1)
    emit_sharpe_json(jb, ind, out.sharpe, 1)
    emit_hlz_json(jb, ind, "hlz_asset_means", out.hlz_assets, 1)
    emit_three_pass_json(jb, ind, out.three_pass, 0)
}

void emit_stage_ms_json(struct JsonBuf scalar jb, real scalar ind,
                        string scalar key, real rowvector stg, real scalar comma)
{
    string scalar c
    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc(key) + ": {")
    jb_kv_raw(jb, ind + 1, "pca_ms", json_num(stg[1]), 1)
    jb_kv_raw(jb, ind + 1, "managed_ms", json_num(stg[2]), 1)
    jb_kv_raw(jb, ind + 1, "ipca_restricted_ms", json_num(stg[3]), 1)
    jb_kv_raw(jb, ind + 1, "ipca_unrestricted_ms", json_num(stg[4]), 1)
    jb_kv_raw(jb, ind + 1, "premia_ms", json_num(stg[5]), 1)
    jb_kv_raw(jb, ind + 1, "sharpe_ms", json_num(stg[6]), 1)
    jb_kv_raw(jb, ind + 1, "hlz_ms", json_num(stg[7]), 1)
    jb_kv_raw(jb, ind + 1, "three_pass_ms", json_num(stg[8]), 0)
    jb_push(jb, jb_ind(ind) + "}" + c)
}

void prep_pass2_stata(struct PanelData scalar pd, struct ThreePassRes scalar gx)
{
    real colvector rbar
    real scalar j
    rbar = rowsum(pd.returns) / pd.n_periods
    (void) st_addvar("double", "r_bar")
    st_store(., "r_bar", rbar)
    for (j = 1; j <= cols(gx.beta_hat); j++) {
        (void) st_addvar("double", sprintf("beta_%g", j))
        st_store(., sprintf("beta_%g", j), gx.beta_hat[., j])
    }
}

void prep_pass3_stata(struct PanelData scalar pd,
                      struct WideMatData scalar cand,
                      struct ThreePassRes scalar gx,
                      struct PcaRes scalar pca)
{
    real matrix gbar
    real scalar d, j
    gbar = cand.mat :- (rowsum(cand.mat) / pd.n_periods)
    for (d = 1; d <= rows(gbar); d++) {
        (void) st_addvar("double", sprintf("g_%g", d))
        st_store(., sprintf("g_%g", d), gbar[d, .]')
    }
    for (j = 1; j <= rows(gx.v_hat); j++) {
        (void) st_addvar("double", sprintf("v_%g", j))
        st_store(., sprintf("v_%g", j), gx.v_hat[j, .]')
    }
    for (j = 1; j <= rows(pca.factors); j++) {
        (void) st_addvar("double", sprintf("f_raw_%g", j))
        st_store(., sprintf("f_raw_%g", j), pca.factors[j, .]')
    }
}

void check_pcamat_stata(struct PanelData scalar pd)
{
    real matrix ev
    struct PcaRes scalar p1
    ev = st_matrix("_pcamat_ev")
    p1 = asymptotic_pca_mata(pd.returns, 5, 1, 0)
    st_numscalar("_f_chk_pcamat", max(abs(ev[1, 1..5]' - p1.eigenvalues)))
}

void check_pass2_stata(struct ThreePassRes scalar gx)
{
    real colvector b
    b = st_matrix("e(b)")'
    st_numscalar("_f_chk_pass2", max(abs(b - gx.latent_risk_premia)))
}

void check_pass3_row(real scalar d, struct ThreePassRes scalar gx)
{
    real rowvector b_p3
    real scalar d_eta, d_r2
    b_p3 = st_matrix("e(b)")
    d_eta = max(abs(b_p3 - gx.eta[d, .]))
    d_r2 = abs(st_numscalar("e(r2)") - gx.r_squared[d])
    st_numscalar("_f_p3_step", max((d_eta, d_r2)))
}

end
}

* ---------------------------------------------------------------------------
* 1. Parity Run: parity.csv + parity_factors.csv (timed with timer 1)
* ---------------------------------------------------------------------------
display as text "[run] parity.csv (`_data_dir'/parity.csv) ..."
timer on 1
timer on 11
import delimited using "`_data_dir'/parity.csv", clear
sort period asset_id
mata: _par_pd = extract_long_panel_from_stata()

import delimited using "`_data_dir'/parity_factors.csv", clear varnames(1)
mata: _par_cand = extract_wide_from_stata()
timer off 11

timer on 12
mata:
    _par_out = run_long_pipeline_mata(_par_pd, _par_cand, 5, 0.05)
end
timer off 12
timer off 1

quietly timer list 1
local _parity_ms = r(t1) * 1000
quietly timer list 11
local _parity_load_ms = r(t11) * 1000
quietly timer list 12
local _parity_compute_ms = r(t12) * 1000
display as text "  parity: load=" %8.2f `_parity_load_ms' " ms | compute=" %8.2f `_parity_compute_ms' " ms | total=" %8.2f `_parity_ms' " ms"

* ---------------------------------------------------------------------------
* 1b. Built-in Stata Command Cross-Checks on Parity (pcamat, regress, newey)
* ---------------------------------------------------------------------------
mata:
    _r_tilde_ts = _par_pd.returns :- (rowsum(_par_pd.returns) / _par_pd.n_periods)
    _omega_gx = (_r_tilde_ts * _r_tilde_ts') / (_par_pd.n_assets * _par_pd.n_periods)
    _omega_gx = 0.5 * (_omega_gx + _omega_gx')
    st_matrix("_st_omega_gx", _omega_gx)
    st_matrixrowstripe("_st_omega_gx", (J(_par_pd.n_assets, 1, ""), _par_pd.asset_ids))
    st_matrixcolstripe("_st_omega_gx", (J(_par_pd.n_assets, 1, ""), _par_pd.asset_ids))
    st_numscalar("_f_par_na", _par_pd.n_assets)
    st_numscalar("_f_par_nt", _par_pd.n_periods)
    st_numscalar("_f_par_nc", rows(_par_cand.mat))
end
local _par_na = scalar(_f_par_na)
local _par_nt = scalar(_f_par_nt)
local _par_nc = scalar(_f_par_nc)

quietly pcamat _st_omega_gx, n(`_par_nt') components(5) covariance
matrix _pcamat_ev = e(Ev)
mata: check_pcamat_stata(_par_pd)

* Cross-check Pass 2 cross-sectional OLS via Stata `regress r_bar beta_*, nocons`
quietly {
    clear
    set obs `_par_na'
}
mata: prep_pass2_stata(_par_pd, _par_out.three_pass)
quietly regress r_bar beta_1-beta_5, nocons
mata: check_pass2_stata(_par_out.three_pass)

* Cross-check Pass 3 time-series OLS + HAC via Stata `regress` and `newey`
quietly {
    clear
    set obs `_par_nt'
    gen long t_idx = _n
    tsset t_idx
}
mata: prep_pass3_stata(_par_pd, _par_cand, _par_out.three_pass, _par_out.pca)
local _pass3_maxdiff = 0
forvalues _d = 1/`_par_nc' {
    quietly regress g_`_d' v_*, nocons
    mata: check_pass3_row(`_d', _par_out.three_pass)
    if scalar(_f_p3_step) > `_pass3_maxdiff' {
        local _pass3_maxdiff = scalar(_f_p3_step)
    }
}
scalar _f_chk_pass3 = `_pass3_maxdiff'

* Cross-check Newey-West lag(4) SEs on PCA factor 1 (adjusting Stata small-sample T/(T-1) to 1/T)
local _nw_lag = floor(4 * (`_par_nt' / 100)^(2/9))
quietly newey f_raw_1, lag(`_nw_lag')
local _newey_se_1t = _se[_cons] * sqrt((`_par_nt' - 1) / `_par_nt')
mata: st_numscalar("_f_chk_newey", abs(`_newey_se_1t' - _par_out.premia.se_hac[1]))
display as text "  builtin cross-checks: pcamat=" %9.2e scalar(_f_chk_pcamat) ///
    " | pass2_reg=" %9.2e scalar(_f_chk_pass2) ///
    " | pass3_reg=" %9.2e scalar(_f_chk_pass3) ///
    " | newey=" %9.2e scalar(_f_chk_newey)

* ---------------------------------------------------------------------------
* 2. Scale Benchmark: scale.csv + scale_factors.csv (timed with timer 2)
* ---------------------------------------------------------------------------
display as text "[run] scale.csv (`_data_dir'/scale.csv) ..."
timer on 21
import delimited using "`_data_dir'/scale.csv", clear
sort period asset_id
mata: _scl_pd = extract_long_panel_from_stata()

import delimited using "`_data_dir'/scale_factors.csv", clear varnames(1)
mata: _scl_cand = extract_wide_from_stata()
timer off 21

quietly timer list 21
local _scale_load_ms = r(t21) * 1000
mata:
    st_numscalar("_f_scl_n", _scl_pd.n_assets * _scl_pd.n_periods)
    st_numscalar("_f_scl_na", _scl_pd.n_assets)
    st_numscalar("_f_scl_nt", _scl_pd.n_periods)
    st_numscalar("_f_scl_nc", rows(_scl_cand.mat))
end
local _scale_n = scalar(_f_scl_n)
local _scale_na = scalar(_f_scl_na)
local _scale_nt = scalar(_f_scl_nt)

* Cold compute run (matches bench_python.py cold_compute_ms)
timer clear 22
timer on 22
mata: _scl_out = run_long_pipeline_mata(_scl_pd, _scl_cand, 5, 0.05)
timer off 22
quietly timer list 22
local _scale_cold_compute_ms = r(t22) * 1000
local _scale_cold_total_ms = `_scale_load_ms' + `_scale_cold_compute_ms'

* Warm runs (up to 3 runs; cleanly cap if single run > 15s or total elapsed > 45s)
mata:
    _scl_runs = J(0, 1, 0.0)
    _scl_stg_mat = J(8, 0, 0.0)
end
local _scale_note ""

timer clear 2
timer on 2
mata: _scl_out = run_long_pipeline_mata(_scl_pd, _scl_cand, 5, 0.05)
timer off 2
quietly timer list 2
local _r1_ms = r(t2) * 1000
mata:
    _scl_runs = _scl_runs \ `_r1_ms'
    _scl_stg_mat = (_scl_stg_mat, _scl_out.stage_ms')
end

local _max_scale_runs = 3
if `_r1_ms' > 15000 {
    local _max_scale_runs = 1
    local _scale_note "Capped at 1 warm scale iteration (single run exceeded 15000 ms to stay under 60s timeout)"
}

if `_max_scale_runs' > 1 {
    forvalues _ri = 2/`_max_scale_runs' {
        timer off 99
        quietly timer list 99
        local _el_s = r(t99)
        timer on 99
        if `_el_s' > 45 {
            local _scale_note "Capped warm scale iterations at `=`_ri' - 1' to stay under 60s timeout"
            continue, break
        }
        timer clear 2
        timer on 2
        mata: _scl_out = run_long_pipeline_mata(_scl_pd, _scl_cand, 5, 0.05)
        timer off 2
        quietly timer list 2
        local _ri_ms = r(t2) * 1000
        mata: _scl_runs = _scl_runs \ `_ri_ms'; _scl_stg_mat = (_scl_stg_mat, _scl_out.stage_ms')
    }
}

mata:
    _scl_ms_med = median_col(_scl_runs)
    _scl_stg_med = J(1, 8, 0.0)
    for (_si = 1; _si <= 8; _si++) {
        _scl_stg_med[_si] = median_col(_scl_stg_mat[_si, .]')
    }
    st_numscalar("_f_scl_med", _scl_ms_med)
    st_numscalar("_f_scl_min", min(_scl_runs))
    st_numscalar("_f_scl_max", max(_scl_runs))
    /* Free heavy scale panel buffers */
    _scl_pd.returns = J(0, 0, 0.0)
    _scl_pd.z_by_t = J(0, 0, 0.0)
end
local _scale_ms_median = scalar(_f_scl_med)
display as text "  scale (N=`_scale_na', T=`_scale_nt'): load=" %8.2f `_scale_load_ms' ///
    " ms | warm_median=" %8.2f `_scale_ms_median' " ms"

* ---------------------------------------------------------------------------
* 3. Factor Zoo Parity (parity_zoo.csv & scale_zoo.csv)
* ---------------------------------------------------------------------------
display as text "[run] parity_zoo.csv & scale_zoo.csv ..."
timer clear 31
timer on 31
import delimited using "`_data_dir'/parity_zoo.csv", clear varnames(1)
mata:
    _pz_names = st_sdata(., 1)
    _pz_t = st_data(., 2)
    _pz_hlz = evaluate_hlz_mata(_pz_names, _pz_t, 0.05)
end
timer off 31
quietly timer list 31
local _pz_ms = r(t31) * 1000

timer clear 32
timer on 32
import delimited using "`_data_dir'/scale_zoo.csv", clear varnames(1)
mata:
    _sz_names = st_sdata(., 1)
    _sz_t = st_data(., 2)
    _sz_hlz = evaluate_hlz_mata(_sz_names, _sz_t, 0.05)
end
timer off 32
quietly timer list 32
local _sz_ms = r(t32) * 1000

* ---------------------------------------------------------------------------
* 4. Pure Real Empirical Panel: real_acm_term_premia.csv (N=10, T=785, K=3)
* ---------------------------------------------------------------------------
display as text "[run] real_acm_term_premia.csv ..."
timer clear 41
timer on 41
import delimited using "`_data_dir'/real_acm_term_premia.csv", clear varnames(1)
mata: _acm_wd = extract_wide_from_stata()
timer off 41
quietly timer list 41
local _acm_load_ms = r(t41) * 1000

timer clear 42
timer on 42
mata:
    _acm_pca = asymptotic_pca_mata(_acm_wd.mat, 3, 0, 3)
    _acm_premia = pca_factor_premia_mata(_acm_pca.factors)
    _acm_sharpe = sharpe_suite_mata(_acm_pca.factors, 12.0)
    _acm_hlz = asset_means_hlz_mata(_acm_wd.mat, _acm_wd.row_ids, 0.05)
    _acm_nt_tot = rows(_acm_wd.mat) * cols(_acm_wd.mat)
    _acm_gram = (_acm_wd.mat * _acm_wd.mat') / _acm_nt_tot
    _acm_gram = 0.5 * (_acm_gram + _acm_gram')
    _acm_ev_all = .
    _acm_evals_row = .
    symeigensystem(_acm_gram, _acm_ev_all, _acm_evals_row)
    _acm_full_evals = _acm_evals_row'
end
timer off 42
quietly timer list 42
local _acm_compute_ms = r(t42) * 1000

timer off 99
quietly timer list 99
local _total_ms = r(t99) * 1000

* ---------------------------------------------------------------------------
* 5. Build JSON Payload in Mata & Write via Stata `file open` / `file write`
* ---------------------------------------------------------------------------
local _stata_ver "`c(stata_version)'"

mata:
    _jb_all = JsonBuf()
    jb_init(_jb_all)
    jb_push(_jb_all, "{")
    jb_kv_raw(_jb_all, 1, "engine", json_esc("StataNow 19.5 SE"), 1)
    jb_kv_raw(_jb_all, 1, "stata_version", json_esc("`_stata_ver'"), 1)
    jb_kv_raw(_jb_all, 1, "stata_edition", json_esc("SE"), 1)
    jb_kv_raw(_jb_all, 1, "parity_ms", json_num(`_parity_ms'), 1)
    jb_kv_raw(_jb_all, 1, "parity_load_ms", json_num(`_parity_load_ms'), 1)
    jb_kv_raw(_jb_all, 1, "parity_compute_ms", json_num(`_parity_compute_ms'), 1)
    jb_kv_raw(_jb_all, 1, "parity_n_assets", json_int(_par_pd.n_assets), 1)
    jb_kv_raw(_jb_all, 1, "parity_n_periods", json_int(_par_pd.n_periods), 1)
    jb_kv_raw(_jb_all, 1, "parity_n_chars", json_int(_par_pd.n_chars), 1)
    jb_kv_raw(_jb_all, 1, "parity_n_candidates", json_int(rows(_par_cand.mat)), 1)
    emit_stage_ms_json(_jb_all, 1, "parity_stage_ms", _par_out.stage_ms, 1)

    jb_kv_raw(_jb_all, 1, "scale_ms_median", json_num(`_scale_ms_median'), 1)
    jb_kv_raw(_jb_all, 1, "scale_load_ms", json_num(`_scale_load_ms'), 1)
    jb_kv_raw(_jb_all, 1, "scale_cold_compute_ms", json_num(`_scale_cold_compute_ms'), 1)
    jb_kv_raw(_jb_all, 1, "scale_cold_total_ms", json_num(`_scale_cold_total_ms'), 1)
    jb_kv_vec(_jb_all, 1, "scale_runs_ms", _scl_runs, 1)
    jb_kv_raw(_jb_all, 1, "scale_min_ms", json_num(min(_scl_runs)), 1)
    jb_kv_raw(_jb_all, 1, "scale_max_ms", json_num(max(_scl_runs)), 1)
    emit_stage_ms_json(_jb_all, 1, "scale_stage_medians_ms", _scl_stg_med, 1)
    jb_kv_raw(_jb_all, 1, "scale_n", json_int(`_scale_n'), 1)
    jb_kv_raw(_jb_all, 1, "scale_n_assets", json_int(`_scale_na'), 1)
    jb_kv_raw(_jb_all, 1, "scale_n_periods", json_int(`_scale_nt'), 1)
    jb_kv_raw(_jb_all, 1, "scale_runs", json_int(rows(_scl_runs)), 1)
    if (st_local("_scale_note") != "") {
        jb_kv_raw(_jb_all, 1, "scale_note", json_esc(st_local("_scale_note")), 1)
    }
    else {
        jb_kv_raw(_jb_all, 1, "scale_note", "null", 1)
    }

    jb_push(_jb_all, "  " + json_esc("stata_builtin_checks") + ": {")
    jb_kv_raw(_jb_all, 2, "pcamat_max_eig_diff", json_num(st_numscalar("_f_chk_pcamat")), 1)
    jb_kv_raw(_jb_all, 2, "pass2_regress_max_diff", json_num(st_numscalar("_f_chk_pass2")), 1)
    jb_kv_raw(_jb_all, 2, "pass3_regress_max_diff", json_num(st_numscalar("_f_chk_pass3")), 1)
    jb_kv_raw(_jb_all, 2, "newey_lag4_se_diff", json_num(st_numscalar("_f_chk_newey")), 0)
    jb_push(_jb_all, "  },")

    jb_push(_jb_all, "  " + json_esc("parity_metrics") + ": {")
    emit_pipeline_results_body(_jb_all, 2, _par_pd.n_chars, _par_out)
    jb_push(_jb_all, "  },")

    jb_push(_jb_all, "  " + json_esc("scale_metrics") + ": {")
    emit_pipeline_results_body(_jb_all, 2, _scl_pd.n_chars, _scl_out)
    jb_push(_jb_all, "  },")

    jb_push(_jb_all, "  " + json_esc("parity_zoo") + ": {")
    jb_kv_raw(_jb_all, 2, "dataset", json_esc("parity_zoo"), 1)
    jb_kv_raw(_jb_all, 2, "m", json_int(_pz_hlz.m_effective), 1)
    jb_kv_raw(_jb_all, 2, "elapsed_ms", json_num(`_pz_ms'), 1)
    emit_hlz_json(_jb_all, 2, "hlz", _pz_hlz, 0)
    jb_push(_jb_all, "  },")

    jb_push(_jb_all, "  " + json_esc("scale_zoo") + ": {")
    jb_kv_raw(_jb_all, 2, "dataset", json_esc("scale_zoo"), 1)
    jb_kv_raw(_jb_all, 2, "m", json_int(_sz_hlz.m_effective), 1)
    jb_kv_raw(_jb_all, 2, "elapsed_ms", json_num(`_sz_ms'), 1)
    emit_hlz_json(_jb_all, 2, "hlz", _sz_hlz, 0)
    jb_push(_jb_all, "  },")

    jb_push(_jb_all, "  " + json_esc("real_acm") + ": {")
    jb_kv_raw(_jb_all, 2, "dataset", json_esc("real_acm_term_premia"), 1)
    jb_kv_raw(_jb_all, 2, "n_assets", json_int(rows(_acm_wd.mat)), 1)
    jb_kv_raw(_jb_all, 2, "n_periods", json_int(cols(_acm_wd.mat)), 1)
    jb_kv_raw(_jb_all, 2, "k", json_int(3), 1)
    jb_kv_raw(_jb_all, 2, "k_max_ic", json_int(3), 1)
    jb_kv_vec(_jb_all, 2, "full_eigenvalues", _acm_full_evals, 1)
    jb_kv_raw(_jb_all, 2, "load_ms", json_num(`_acm_load_ms'), 1)
    jb_kv_raw(_jb_all, 2, "compute_ms", json_num(`_acm_compute_ms'), 1)
    jb_push(_jb_all, "    " + json_esc("results") + ": {")
    emit_pca_json(_jb_all, 3, _acm_pca, 1)
    emit_premia_json(_jb_all, 3, _acm_premia, 1)
    emit_sharpe_json(_jb_all, 3, _acm_sharpe, 1)
    emit_hlz_json(_jb_all, 3, "hlz_asset_means", _acm_hlz, 0)
    jb_push(_jb_all, "    }")
    jb_push(_jb_all, "  },")

    jb_kv_raw(_jb_all, 1, "total_elapsed_ms", json_num(`_total_ms'), 0)
    jb_push(_jb_all, "}")
    st_numscalar("_f_nlines", _jb_all.n)
end

capture file close fh
quietly {
    file open fh using "`_out_json'", write replace
    local _nlines = scalar(_f_nlines)
    forvalues _li = 1/`_nlines' {
        mata: st_local("_jline", _jb_all.lines[`_li'])
        file write fh `"`_jline'"' _n
    }
    file close fh
}
confirm file "`_out_json'"
display as text "Wrote `_out_json' (`_nlines' lines, parity_ms=`_parity_ms', scale_ms_median=`_scale_ms_median', total=`_total_ms' ms)"

exit, clear
