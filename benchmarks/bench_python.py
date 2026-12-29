#!/usr/bin/env python3
"""Independent, vectorized NumPy/SciPy reference oracle and benchmark for factor-rs.

Implements:
  1. Connor-Korajczyk (1986) asymptotic PCA + Bai-Ng (2002) & Ahn-Horenstein (2013)
  2. Kelly-Pruitt-Su (2019) Instrumented PCA (IPCA) via ALS (restricted & unrestricted)
  3. Giglio-Xiu (2021) 3-Pass omitted-factor-robust risk premia estimator
  4. Harvey-Liu-Zhu (2016) Bonferroni / Holm / BH / BHY multiple testing & t-hurdles
  5. Barillas-Shanken (2017) squared Sharpe, GRS spanning, HAC spanning & BKRS (2020)

Runs on parity.csv, scale.csv, standalone factor-zoo CSVs, and pure-real
real_acm_term_premia.csv. Measures load_ms, cold_compute_ms, warm median_ms (of 3
runs), per-estimator warm median ms, and peak RSS MB via resource.getrusage.
Writes JSON to benchmarks/python_results.json.
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg as sp_linalg
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
OUT_PATH = REPO_ROOT / "benchmarks" / "python_results.json"


def peak_rss_mb() -> float:
    """Return peak resident set size in MiB (Linux reports KiB; macOS bytes)."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def sign_normalize_columns(q: np.ndarray) -> np.ndarray:
    """Deterministic eigenvector sign normalization matching largest-abs entry >= 0."""
    q_out = q.copy()
    for col in range(q_out.shape[1]):
        abs_col = np.abs(q_out[:, col])
        max_abs = float(abs_col.max())
        # Tie-break within 1e-12 by smallest row index.
        idx = int(np.flatnonzero(abs_col >= max_abs - 1e-12)[0])
        if q_out[idx, col] < 0.0:
            q_out[:, col] = -q_out[:, col]
    return q_out


def newey_west_default_lags(t_obs: int) -> int:
    if t_obs <= 1:
        return 0
    return min(math.floor(4.0 * ((t_obs / 100.0) ** (2.0 / 9.0))), t_obs - 1)


def newey_west_cov(psi: np.ndarray, demean: bool = False, max_lags: int | None = None) -> np.ndarray:
    """Vectorized Bartlett-kernel Newey-West (1987) long-run covariance for D x T matrix."""
    _, t_obs = psi.shape
    work = psi - psi.mean(axis=1, keepdims=True) if demean else psi
    lags = newey_west_default_lags(t_obs) if max_lags is None else min(max_lags, t_obs - 1)
    inv_t = 1.0 / float(t_obs)
    omega = (work @ work.T) * inv_t
    for lag in range(1, lags + 1):
        weight = 1.0 - float(lag) / float(lags + 1)
        gamma_l = (work[:, lag:] @ work[:, :-lag].T) * inv_t
        omega += weight * (gamma_l + gamma_l.T)
    return 0.5 * (omega + omega.T)


def load_long_panel(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Load balanced long equity panel CSV into returns (N, T) and characteristics (T, N, L)."""
    df = pd.read_csv(path)
    char_cols = [c for c in df.columns if c not in ("asset_id", "period", "ret")]
    asset_ids = sorted(df["asset_id"].astype(str).unique().tolist())
    periods = sorted(df["period"].astype(str).unique().tolist())
    n_assets = len(asset_ids)
    n_periods = len(periods)
    n_chars = len(char_cols)

    df_sorted = df.sort_values(["asset_id", "period"]).reset_index(drop=True)
    returns = df_sorted["ret"].to_numpy(dtype=np.float64).reshape(n_assets, n_periods)
    z_raw = df_sorted[char_cols].to_numpy(dtype=np.float64).reshape(n_assets, n_periods, n_chars)
    chars = np.ascontiguousarray(np.transpose(z_raw, (1, 0, 2)))  # (T, N, L)
    return returns, chars, asset_ids, periods, char_cols


def load_wide_matrix(path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Load wide numeric matrix CSV skipping leading non-numeric identifier column(s)."""
    df = pd.read_csv(path)
    skip = 0
    while skip < df.shape[1]:
        if pd.api.types.is_numeric_dtype(df.iloc[:, skip]):
            break
        skip += 1
    row_ids = df.iloc[:, 0].astype(str).tolist() if skip > 0 else [f"ROW_{i+1}" for i in range(len(df))]
    col_ids = [str(c) for c in df.columns[skip:]]
    mat = df.iloc[:, skip:].to_numpy(dtype=np.float64)
    return mat, row_ids, col_ids


def load_hlz_csv(path: Path) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(path)
    names = df.iloc[:, 0].astype(str).tolist()
    t_stats = df.iloc[:, 1].to_numpy(dtype=np.float64)
    return names, t_stats


def asymptotic_pca(
    returns: np.ndarray,
    k: int,
    demean: str = "none",
    k_max_ic: int | None = None,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Connor-Korajczyk (1986) asymptotic PCA using np.linalg.eigh."""
    n_assets, n_periods = returns.shape
    if demean == "none":
        r_tilde = returns
    elif demean == "ts":
        r_tilde = returns - returns.mean(axis=1, keepdims=True)
    elif demean == "cs":
        r_tilde = returns - returns.mean(axis=0, keepdims=True)
    elif demean == "double":
        r_tilde = (
            returns
            - returns.mean(axis=1, keepdims=True)
            - returns.mean(axis=0, keepdims=True)
            + returns.mean()
        )
    else:
        raise ValueError(f"Unknown demean mode: {demean}")

    nt = float(n_assets * n_periods)
    tss = float(np.sum(r_tilde * r_tilde))
    total_var = tss / nt

    if n_periods <= n_assets:
        dual_form = "small_t"
        omega = (r_tilde.T @ r_tilde) / nt
        evals_asc, evecs_asc = np.linalg.eigh(omega)
        evals = evals_asc[::-1]
        evecs = sign_normalize_columns(evecs_asc[:, ::-1])
        evals = np.where((evals < 0.0) & (evals > -1e-12), 0.0, evals)
        u_k = evecs[:, :k]
        sqrt_t = math.sqrt(float(n_periods))
        factors = sqrt_t * u_k.T
        loadings = (r_tilde @ u_k) / sqrt_t
    else:
        dual_form = "small_n"
        omega = (r_tilde @ r_tilde.T) / nt
        evals_asc, evecs_asc = np.linalg.eigh(omega)
        evals = evals_asc[::-1]
        evecs = sign_normalize_columns(evecs_asc[:, ::-1])
        evals = np.where((evals < 0.0) & (evals > -1e-12), 0.0, evals)
        v_k = evecs[:, :k]
        sqrt_n = math.sqrt(float(n_assets))
        s = np.sqrt(evals[:k])
        loadings = (sqrt_n * v_k) * s[None, :]
        factors = ((v_k.T @ r_tilde) / sqrt_n) / s[:, None]

    top_evals = evals[:k]
    evr = np.clip(top_evals / total_var, 0.0, 1.0)
    cvr = np.minimum(np.cumsum(evr), 1.0)

    resid = r_tilde - loadings @ factors
    rss = float(np.sum(resid * resid))
    total_r2 = 1.0 - rss / tss
    sigma_sq_hat = rss / nt

    tss_i = np.sum(r_tilde * r_tilde, axis=1)
    rss_i = np.sum(resid * resid, axis=1)
    asset_r2 = np.where(tss_i > 0.0, 1.0 - rss_i / tss_i, 0.0)

    out: dict[str, object] = {
        "n_assets": n_assets,
        "n_periods": n_periods,
        "k": k,
        "dual_form": dual_form,
        "eigenvalues": top_evals.tolist(),
        "explained_variance_ratio": evr.tolist(),
        "cumulative_variance_ratio": cvr.tolist(),
        "total_r2": float(total_r2),
        "sigma_sq_hat": float(sigma_sq_hat),
        "loadings": loadings.tolist(),
        "factors": factors.tolist(),
        "asset_r2": asset_r2.tolist(),
    }

    if k_max_ic is not None:
        v_all = np.empty(k_max_ic + 2, dtype=np.float64)
        rem = total_var
        v_all[0] = max(rem, 1e-300)
        for idx in range(k_max_ic + 1):
            rem = max(rem - max(float(evals[idx]), 0.0), 1e-300)
            v_all[idx + 1] = rem
        mse_by_k = v_all[: k_max_ic + 1]
        sigma_sq = float(mse_by_k[k_max_ic])

        nf, tf = float(n_assets), float(n_periods)
        c_nt_sq = min(nf, tf)
        g1 = ((nf + tf) / (nf * tf)) * math.log((nf * tf) / (nf + tf))
        g2 = ((nf + tf) / (nf * tf)) * math.log(c_nt_sq)
        g3 = math.log(c_nt_sq) / c_nt_sq
        ks = np.arange(k_max_ic + 1, dtype=np.float64)
        ln_v = np.log(mse_by_k)

        ic_p1 = ln_v + ks * g1
        ic_p2 = ln_v + ks * g2
        ic_p3 = ln_v + ks * g3
        pc_p1 = mse_by_k + ks * sigma_sq * g1
        pc_p2 = mse_by_k + ks * sigma_sq * g2
        pc_p3 = mse_by_k + ks * sigma_sq * g3

        mu_k = np.maximum(evals[:k_max_ic], 0.0)
        mu_next = np.maximum(evals[1 : k_max_ic + 1], 1e-300)
        er_ratio = mu_k / mu_next
        num = np.log(1.0 + mu_k / v_all[1 : k_max_ic + 1])
        den = np.maximum(np.log(1.0 + np.maximum(evals[1 : k_max_ic + 1], 0.0) / v_all[2 : k_max_ic + 2]), 1e-300)
        gr_ratio = num / den

        out["information_criteria"] = {
            "k_max": k_max_ic,
            "k_opt_ic1": int(np.argmin(ic_p1)),
            "k_opt_ic2": int(np.argmin(ic_p2)),
            "k_opt_ic3": int(np.argmin(ic_p3)),
            "k_opt_er": int(np.argmax(er_ratio) + 1),
            "k_opt_gr": int(np.argmax(gr_ratio) + 1),
            "mse_by_k": mse_by_k.tolist(),
            "ic_p1": ic_p1.tolist(),
            "ic_p2": ic_p2.tolist(),
            "ic_p3": ic_p3.tolist(),
            "pc_p1": pc_p1.tolist(),
            "pc_p2": pc_p2.tolist(),
            "pc_p3": pc_p3.tolist(),
            "er_ratio": er_ratio.tolist(),
            "gr_ratio": gr_ratio.tolist(),
        }

    return out, factors, loadings


def pca_factor_premia_inference(factors: np.ndarray) -> list[dict[str, object]]:
    k, t_obs = factors.shape
    omega_hac = newey_west_cov(factors, demean=True)
    means = factors.mean(axis=1)
    se_iid = factors.std(axis=1, ddof=1) / math.sqrt(float(t_obs))
    se_hac = np.sqrt(np.maximum(np.diag(omega_hac), 0.0) / float(t_obs))

    out: list[dict[str, object]] = []
    for j in range(k):
        t_iid = float(means[j] / se_iid[j]) if se_iid[j] > 1e-15 else 0.0
        p_iid = float(2.0 * sp_stats.t.sf(abs(t_iid), df=t_obs - 1)) if se_iid[j] > 1e-15 else 1.0
        t_hac = float(means[j] / se_hac[j]) if se_hac[j] > 1e-15 else 0.0
        p_hac = float(2.0 * sp_stats.norm.sf(abs(t_hac))) if se_hac[j] > 1e-15 else 1.0
        out.append(
            {
                "factor_index": j,
                "mean": float(means[j]),
                "se_iid": float(se_iid[j]),
                "se_hac": float(se_hac[j]),
                "t_stat_iid": t_iid,
                "t_stat_hac": t_hac,
                "p_value_iid": p_iid,
                "p_value_hac": p_hac,
            }
        )
    return out


def build_managed_portfolios(
    returns: np.ndarray, chars: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Vectorized managed portfolio sufficient statistics (X, W, N_t, total_ss)."""
    n_assets, n_periods = returns.shape
    # chars: (T, N, L); returns.T: (T, N)
    rt = returns.T
    inv_n = 1.0 / float(n_assets)
    x_t = np.einsum("tnl,tn->tl", chars, rt) * inv_n  # (T, L)
    w_t = np.einsum("tni,tnj->tij", chars, chars) * inv_n  # (T, L, L)
    n_counts = np.full(n_periods, float(n_assets), dtype=np.float64)
    total_ss = float(np.sum(returns * returns))
    return x_t, w_t, n_counts, total_ss


def _ipca_canonical_normalize(
    gamma_beta: np.ndarray,
    gamma_alpha: np.ndarray | None,
    factors: np.ndarray,
    prev_gb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    t_obs = factors.shape[1]
    q, r1 = np.linalg.qr(gamma_beta, mode="reduced")
    gb = q
    f = r1 @ factors

    if gamma_alpha is not None:
        delta = gb.T @ gamma_alpha
        ga = gamma_alpha - gb @ delta
        f = f + delta[:, None]
    else:
        ga = None

    m_f = (f @ f.T) / float(t_obs)
    m_f = 0.5 * (m_f + m_f.T)
    _, u_asc = np.linalg.eigh(m_f)
    u = sign_normalize_columns(u_asc[:, ::-1])
    gb = gb @ u
    f = u.T @ f

    means = f.mean(axis=1)
    for j in range(f.shape[0]):
        if prev_gb is not None:
            if abs(means[j]) <= 1e-6:
                flip = float(np.dot(gb[:, j], prev_gb[:, j])) < 0.0
            else:
                flip = float(means[j]) < 0.0
        else:
            if means[j] < -1e-14:
                flip = True
            elif abs(means[j]) <= 1e-14:
                abs_col = np.abs(gb[:, j])
                best_r = int(np.flatnonzero(abs_col >= float(abs_col.max()) - 1e-12)[0])
                flip = float(gb[best_r, j]) < 0.0
            else:
                flip = False
        if flip:
            gb[:, j] = -gb[:, j]
            f[j, :] = -f[j, :]

    return gb, ga, f


def _ipca_update_factors(
    x_t: np.ndarray,
    w_t: np.ndarray,
    gamma_beta: np.ndarray,
    gamma_alpha: np.ndarray | None,
) -> np.ndarray:
    # Vectorized batched solve across all T periods simultaneously.
    w_gb = w_t @ gamma_beta  # (T, L, K)
    h = np.einsum("li,tlj->tij", gamma_beta, w_gb)  # (T, K, K)
    h = 0.5 * (h + np.swapaxes(h, 1, 2))
    rhs_l = x_t - (w_t @ gamma_alpha) if gamma_alpha is not None else x_t
    b = rhs_l @ gamma_beta  # (T, K)
    return np.linalg.solve(h, b[..., None])[..., 0].T  # (K, T)


def _ipca_objective(
    x_t: np.ndarray,
    w_t: np.ndarray,
    n_counts: np.ndarray,
    total_ss: float,
    gamma_beta: np.ndarray,
    gamma_alpha: np.ndarray | None,
    factors: np.ndarray,
) -> float:
    theta = (gamma_beta @ factors).T  # (T, L)
    if gamma_alpha is not None:
        theta = theta + gamma_alpha[None, :]
    lin = np.sum(theta * x_t, axis=1)
    w_theta = np.einsum("tij,tj->ti", w_t, theta)
    quad = np.sum(theta * w_theta, axis=1)
    return max(0.0, float(total_ss + np.sum(n_counts * (quad - 2.0 * lin))))


def fit_ipca_managed(
    x_t: np.ndarray,
    w_t: np.ndarray,
    n_counts: np.ndarray,
    total_ss: float,
    k: int,
    include_alpha: bool = False,
    max_iter: int = 2000,
    tol: float = 1e-10,
) -> tuple[dict[str, object], np.ndarray]:
    """Kelly-Pruitt-Su (2019) IPCA via vectorized ALS using managed portfolios."""
    t_obs, n_chars = x_t.shape
    p = k + 1 if include_alpha else k

    # Initialization: top-K eigenvectors of (1/T) X X'.
    g_x = (x_t.T @ x_t) / float(t_obs)
    g_x = 0.5 * (g_x + g_x.T)
    _, q_asc = np.linalg.eigh(g_x)
    q = sign_normalize_columns(q_asc[:, ::-1])
    gamma_beta = q[:, :k].copy()
    gamma_alpha = np.zeros(n_chars, dtype=np.float64) if include_alpha else None

    factors = _ipca_update_factors(x_t, w_t, gamma_beta, gamma_alpha)
    gamma_beta, gamma_alpha, factors = _ipca_canonical_normalize(
        gamma_beta, gamma_alpha, factors, prev_gb=None
    )

    init_obj = _ipca_objective(x_t, w_t, n_counts, total_ss, gamma_beta, gamma_alpha, factors)
    final_obj = init_obj

    w_flat = w_t.reshape(t_obs, n_chars * n_chars)
    ones_row = np.ones((1, t_obs), dtype=np.float64)
    converged = False
    iters = 0
    final_diff = float("inf")

    for it in range(1, max_iter + 1):
        prev_gb = gamma_beta
        prev_ga = gamma_alpha
        prev_f = factors

        # Step B: Kronecker normal equations via BLAS GEMM.
        f_tilde = np.vstack([factors, ones_row]) if include_alpha else factors  # (p, T)
        nf_tilde = f_tilde * n_counts[None, :]  # (p, T)
        rhs = (nf_tilde @ x_t).reshape(p * n_chars)
        # (p, p, T) @ (T, L*L) -> (p, p, L, L) -> transpose(0, 2, 1, 3) -> (pL, pL)
        ff_w = (nf_tilde[:, None, :] * f_tilde[None, :, :]).reshape(p * p, t_obs)
        a_blocks = (ff_w @ w_flat).reshape(p, p, n_chars, n_chars)
        a_mat = np.transpose(a_blocks, (0, 2, 1, 3)).reshape(p * n_chars, p * n_chars)
        a_mat = 0.5 * (a_mat + a_mat.T)

        chol, lower = sp_linalg.cho_factor(a_mat, lower=True, check_finite=False)
        gamma_vec = sp_linalg.cho_solve((chol, lower), rhs, check_finite=False)
        gamma_cols = gamma_vec.reshape(p, n_chars).T  # (L, p)
        gamma_beta = gamma_cols[:, :k].copy()
        gamma_alpha = gamma_cols[:, k].copy() if include_alpha else None

        # Step A: Vectorized factor updates.
        factors = _ipca_update_factors(x_t, w_t, gamma_beta, gamma_alpha)

        # Canonical normalization.
        gamma_beta, gamma_alpha, factors = _ipca_canonical_normalize(
            gamma_beta, gamma_alpha, factors, prev_gb=prev_gb
        )

        diff = max(
            float(np.max(np.abs(gamma_beta - prev_gb))),
            float(np.max(np.abs(factors - prev_f))),
        )
        if include_alpha and gamma_alpha is not None and prev_ga is not None:
            diff = max(diff, float(np.max(np.abs(gamma_alpha - prev_ga))))

        final_diff = diff
        iters = it
        if diff < tol:
            converged = True
            break

    gamma_beta, gamma_alpha, factors = _ipca_canonical_normalize(
        gamma_beta, gamma_alpha, factors, prev_gb=None
    )
    final_obj = _ipca_objective(x_t, w_t, n_counts, total_ss, gamma_beta, gamma_alpha, factors)

    factor_means = factors.mean(axis=1)
    factor_cov = np.cov(factors, ddof=1)

    theta_tot = (gamma_beta @ factors).T
    theta_pred = (gamma_beta @ factor_means)[None, :]
    if gamma_alpha is not None:
        theta_tot = theta_tot + gamma_alpha[None, :]
        theta_pred = theta_pred + gamma_alpha[None, :]
    theta_pred = np.broadcast_to(theta_pred, (t_obs, n_chars))

    wx_tot = np.einsum("tij,tj->ti", w_t, theta_tot)
    wx_pred = np.einsum("tij,tj->ti", w_t, theta_pred)

    panel_rss = total_ss + float(np.sum(n_counts * (np.sum(theta_tot * wx_tot, axis=1) - 2.0 * np.sum(theta_tot * x_t, axis=1))))
    panel_pred_rss = total_ss + float(np.sum(n_counts * (np.sum(theta_pred * wx_pred, axis=1) - 2.0 * np.sum(theta_pred * x_t, axis=1))))
    total_r2 = 1.0 - panel_rss / total_ss
    predictive_r2 = 1.0 - panel_pred_rss / total_ss

    m_tss = float(np.sum(x_t * x_t))
    managed_total_r2 = 1.0 - float(np.sum((x_t - wx_tot) ** 2)) / m_tss
    managed_predictive_r2 = 1.0 - float(np.sum((x_t - wx_pred) ** 2)) / m_tss

    res = {
        "converged": converged,
        "iterations": iters,
        "final_diff": float(final_diff),
        "total_r2": float(total_r2),
        "predictive_r2": float(predictive_r2),
        "managed_total_r2": float(managed_total_r2),
        "managed_predictive_r2": float(managed_predictive_r2),
        "factor_means": factor_means.tolist(),
        "initial_objective": float(init_obj),
        "final_objective": float(final_obj),
        "gamma_beta": gamma_beta.tolist(),
        "gamma_alpha": gamma_alpha.tolist() if gamma_alpha is not None else None,
        "factor_cov": factor_cov.tolist(),
    }
    return res, factors


def giglio_xiu_three_pass(
    returns: np.ndarray,
    candidates: np.ndarray,
    candidate_names: list[str],
    k: int,
    include_zero_beta: bool = False,
) -> dict[str, object]:
    """Giglio & Xiu (2021, JPE) 3-Pass omitted-factor-robust estimator."""
    n_assets, n_periods = returns.shape
    n_cand = candidates.shape[0]
    r_bar = returns.mean(axis=1)
    g_bar = candidates - candidates.mean(axis=1, keepdims=True)
    g_tss = np.sum(g_bar * g_bar, axis=1)

    # Pass 1: PCA on time-demeaned test returns.
    pca_res, v_hat, beta_hat = asymptotic_pca(returns, k, demean="ts", k_max_ic=None)

    # Pass 2: Cross-sectional regression.
    if include_zero_beta:
        x_cs = np.column_stack([np.ones(n_assets), beta_hat])
        coef, _, _, _ = np.linalg.lstsq(x_cs, r_bar, rcond=None)
        gamma0 = float(coef[0])
        gamma = coef[1:]
        alpha_n = r_bar - x_cs @ coef
        r2_cs = 1.0 - float(np.sum(alpha_n * alpha_n)) / float(np.sum((r_bar - r_bar.mean()) ** 2))
    else:
        gamma, _, _, _ = np.linalg.lstsq(beta_hat, r_bar, rcond=None)
        gamma0 = None
        alpha_n = r_bar - beta_hat @ gamma
        r2_cs = 1.0 - float(np.sum(alpha_n * alpha_n)) / float(np.sum(r_bar * r_bar))

    # Pass 3: Project demeaned candidates onto latent factors.
    inv_t = 1.0 / float(n_periods)
    eta = (g_bar @ v_hat.T) * inv_t  # (D, K)
    g_denoised = eta @ v_hat
    z_hat = g_bar - g_denoised
    risk_premia = eta @ gamma

    gamma_sq = float(gamma @ gamma)
    sigma_z = (z_hat @ z_hat.T) * inv_t
    cov_iid = (eta @ eta.T + gamma_sq * sigma_z) * inv_t
    cov_iid = 0.5 * (cov_iid + cov_iid.T)

    # Influence function psi_t = eta v_t + z_t (gamma' v_t).
    s_t = gamma @ v_hat  # (T,)
    psi = g_denoised + z_hat * s_t[None, :]
    cov_hac = newey_west_cov(psi, demean=False) * inv_t

    df1 = float(k)
    df2 = float(n_periods - k - 1)
    diagnostics = []
    for d in range(n_cand):
        se_iid = math.sqrt(max(float(cov_iid[d, d]), 0.0))
        se_hac = math.sqrt(max(float(cov_hac[d, d]), 0.0))
        lam = float(risk_premia[d])
        t_iid = lam / se_iid if se_iid > 1e-15 else 0.0
        p_iid = float(2.0 * sp_stats.norm.sf(abs(t_iid))) if se_iid > 1e-15 else 1.0
        t_hac = lam / se_hac if se_hac > 1e-15 else 0.0
        p_hac = float(2.0 * sp_stats.norm.sf(abs(t_hac))) if se_hac > 1e-15 else 1.0

        rss_g = float(np.sum(z_hat[d] * z_hat[d]))
        r2_g = max(0.0, min(1.0, 1.0 - rss_g / float(g_tss[d])))
        if 1.0 - r2_g <= 1e-15:
            weak_f = 1e15
            weak_p = 0.0
        else:
            weak_f = (r2_g / df1) / ((1.0 - r2_g) / df2)
            weak_p = float(sp_stats.f.sf(weak_f, df1, df2))
        is_weak = bool((r2_g < 0.05) or (weak_p > 0.05))
        diagnostics.append(
            {
                "name": candidate_names[d],
                "risk_premium": lam,
                "std_error_iid": se_iid,
                "std_error_hac": se_hac,
                "t_stat_iid": t_iid,
                "t_stat_hac": t_hac,
                "p_value_iid": p_iid,
                "p_value_hac": p_hac,
                "eta": eta[d].tolist(),
                "r_squared": r2_g,
                "weak_f_stat": float(weak_f),
                "weak_f_pvalue": weak_p,
                "is_weak_warning": is_weak,
                "measurement_error_var": float(sigma_z[d, d]),
            }
        )

    return {
        "n_factors": k,
        "latent_risk_premia": gamma.tolist(),
        "zero_beta_rate": gamma0,
        "risk_premia": risk_premia.tolist(),
        "cross_sectional_r2": float(r2_cs),
        "pca_total_r2": float(pca_res["total_r2"]),
        "diagnostics": diagnostics,
        "cov_iid": cov_iid.tolist(),
        "cov_hac": cov_hac.tolist(),
    }


def harmonic_number(m: int) -> float:
    """Reverse summation harmonic constant c(M) = sum_{j=1}^M 1/j."""
    return float(math.fsum(1.0 / j for j in range(m, 0, -1)))


def evaluate_hlz(
    names: list[str], t_stats: np.ndarray, alpha: float = 0.05
) -> dict[str, object]:
    """Harvey-Liu-Zhu (2016) Bonferroni, Holm, BH, and BHY multiple testing."""
    m = len(t_stats)
    c_m = harmonic_number(m)
    abs_t = np.abs(t_stats)
    raw_p = np.clip(2.0 * sp_stats.norm.sf(abs_t), 0.0, 1.0)

    # Deterministic sort: ascending raw_p, descending |t|, ascending original index.
    order = sorted(range(m), key=lambda idx: (float(raw_p[idx]), -float(abs_t[idx]), idx))
    p_sorted = raw_p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    mf = float(m)

    p_bonf_s = np.minimum(1.0, mf * p_sorted)
    p_holm_s = np.minimum(1.0, np.maximum.accumulate((mf - ranks + 1.0) * p_sorted))
    p_bh_s = np.minimum(1.0, np.minimum.accumulate(((mf / ranks) * p_sorted)[::-1])[::-1])
    p_bhy_s = np.minimum(1.0, np.minimum.accumulate((((mf * c_m) / ranks) * p_sorted)[::-1])[::-1])

    rank_of = np.empty(m, dtype=np.int64)
    p_bonf = np.empty(m, dtype=np.float64)
    p_holm = np.empty(m, dtype=np.float64)
    p_bh = np.empty(m, dtype=np.float64)
    p_bhy = np.empty(m, dtype=np.float64)
    for r0, orig in enumerate(order):
        rank_of[orig] = r0 + 1
        p_bonf[orig] = p_bonf_s[r0]
        p_holm[orig] = p_holm_s[r0]
        p_bh[orig] = p_bh_s[r0]
        p_bhy[orig] = p_bhy_s[r0]

    def crit_t(p_cut: float) -> float:
        q = 0.5 * p_cut
        return 0.0 if q >= 0.5 else float(sp_stats.norm.isf(q))

    bhy_rej_mask = p_bhy <= alpha
    bhy_first_t = crit_t(alpha / (mf * c_m))
    emp_bhy_t = float(abs_t[bhy_rej_mask].min()) if np.any(bhy_rej_mask) else bhy_first_t
    median_rank = (m + 1) // 2

    tests = []
    for i in range(m):
        tests.append(
            {
                "name": names[i],
                "original_index": i,
                "rank": int(rank_of[i]),
                "t_stat": float(t_stats[i]),
                "raw_p_value": float(raw_p[i]),
                "p_bonferroni": float(p_bonf[i]),
                "p_holm": float(p_holm[i]),
                "p_bh": float(p_bh[i]),
                "p_bhy": float(p_bhy[i]),
                "reject_bonferroni": bool(p_bonf[i] <= alpha),
                "reject_holm": bool(p_holm[i] <= alpha),
                "reject_bh": bool(p_bh[i] <= alpha),
                "reject_bhy": bool(bhy_rej_mask[i]),
            }
        )

    return {
        "m_effective": m,
        "alpha": alpha,
        "c_m": c_m,
        "n_rejected_raw": int(np.sum(raw_p <= alpha)),
        "n_rejected_bonferroni": int(np.sum(p_bonf <= alpha)),
        "n_rejected_holm": int(np.sum(p_holm <= alpha)),
        "n_rejected_bh": int(np.sum(p_bh <= alpha)),
        "n_rejected_bhy": int(np.sum(bhy_rej_mask)),
        "hurdles": {
            "single_test_t_hurdle": crit_t(alpha),
            "bonferroni_p_cutoff": alpha / mf,
            "bonferroni_t_hurdle": crit_t(alpha / mf),
            "holm_min_t_hurdle": crit_t(alpha),
            "bh_first_t_hurdle": crit_t(alpha / mf),
            "bhy_first_t_hurdle": bhy_first_t,
            "bhy_median_t_hurdle": crit_t((float(median_rank) * alpha) / (mf * c_m)),
            "bhy_last_t_hurdle": crit_t(alpha / c_m),
            "empirical_bhy_t_hurdle": emp_bhy_t,
        },
        "tests": tests,
    }


def _squared_sharpe_raw(factors: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    _, t_obs = factors.shape
    means = factors.mean(axis=1)
    centered = factors - means[:, None]
    cov_mle = (centered @ centered.T) / float(t_obs)
    cov_mle = 0.5 * (cov_mle + cov_mle.T)
    raw_w = np.linalg.solve(cov_mle, means)
    sh2 = max(0.0, float(means @ raw_w))
    return sh2, raw_w, means, cov_mle


def sharpe_suite(factors: np.ndarray, annualization: float = 12.0) -> dict[str, object]:
    """Barillas-Shanken (2017) squared Sharpe, GRS spanning, HAC spanning & BKRS (2020)."""
    k, t_obs = factors.shape
    sh2, raw_w, means, cov_mle = _squared_sharpe_raw(factors)
    sh2_unbiased = ((t_obs - k - 2) / float(t_obs)) * sh2 - (k / float(t_obs)) if t_obs > k + 2 else None
    w_sum = float(np.sum(raw_w))
    tangency = raw_w / w_sum if abs(w_sum) > 1e-14 else raw_w

    out: dict[str, object] = {
        "squared_sharpe": {
            "k_factors": k,
            "t_obs": t_obs,
            "sh2_sample": sh2,
            "sh2_unbiased": sh2_unbiased,
            "sharpe_sample": math.sqrt(sh2),
            "sharpe_annualized": math.sqrt(annualization * sh2),
            "tangency_weights": tangency.tolist(),
            "mean_returns": means.tolist(),
            "cov_mle": cov_mle.tolist(),
        }
    }

    if k >= 2 and t_obs > k + 1:
        k1 = max(1, k // 2)
        k2 = k - k1
        f1 = factors[:k1]
        f2 = factors[k1:]
        sh2_b, w1, m1, _ = _squared_sharpe_raw(f1)
        sh2_a, wa, ma, _ = _squared_sharpe_raw(f2)

        # Spanning OLS: F2' = [1, F1'] [alpha'; B'] + E'.
        x_mat = np.column_stack([np.ones(t_obs), f1.T])
        coef, _, _, _ = np.linalg.lstsq(x_mat, f2.T, rcond=None)
        alphas = coef[0]
        betas = coef[1:].T  # (k2, k1)
        resid = (f2.T - x_mat @ coef).T  # (k2, T)
        sigma_e = (resid @ resid.T) / float(t_obs)
        sigma_e = 0.5 * (sigma_e + sigma_e.T)

        inv_e_alpha = np.linalg.solve(sigma_e, alphas)
        delta_sh2 = max(0.0, float(alphas @ inv_e_alpha))
        sh2_comb = sh2_b + delta_sh2

        se_mult = (1.0 + sh2_b) / float(t_obs - k1 - 1)
        alpha_se_ols = np.sqrt(np.maximum(np.diag(sigma_e) * se_mult, 0.0))
        alpha_t_ols = np.where(alpha_se_ols > 1e-15, alphas / alpha_se_ols, 0.0)

        df1 = k2
        df2 = t_obs - k1 - k2
        grs_f = (float(df2) / float(df1)) * (delta_sh2 / (1.0 + sh2_b))
        grs_p = float(sp_stats.f.sf(grs_f, df1, df2))
        wald_stat = float(t_obs) * (delta_sh2 / (1.0 + sh2_b))
        wald_p = float(sp_stats.chi2.sf(wald_stat, df1))

        out["spanning_test"] = {
            "k1": k1,
            "k2": k2,
            "sh2_benchmark": sh2_b,
            "sh2_combined": sh2_comb,
            "delta_sh2": delta_sh2,
            "grs_f_stat": grs_f,
            "df1": df1,
            "df2": df2,
            "p_value": grs_p,
            "wald_chi2_stat": wald_stat,
            "wald_chi2_pvalue": wald_p,
            "alphas": alphas.tolist(),
            "alpha_se_ols": alpha_se_ols.tolist(),
            "alpha_t_ols": alpha_t_ols.tolist(),
            "betas": betas.tolist(),
        }

        # HAC spanning test: psi_{alpha,t} = (1 - w1' (f1_t - m1)) * eps_t.
        u1 = w1 @ (f1 - m1[:, None])
        psi_a = (1.0 - u1)[None, :] * resid
        alpha_cov_hac = newey_west_cov(psi_a, demean=False) / float(t_obs)
        alpha_se_hac = np.sqrt(np.maximum(np.diag(alpha_cov_hac), 0.0))
        alpha_t_hac = np.where(alpha_se_hac > 1e-15, alphas / alpha_se_hac, 0.0)
        alpha_p_hac = np.where(alpha_se_hac > 1e-15, 2.0 * sp_stats.norm.sf(np.abs(alpha_t_hac)), 1.0)
        wald_hac = max(0.0, float(alphas @ np.linalg.solve(alpha_cov_hac, alphas)))
        wald_hac_p = float(sp_stats.chi2.sf(wald_hac, df1))

        out["hac_spanning_test"] = {
            "alpha_se_hac": alpha_se_hac.tolist(),
            "alpha_t_hac": alpha_t_hac.tolist(),
            "alpha_p_hac": alpha_p_hac.tolist(),
            "wald_hac_stat": wald_hac,
            "wald_hac_pvalue": wald_hac_p,
        }

        # BKRS (2020) non-nested comparison: ModelA = F1, ModelB = F2.
        ua = w1 @ (f1 - m1[:, None])
        ub = wa @ (f2 - ma[:, None])
        diff_sh2 = sh2_b - sh2_a
        d_series = (2.0 * ua - ua * ua + sh2_b) - (2.0 * ub - ub * ub + sh2_a)
        v_iid = float(np.mean(d_series * d_series))
        v_hac = max(0.0, float(newey_west_cov(d_series[None, :], demean=False)[0, 0]))
        se_iid = math.sqrt(v_iid / float(t_obs))
        se_hac = math.sqrt(v_hac / float(t_obs))
        z_iid = diff_sh2 / se_iid if se_iid > 1e-15 else 0.0
        z_hac = diff_sh2 / se_hac if se_hac > 1e-15 else 0.0
        out["non_nested_comparison"] = {
            "sh2_a": sh2_b,
            "sh2_b": sh2_a,
            "diff_sh2": diff_sh2,
            "se_diff_iid": se_iid,
            "se_diff_hac": se_hac,
            "z_stat_iid": z_iid,
            "z_stat_hac": z_hac,
            "p_value_iid": float(2.0 * sp_stats.norm.sf(abs(z_iid))) if se_iid > 1e-15 else 1.0,
            "p_value_hac": float(2.0 * sp_stats.norm.sf(abs(z_hac))) if se_hac > 1e-15 else 1.0,
            "is_degenerate_nested": bool(v_iid <= 1e-14),
        }

    return out


def asset_mean_t_stats(returns: np.ndarray, asset_ids: list[str]) -> tuple[list[str], np.ndarray]:
    t_obs = returns.shape[1]
    means = returns.mean(axis=1)
    sds = returns.std(axis=1, ddof=1)
    se = sds / math.sqrt(float(t_obs))
    t_stats = np.where(se > 1e-15, means / se, 0.0)
    return asset_ids, t_stats


def run_long_pipeline(
    returns: np.ndarray,
    chars: np.ndarray,
    asset_ids: list[str],
    candidates: np.ndarray,
    cand_names: list[str],
    k: int = 5,
    alpha: float = 0.05,
) -> tuple[dict[str, object], dict[str, float]]:
    timings: dict[str, float] = {}
    k_max_ic = min(8, min(returns.shape) - 1)

    t0 = time.perf_counter()
    pca_res, pca_factors, _ = asymptotic_pca(returns, k, demean="none", k_max_ic=k_max_ic)
    timings["pca_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    x_t, w_t, n_counts, total_ss = build_managed_portfolios(returns, chars)
    timings["managed_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ipca_r, ipca_r_factors = fit_ipca_managed(x_t, w_t, n_counts, total_ss, k, include_alpha=False)
    timings["ipca_restricted_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ipca_u, _ = fit_ipca_managed(x_t, w_t, n_counts, total_ss, k, include_alpha=True)
    timings["ipca_unrestricted_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    premia = pca_factor_premia_inference(pca_factors)
    timings["premia_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    sharpe = sharpe_suite(ipca_r_factors)
    timings["sharpe_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    h_names, h_t = asset_mean_t_stats(returns, asset_ids)
    hlz = evaluate_hlz(h_names, h_t, alpha=alpha)
    timings["hlz_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    gx = giglio_xiu_three_pass(returns, candidates, cand_names, k, include_zero_beta=False)
    timings["three_pass_ms"] = (time.perf_counter() - t0) * 1000.0

    results = {
        "n_characteristics": int(chars.shape[2]),
        "pca": pca_res,
        "ipca_restricted": ipca_r,
        "ipca_unrestricted": ipca_u,
        "premia_inference": premia,
        "sharpe": sharpe,
        "hlz_asset_means": hlz,
        "three_pass": gx,
    }
    return results, timings


def benchmark_dataset(
    name: str,
    panel_path: Path,
    factors_path: Path,
    k: int = 5,
    runs: int = 3,
) -> dict[str, object]:
    t_load = time.perf_counter()
    returns, chars, asset_ids, _, _ = load_long_panel(panel_path)
    candidates, cand_names, _ = load_wide_matrix(factors_path)
    load_ms = (time.perf_counter() - t_load) * 1000.0

    t_cold = time.perf_counter()
    results, _ = run_long_pipeline(returns, chars, asset_ids, candidates, cand_names, k=k)
    cold_compute_ms = (time.perf_counter() - t_cold) * 1000.0

    warm_runs_ms: list[float] = []
    stage_lists: dict[str, list[float]] = {}
    for _ in range(runs):
        t_r = time.perf_counter()
        results, st = run_long_pipeline(returns, chars, asset_ids, candidates, cand_names, k=k)
        warm_runs_ms.append((time.perf_counter() - t_r) * 1000.0)
        for sk, sv in st.items():
            stage_lists.setdefault(sk, []).append(sv)

    stage_medians = {sk: float(np.median(sv)) for sk, sv in stage_lists.items()}
    return {
        "dataset": name,
        "n_assets": int(returns.shape[0]),
        "n_periods": int(returns.shape[1]),
        "n_chars": int(chars.shape[2]),
        "n_candidates": int(candidates.shape[0]),
        "k": k,
        "runs": runs,
        "load_ms": float(load_ms),
        "cold_compute_ms": float(cold_compute_ms),
        "cold_total_ms": float(load_ms + cold_compute_ms),
        "warm_runs_ms": warm_runs_ms,
        "median_ms": float(np.median(warm_runs_ms)),
        "min_ms": float(np.min(warm_runs_ms)),
        "max_ms": float(np.max(warm_runs_ms)),
        "stage_medians_ms": stage_medians,
        "results": results,
    }


def benchmark_real_acm(path: Path, k: int = 3, k_max_ic: int = 3) -> dict[str, object]:
    t0 = time.perf_counter()
    returns, asset_ids, _ = load_wide_matrix(path)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    # Note: NY Fed ACM 10-maturity term premia come from a 5-factor affine model (exact rank 5);
    # keep k_max_ic <= 3 so all V(0..k_max+1) and eigenvalues(1..k_max+1) stay strictly positive.
    pca_res, pca_factors, _ = asymptotic_pca(returns, k, demean="none", k_max_ic=k_max_ic)
    premia = pca_factor_premia_inference(pca_factors)
    sharpe = sharpe_suite(pca_factors)
    h_names, h_t = asset_mean_t_stats(returns, asset_ids)
    hlz = evaluate_hlz(h_names, h_t, alpha=0.05)
    compute_ms = (time.perf_counter() - t1) * 1000.0
    # Also record full-spectrum rank-5 cliff diagnostic (lambda_5 vs lambda_6).
    full_evals = np.linalg.eigvalsh((returns @ returns.T) / float(returns.size))[::-1]
    return {
        "dataset": "real_acm_term_premia",
        "n_assets": int(returns.shape[0]),
        "n_periods": int(returns.shape[1]),
        "k": k,
        "k_max_ic": k_max_ic,
        "full_eigenvalues": full_evals.tolist(),
        "load_ms": float(load_ms),
        "compute_ms": float(compute_ms),
        "results": {
            "pca": pca_res,
            "premia_inference": premia,
            "sharpe": sharpe,
            "hlz_asset_means": hlz,
        },
    }


def benchmark_zoo(name: str, path: Path) -> dict[str, object]:
    t0 = time.perf_counter()
    names, t_stats = load_hlz_csv(path)
    res = evaluate_hlz(names, t_stats, alpha=0.05)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "dataset": name,
        "m": len(names),
        "elapsed_ms": float(elapsed_ms),
        "hlz": res,
    }


def main() -> None:
    if not (DATA_DIR / "parity.csv").is_file() or not (DATA_DIR / "scale.csv").is_file():
        raise FileNotFoundError(f"Missing generated datasets in {DATA_DIR}; run generate_data.py first.")

    parity = benchmark_dataset("parity", DATA_DIR / "parity.csv", DATA_DIR / "parity_factors.csv", k=5, runs=3)
    scale = benchmark_dataset("scale", DATA_DIR / "scale.csv", DATA_DIR / "scale_factors.csv", k=5, runs=3)
    parity_zoo = benchmark_zoo("parity_zoo", DATA_DIR / "parity_zoo.csv")
    scale_zoo = benchmark_zoo("scale_zoo", DATA_DIR / "scale_zoo.csv")
    real_acm = benchmark_real_acm(DATA_DIR / "real_acm_term_premia.csv", k=3)

    payload = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "peak_rss_mb": float(peak_rss_mb()),
        "scale_ms_median": float(scale["median_ms"]),
        "env_threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "parity": parity,
        "scale": scale,
        "parity_zoo": parity_zoo,
        "scale_zoo": scale_zoo,
        "real_acm": real_acm,
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        "status": "ok",
        "output": str(OUT_PATH),
        "peak_rss_mb": round(payload["peak_rss_mb"], 2),
        "scale_ms_median": float(scale["median_ms"]),
        "parity_median_ms": round(parity["median_ms"], 3),
        "parity_load_ms": round(parity["load_ms"], 3),
        "parity_stages_ms": {k: round(v, 3) for k, v in parity["stage_medians_ms"].items()},
        "scale_median_ms": round(scale["median_ms"], 3),
        "scale_load_ms": round(scale["load_ms"], 3),
        "scale_stages_ms": {k: round(v, 3) for k, v in scale["stage_medians_ms"].items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
