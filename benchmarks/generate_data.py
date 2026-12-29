#!/usr/bin/env python3
"""Deterministic benchmark and parity dataset generator for factor-rs.

Seed: 42 (fixed).
Anchors cross-sectional equity return panels and candidate factors to real
public FinObservatory macro-factor CSVs located in $REAL_DATA_DIR:
  - shiller_ie_real.csv (Robert Shiller Irrational Exuberance monthly series)
  - acm_term_premia_real.csv (NY Fed ACM Treasury Term Premia, 1Y-10Y monthly)
  - cboe_vix_real.csv (CBOE VIX daily index close, aggregated to month-end)

Writes all CSV artifacts into benchmarks/data/ (gitignored via .gitignore):
  - parity.csv             (N=100, T=120, L=10 balanced long equity panel)
  - parity_factors.csv     (D=4 x T=120 candidate factors for Giglio-Xiu 3-pass)
  - parity_zoo.csv         (M=200 factor-zoo t-stats for standalone HLZ check)
  - scale.csv              (N=500, T=360, L=10 balanced long equity panel)
  - scale_factors.csv      (D=4 x T=360 candidate factors for Giglio-Xiu 3-pass)
  - scale_zoo.csv          (M=315 factor-zoo t-stats for HLZ 2016 scale check)
  - real_macro_factors.csv (781-month pure-real aligned FinObs macro series)
  - real_acm_term_premia.csv (N=10 x T=785 pure-real NY Fed ACM monthly diffs)
  - metadata.json          (exact provenance, dimensions, ground-truth metrics)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_REAL_DATA_DIR = Path("/tmp/rust-econ-fleet/real_data")


def load_real_macro_data(
    real_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Load and align real empirical public series from $REAL_DATA_DIR."""
    shiller_path = real_dir / "shiller_ie_real.csv"
    acm_path = real_dir / "acm_term_premia_real.csv"
    vix_path = real_dir / "cboe_vix_real.csv"

    for p in (shiller_path, acm_path, vix_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing real empirical CSV: {p}")

    # 1. Robert Shiller Irrational Exuberance monthly series (1871-01 to 2026-07)
    sh = pd.read_csv(shiller_path)
    sh_raw_rows = len(sh)
    sh["ym"] = sh["obs_date"].astype(str).str.slice(0, 7)
    sh = sh.sort_values("ym").reset_index(drop=True)
    sh["r_eq"] = sh["real_total_return_price"].pct_change()
    sh["r_bond"] = sh["real_total_bond_returns"].pct_change()
    sh["d_ecy"] = sh["excess_cape_yield"].diff()
    sh["d_gs10"] = sh["long_rate_gs10"].diff() / 100.0
    sh["cpi_inf"] = sh["cpi"].pct_change()

    # 2. NY Fed ACM Treasury Term Premia (monthly maturities 1Y-10Y, 1961-06 to 2026-11)
    acm = pd.read_csv(acm_path)
    acm_raw_rows = len(acm)
    acm_m = acm[acm["freq"] == "monthly"].copy()
    acm_m["ym"] = acm_m["date"].astype(str).str.slice(0, 7)
    acm_pivot = (
        acm_m.pivot(index="ym", columns="maturity_yr", values="term_premium_pct")
        .sort_index()
    )
    acm_diff = (acm_pivot.diff() / 100.0).dropna()
    acm_diff.columns = [f"ACM_TP_{int(m):02d}Y" for m in acm_diff.columns]

    acm_10 = acm_diff[["ACM_TP_10Y"]].reset_index().rename(
        columns={"ACM_TP_10Y": "d_tp10"}
    )

    # 3. CBOE VIX daily close aggregated to month-end log-change (2003-12 to 2026-12)
    vix = pd.read_csv(vix_path)
    vix_raw_rows = len(vix)
    vix_idx = vix[vix["index_name"] == "VIX"].sort_values("date").copy()
    vix_idx["ym"] = vix_idx["date"].astype(str).str.slice(0, 7)
    vix_m = (
        vix_idx.groupby("ym", as_index=False)["close"]
        .last()
        .rename(columns={"close": "vix_close"})
    )
    vix_m["d_ln_vix"] = np.log(vix_m["vix_close"]).diff()

    # Align Shiller + ACM 10Y (full overlapping monthly panel)
    macro = (
        sh[["ym", "r_eq", "r_bond", "d_ecy", "d_gs10", "cpi_inf"]]
        .merge(acm_10, on="ym", how="inner")
        .dropna()
        .merge(vix_m[["ym", "d_ln_vix"]], on="ym", how="left")
        .sort_values("ym")
        .reset_index(drop=True)
    )

    # Format ACM 10-maturity wide panel: rows = maturities (N=10), cols = months (T=785)
    acm_wide = acm_diff.T.reset_index().rename(columns={"index": "asset_id"})

    sources_info: dict[str, object] = {
        "real_data_dir": str(real_dir),
        "shiller_ie_real": {
            "rows": sh_raw_rows,
            "date_min": str(sh["obs_date"].min()),
            "date_max": str(sh["obs_date"].max()),
        },
        "acm_term_premia_real": {
            "rows": acm_raw_rows,
            "monthly_rows": len(acm_m),
            "maturities": [int(c) for c in acm_pivot.columns],
            "diff_periods": len(acm_diff),
            "date_min": str(acm_diff.index.min()),
            "date_max": str(acm_diff.index.max()),
        },
        "cboe_vix_real": {
            "rows": vix_raw_rows,
            "vix_daily_rows": len(vix_idx),
            "vix_monthly_rows": len(vix_m),
            "date_min": str(vix_idx["date"].min()),
            "date_max": str(vix_idx["date"].max()),
        },
        "aligned_macro_rows": len(macro),
        "aligned_macro_min": str(macro["ym"].min()),
        "aligned_macro_max": str(macro["ym"].max()),
    }
    return macro, acm_wide, sources_info


def generate_anchored_panel(
    rng: np.random.Generator,
    macro_window: pd.DataFrame,
    macro_cols: list[str],
    n_assets: int,
    n_chars: int,
    n_factors: int,
    n_candidates: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Generate a balanced long equity panel and candidate factor matrix anchored
    to the historical shock chronology and volatility scale of real FinObs macro data.
    """
    t_obs = len(macro_window)
    assert len(macro_cols) == n_factors
    periods = macro_window["ym"].tolist()

    # 1. Extract real historical macro shock basis V_real (K x T) with (1/T) V V' = I_K.
    raw_macro = macro_window[macro_cols].to_numpy(dtype=np.float64)
    macro_means = raw_macro.mean(axis=0)
    macro_stds = raw_macro.std(axis=0, ddof=1)
    if np.any(macro_stds <= 0.0):
        raise ValueError("Zero-variance column in real macro window")

    z_macro = (raw_macro - macro_means) / macro_stds  # (T, K)
    # SVD extracts an orthogonalized historical shock sequence preserving exact macro dates.
    u_macro, _, vt = np.linalg.svd(z_macro, full_matrices=False)
    # Scale columns of U_macro so (1/T) V_real V_real' = I_K.
    v_real = u_macro.T * np.sqrt(float(t_obs))  # (K, T)
    # Deterministic sign convention on V_real.
    for j in range(n_factors):
        idx = int(np.argmax(np.abs(v_real[j])))
        if v_real[j, idx] < 0.0:
            v_real[j] = -v_real[j]

    # Anchor latent factor volatilities to real empirical equity vol (first column r_eq)
    # with geometric separation so eigenvalues are strictly distinct.
    sigma_eq = float(macro_stds[0])
    base_vol = max(sigma_eq * 1.35, 0.045)
    factor_vols = np.array([base_vol * (0.78 ** j) for j in range(n_factors)], dtype=np.float64)
    ann_sharpes = np.linspace(0.85, 0.35, n_factors)
    true_risk_premia = ann_sharpes / np.sqrt(12.0) * factor_vols

    # True innovations v_t (K x T) and latent factors f_t = lambda + v_t (K x T).
    v_innov = factor_vols[:, None] * v_real
    true_factors = true_risk_premia[:, None] + v_innov

    # 2. Orthonormal true Gamma_beta (L x K) via QR.
    raw_gb = rng.standard_normal((n_chars, n_factors))
    q_gb, r_gb = np.linalg.qr(raw_gb, mode="reduced")
    # Deterministic positive diagonal on R.
    signs = np.where(np.diag(r_gb) >= 0.0, 1.0, -1.0)
    true_gamma_beta = q_gb * signs[None, :]
    true_gamma_alpha = np.zeros(n_chars, dtype=np.float64)

    # 3. Persistent AR(1) firm characteristics Z_t (T, N, L) with intercept col 0.
    n_dyn = n_chars - 1
    phis = np.linspace(0.85, 0.98, n_dyn)
    innov_sds = np.sqrt(1.0 - phis * phis)
    state = rng.standard_normal((n_assets, n_dyn))
    z_all = np.empty((t_obs, n_assets, n_chars), dtype=np.float64)
    z_all[:, :, 0] = 1.0

    for t in range(t_obs):
        if t > 0:
            state = state * phis[None, :] + rng.standard_normal((n_assets, n_dyn)) * innov_sds[None, :]
        mu = state.mean(axis=0, keepdims=True)
        sd = np.maximum(state.std(axis=0, ddof=0, keepdims=True), 1e-12)
        z_all[t, :, 1:] = (state - mu) / sd

    # 4. Cross-sectional excess returns R (N, T) = Z_t (Gamma_alpha + Gamma_beta f_t) + eps_t.
    idio_vols = np.linspace(0.04, 0.10, n_assets)
    theta = true_gamma_alpha[:, None] + true_gamma_beta @ true_factors  # (L, T)
    eps = rng.standard_normal((n_assets, t_obs)) * idio_vols[:, None]
    returns = np.einsum("tnl,lt->nt", z_all, theta) + eps  # (N, T)

    # 5. Build balanced long DataFrame matching crates/factor-cli/src/main.rs exactly.
    asset_ids = [f"ASSET_{i + 1:04d}" for i in range(n_assets)]
    char_names = ["CONST"] + [f"CHAR_{c + 1:02d}" for c in range(n_dyn)]

    # Asset-major ordering for clean readable CSV.
    asset_col = np.repeat(asset_ids, t_obs)
    period_col = np.tile(periods, n_assets)
    ret_col = returns.reshape(n_assets * t_obs)
    # Transpose z_all from (T, N, L) -> (N, T, L) -> (N*T, L).
    z_nt = np.transpose(z_all, (1, 0, 2)).reshape(n_assets * t_obs, n_chars)

    panel_dict: dict[str, object] = {
        "asset_id": asset_col,
        "period": period_col,
        "ret": ret_col,
    }
    for c_idx, cname in enumerate(char_names):
        panel_dict[cname] = z_nt[:, c_idx]
    panel_df = pd.DataFrame(panel_dict)

    # 6. Candidate factors G (D x T) for Giglio-Xiu 3-pass (anchored + weak noise).
    candidate_names = [
        "SP500_MACRO",
        "BOND_MACRO",
        "VOL_ERP_MACRO",
        "WEAK_NOISE",
    ][:n_candidates]
    eta_true = np.zeros((n_candidates, n_factors), dtype=np.float64)
    g_data = np.zeros((n_candidates, t_obs), dtype=np.float64)
    true_cand_premia = np.zeros(n_candidates, dtype=np.float64)

    for c_idx in range(n_candidates):
        if n_candidates >= 3 and c_idx == n_candidates - 1:
            g_data[c_idx] = 0.04 * rng.standard_normal(t_obs)
            true_cand_premia[c_idx] = 0.0
        else:
            row = 0.35 * rng.standard_normal(n_factors)
            row[c_idx % n_factors] = 1.0
            eta_true[c_idx] = row
            signal_var = float(np.sum((row * factor_vols) ** 2))
            prem = float(row @ true_risk_premia)
            true_cand_premia[c_idx] = prem
            target_r2 = 0.70 if c_idx * 2 < n_candidates else 0.25
            noise_sd = float(np.sqrt(signal_var * (1.0 - target_r2) / target_r2))
            g_data[c_idx] = prem + row @ v_innov + noise_sd * rng.standard_normal(t_obs)

    cand_df = pd.DataFrame(g_data, columns=periods)
    cand_df.insert(0, "factor_name", candidate_names)

    # Sanity-check factor mean separation for deterministic canonical sign orientation.
    meta = {
        "n_assets": n_assets,
        "n_periods": t_obs,
        "n_characteristics": n_chars,
        "n_factors": n_factors,
        "n_candidates": n_candidates,
        "macro_anchor_cols": macro_cols,
        "macro_window_start": periods[0],
        "macro_window_end": periods[-1],
        "real_macro_means": {c: float(m) for c, m in zip(macro_cols, macro_means)},
        "real_macro_stds": {c: float(s) for c, s in zip(macro_cols, macro_stds)},
        "factor_vols": factor_vols.tolist(),
        "true_risk_premia": true_risk_premia.tolist(),
        "true_candidate_premia": true_cand_premia.tolist(),
        "candidate_names": candidate_names,
        "panel_ret_std": float(returns.std()),
        "macro_svd_vt_norm": float(np.linalg.norm(vt)),
    }
    return panel_df, cand_df, meta


def generate_factor_zoo(
    rng: np.random.Generator,
    n_factors: int,
    n_periods: int,
    signal_fraction: float = 0.15,
    pairwise_corr: float = 0.25,
    monthly_vol: float = 0.045,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Generate HLZ (2016) correlated factor-zoo t-statistics CSV (factor_name,t_stat)."""
    n_true = min(n_factors, round(n_factors * signal_fraction))
    common_wt = float(np.sqrt(pairwise_corr))
    idio_wt = float(np.sqrt(1.0 - pairwise_corr))
    inv_sqrt_12 = 1.0 / np.sqrt(12.0)

    common = rng.standard_normal(n_periods)
    mu = np.zeros(n_factors, dtype=np.float64)
    if n_true > 0:
        ann_srs = np.linspace(1.15, 0.55, n_true)
        mu[:n_true] = ann_srs * inv_sqrt_12 * monthly_vol

    z = common_wt * common[None, :] + idio_wt * rng.standard_normal((n_factors, n_periods))
    g = mu[:, None] + monthly_vol * z
    means = g.mean(axis=1)
    sds = g.std(axis=1, ddof=1)
    t_stats = means / (sds / np.sqrt(float(n_periods)))
    names = [f"ZOO_{i + 1:03d}" for i in range(n_factors)]

    zoo_df = pd.DataFrame({"factor_name": names, "t_stat": t_stats})
    meta = {
        "n_factors": n_factors,
        "n_periods": n_periods,
        "n_true_factors": n_true,
        "pairwise_corr": pairwise_corr,
        "monthly_vol": monthly_vol,
    }
    return zoo_df, meta


def main() -> None:
    real_dir = Path(os.environ.get("REAL_DATA_DIR", str(DEFAULT_REAL_DATA_DIR)))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    macro_df, acm_wide_df, sources_info = load_real_macro_data(real_dir)

    # Save pure-real empirical datasets (compact, < 100 KB each)
    real_macro_path = DATA_DIR / "real_macro_factors.csv"
    macro_df.to_csv(real_macro_path, index=False, float_format="%.12g")

    real_acm_path = DATA_DIR / "real_acm_term_premia.csv"
    acm_wide_df.to_csv(real_acm_path, index=False, float_format="%.15g")

    # Parity dataset: N=100, T=120, L=10, K=5, D=4 (anchored to 2016-08..2026-07 incl. VIX)
    macro_vix = macro_df.dropna(subset=["d_ln_vix"]).reset_index(drop=True)
    parity_window = macro_vix.tail(120).reset_index(drop=True)
    parity_cols = ["r_eq", "r_bond", "d_ln_vix", "d_tp10", "cpi_inf"]
    parity_panel, parity_cand, parity_meta = generate_anchored_panel(
        rng=rng,
        macro_window=parity_window,
        macro_cols=parity_cols,
        n_assets=100,
        n_chars=10,
        n_factors=5,
        n_candidates=4,
    )
    parity_zoo, parity_zoo_meta = generate_factor_zoo(rng, n_factors=200, n_periods=120)

    # Scale dataset: N=500, T=360, L=10, K=5, D=4 (anchored to 1996-08..2026-07 Shiller+ACM)
    scale_window = macro_df.tail(360).reset_index(drop=True)
    scale_cols = ["r_eq", "r_bond", "d_ecy", "d_tp10", "cpi_inf"]
    scale_panel, scale_cand, scale_meta = generate_anchored_panel(
        rng=rng,
        macro_window=scale_window,
        macro_cols=scale_cols,
        n_assets=500,
        n_chars=10,
        n_factors=5,
        n_candidates=4,
    )
    scale_zoo, scale_zoo_meta = generate_factor_zoo(rng, n_factors=315, n_periods=360)

    # Write CSVs with full IEEE-754 precision for 1e-8+ parity round-trip.
    outputs = [
        (DATA_DIR / "parity.csv", parity_panel),
        (DATA_DIR / "parity_factors.csv", parity_cand),
        (DATA_DIR / "parity_zoo.csv", parity_zoo),
        (DATA_DIR / "scale.csv", scale_panel),
        (DATA_DIR / "scale_factors.csv", scale_cand),
        (DATA_DIR / "scale_zoo.csv", scale_zoo),
    ]
    sizes: dict[str, int] = {
        real_macro_path.name: real_macro_path.stat().st_size,
        real_acm_path.name: real_acm_path.stat().st_size,
    }
    for path, df in outputs:
        df.to_csv(path, index=False, float_format="%.15g")
        sizes[path.name] = path.stat().st_size

    metadata = {
        "seed": SEED,
        "real_sources": sources_info,
        "parity": parity_meta,
        "parity_zoo": parity_zoo_meta,
        "scale": scale_meta,
        "scale_zoo": scale_zoo_meta,
        "file_sizes_bytes": sizes,
    }
    meta_path = DATA_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "seed": SEED,
                "data_dir": str(DATA_DIR),
                "file_sizes_mb": {k: round(v / (1024 * 1024), 4) for k, v in sizes.items()},
                "parity_window": [parity_meta["macro_window_start"], parity_meta["macro_window_end"]],
                "scale_window": [scale_meta["macro_window_start"], scale_meta["macro_window_end"]],
                "real_acm_shape": [len(acm_wide_df), int(acm_wide_df.shape[1] - 1)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
