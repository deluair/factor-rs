#!/usr/bin/env python3
"""Parity and speedup comparator: factor-cli (Rust --release) vs NumPy/SciPy oracle.

Executes both Rust release CLI and benchmarks/bench_python.py on:
  - parity.csv + parity_factors.csv (N=100, T=120, L=10, K=5, D=4)
  - scale.csv  + scale_factors.csv  (N=500, T=360, L=10, K=5, D=4)
  - parity_zoo.csv (M=200) and scale_zoo.csv (M=315)
  - real_acm_term_premia.csv (N=10, T=785 real NY Fed ACM monthly changes)

Checks every numerical output against tol = 1e-8 and prints a structured JSON
parity + speedup summary (exiting non-zero if any parity check fails).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
PY_RESULTS_PATH = REPO_ROOT / "benchmarks" / "python_results.json"
STATA_RESULTS_PATH = REPO_ROOT / "benchmarks" / "stata_results.json"
R_RESULTS_PATH = REPO_ROOT / "benchmarks" / "r_results.json"
PARITY_OUT_PATH = REPO_ROOT / "benchmarks" / "parity_summary.json"
TOL = 1e-8


def find_rust_binary() -> Path:
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "factor-cli")
    candidates.append(REPO_ROOT / "target" / "release" / "factor-cli")
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        f"Compiled release binary factor-cli not found in {[str(c) for c in candidates]}. "
        "Run `cargo build --release --bin factor-cli` first."
    )


def run_cmd_with_rss(cmd: list[str]) -> tuple[int, str, str, float, float]:
    """Run subprocess and measure wall time (ms) and child peak RSS (MiB) via os.wait4."""
    with (
        tempfile.TemporaryFile(mode="w+") as out_f,
        tempfile.TemporaryFile(mode="w+") as err_f,
    ):
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, text=True)
        _, status, rusage = os.wait4(proc.pid, 0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()
    rc = os.waitstatus_to_exitcode(status)
    rss = float(rusage.ru_maxrss)
    rss_mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
    return rc, stdout, stderr, elapsed_ms, rss_mb


def run_rust_json(bin_path: Path, args: list[str]) -> tuple[dict[str, object], float, float]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_file = Path(tmp.name)
    try:
        rc, _, stderr, wall_ms, rss_mb = run_cmd_with_rss(
            [str(bin_path), *args, "--output", str(out_file)]
        )
        if rc != 0:
            raise RuntimeError(f"factor-cli failed ({rc}): {' '.join(args)}\n{stderr}")
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        return payload, wall_ms, rss_mb
    finally:
        out_file.unlink(missing_ok=True)


def arr_max_diff(a: object, b: object) -> float:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {xb.shape}")
    if xa.size == 0:
        return 0.0
    return float(np.max(np.abs(xa - xb)))


def aligned_col_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Column-wise min(|a_j - b_j|, |a_j + b_j|) max across columns."""
    assert a.shape == b.shape
    worst = 0.0
    for j in range(a.shape[1]):
        d_pos = float(np.max(np.abs(a[:, j] - b[:, j])))
        d_neg = float(np.max(np.abs(a[:, j] + b[:, j])))
        worst = max(worst, min(d_pos, d_neg))
    return worst


def aligned_row_diff(a: np.ndarray, b: np.ndarray) -> float:
    return aligned_col_diff(a.T, b.T)


def subspace_proj_diff(a: np.ndarray, b: np.ndarray) -> float:
    pa = a @ a.T
    pb = b @ b.T
    return float(np.linalg.norm(pa - pb, ord="fro"))


def record(checks: dict[str, dict[str, object]], key: str, diff: float, tol: float = TOL) -> None:
    checks[key] = {
        "max_abs_diff": float(diff),
        "tol": float(tol),
        "pass": bool(diff <= tol),
    }


def record_exact(checks: dict[str, dict[str, object]], key: str, rust_val: object, py_val: object) -> None:
    ok = rust_val == py_val
    checks[key] = {
        "rust": rust_val,
        "python": py_val,
        "pass": bool(ok),
    }


def compare_pca(checks: dict[str, dict[str, object]], prefix: str, r: dict, p: dict) -> None:
    record_exact(checks, f"{prefix}.dual_form", r["dual_form"], p["dual_form"])
    record(checks, f"{prefix}.eigenvalues", arr_max_diff(r["eigenvalues"], p["eigenvalues"]))
    record(checks, f"{prefix}.explained_variance_ratio", arr_max_diff(r["explained_variance_ratio"], p["explained_variance_ratio"]))
    record(checks, f"{prefix}.cumulative_variance_ratio", arr_max_diff(r["cumulative_variance_ratio"], p["cumulative_variance_ratio"]))
    record(checks, f"{prefix}.total_r2", abs(r["total_r2"] - p["total_r2"]))
    record(checks, f"{prefix}.sigma_sq_hat", abs(r["sigma_sq_hat"] - p["sigma_sq_hat"]))
    if "asset_r2" in r and "asset_r2" in p:
        record(checks, f"{prefix}.asset_r2", arr_max_diff(r["asset_r2"], p["asset_r2"]))
    if "loadings" in r and "loadings" in p:
        record(checks, f"{prefix}.loadings_sign_aligned", aligned_col_diff(np.asarray(r["loadings"]), np.asarray(p["loadings"])))
    if "factors" in r and "factors" in p:
        record(checks, f"{prefix}.factors_sign_aligned", aligned_row_diff(np.asarray(r["factors"]), np.asarray(p["factors"])))
    if "information_criteria" in r and "information_criteria" in p:
        ric, pic = r["information_criteria"], p["information_criteria"]
        for opt_k in ("k_opt_ic1", "k_opt_ic2", "k_opt_ic3", "k_opt_er", "k_opt_gr"):
            record_exact(checks, f"{prefix}.ic.{opt_k}", ric[opt_k], pic[opt_k])
        for arr_k in ("mse_by_k", "ic_p1", "ic_p2", "ic_p3", "pc_p1", "pc_p2", "pc_p3", "er_ratio", "gr_ratio"):
            record(checks, f"{prefix}.ic.{arr_k}", arr_max_diff(ric[arr_k], pic[arr_k]))


def compare_premia(checks: dict[str, dict[str, object]], prefix: str, r: list[dict], p: list[dict]) -> None:
    for field in ("se_iid", "se_hac", "p_value_iid", "p_value_hac"):
        record(checks, f"{prefix}.{field}", arr_max_diff([x[field] for x in r], [x[field] for x in p]))
    # Mean and t-stats can flip sign if an eigenvector flips sign; compare abs.
    for field in ("mean", "t_stat_iid", "t_stat_hac"):
        record(checks, f"{prefix}.abs_{field}", arr_max_diff([abs(x[field]) for x in r], [abs(x[field]) for x in p]))


def compare_ipca(checks: dict[str, dict[str, object]], prefix: str, r: dict, p: dict) -> None:
    record_exact(checks, f"{prefix}.converged", r["converged"], p["converged"])
    for field in ("total_r2", "predictive_r2", "managed_total_r2", "managed_predictive_r2", "initial_objective", "final_objective"):
        record(checks, f"{prefix}.{field}", abs(r[field] - p[field]))
    record(checks, f"{prefix}.factor_means", arr_max_diff(r["factor_means"], p["factor_means"]))
    rgb = np.asarray(r["gamma_beta"], dtype=np.float64)
    pgb = np.asarray(p["gamma_beta"], dtype=np.float64)
    record(checks, f"{prefix}.subspace_proj_frob", subspace_proj_diff(rgb, pgb))
    record(checks, f"{prefix}.gamma_beta_sign_aligned", aligned_col_diff(rgb, pgb))
    if r.get("gamma_alpha") is not None and p.get("gamma_alpha") is not None:
        record(checks, f"{prefix}.gamma_alpha", arr_max_diff(r["gamma_alpha"], p["gamma_alpha"]))
    rcov = np.asarray(r["factor_cov"], dtype=np.float64)
    pcov = np.asarray(p["factor_cov"], dtype=np.float64)
    record(checks, f"{prefix}.factor_cov_diag", arr_max_diff(np.diag(rcov), np.diag(pcov)))
    # Sign-aligned full factor covariance parity (handling ±1 column sign orientation).
    signs = np.array([1.0 if float(np.dot(rgb[:, j], pgb[:, j])) >= 0.0 else -1.0 for j in range(rgb.shape[1])])
    rcov_aligned = (signs[:, None] * rcov) * signs[None, :]
    record(checks, f"{prefix}.factor_cov_full_aligned", arr_max_diff(rcov_aligned, pcov))


def compare_three_pass(checks: dict[str, dict[str, object]], prefix: str, r: dict, p: dict) -> None:
    record(checks, f"{prefix}.risk_premia", arr_max_diff(r["risk_premia"], p["risk_premia"]))
    record(checks, f"{prefix}.cross_sectional_r2", abs(r["cross_sectional_r2"] - p["cross_sectional_r2"]))
    record(checks, f"{prefix}.pca_total_r2", abs(r["pca_total_r2"] - p["pca_total_r2"]))
    record(checks, f"{prefix}.cov_iid", arr_max_diff(r["cov_iid"], p["cov_iid"]))
    record(checks, f"{prefix}.cov_hac", arr_max_diff(r["cov_hac"], p["cov_hac"]))
    rd, pd_ = r["diagnostics"], p["diagnostics"]
    record_exact(checks, f"{prefix}.diag.names", [x["name"] for x in rd], [x["name"] for x in pd_])
    for field in (
        "risk_premium",
        "std_error_iid",
        "std_error_hac",
        "t_stat_iid",
        "t_stat_hac",
        "p_value_iid",
        "p_value_hac",
        "r_squared",
        "weak_f_stat",
        "weak_f_pvalue",
        "measurement_error_var",
    ):
        record(checks, f"{prefix}.diag.{field}", arr_max_diff([x[field] for x in rd], [x[field] for x in pd_]))
    record_exact(
        checks,
        f"{prefix}.diag.is_weak_warning",
        [x["is_weak_warning"] for x in rd],
        [x["is_weak_warning"] for x in pd_],
    )
    if "eta" in rd[0] and "eta" in pd_[0]:
        r_eta = np.asarray([x["eta"] for x in rd], dtype=np.float64)
        p_eta = np.asarray([x["eta"] for x in pd_], dtype=np.float64)
        record(checks, f"{prefix}.eta_sign_aligned", aligned_col_diff(r_eta, p_eta))


def compare_hlz(checks: dict[str, dict[str, object]], prefix: str, r: dict, p: dict) -> None:
    record_exact(checks, f"{prefix}.m_effective", r["m_effective"], p["m_effective"])
    record(checks, f"{prefix}.c_m", abs(r["c_m"] - p["c_m"]))
    for cnt in ("n_rejected_raw", "n_rejected_bonferroni", "n_rejected_holm", "n_rejected_bh", "n_rejected_bhy"):
        record_exact(checks, f"{prefix}.{cnt}", r[cnt], p[cnt])
    for hk, hv in p["hurdles"].items():
        record(checks, f"{prefix}.hurdles.{hk}", abs(r["hurdles"][hk] - hv))
    if "tests" in r and "tests" in p:
        rt, pt = r["tests"], p["tests"]
        for field in ("raw_p_value", "p_bonferroni", "p_holm", "p_bh", "p_bhy"):
            record(checks, f"{prefix}.tests.{field}", arr_max_diff([x[field] for x in rt], [x[field] for x in pt]))
        for bfield in ("rank", "reject_bonferroni", "reject_holm", "reject_bh", "reject_bhy"):
            record_exact(checks, f"{prefix}.tests.{bfield}", [x[bfield] for x in rt], [x[bfield] for x in pt])


def compare_sharpe(checks: dict[str, dict[str, object]], prefix: str, r: dict, p: dict) -> None:
    rs, ps = r["squared_sharpe"], p["squared_sharpe"]
    for field in ("sh2_sample", "sh2_unbiased", "sharpe_sample", "sharpe_annualized"):
        record(checks, f"{prefix}.sq.{field}", abs(rs[field] - ps[field]))
    for field in ("tangency_weights", "mean_returns", "cov_mle"):
        record(checks, f"{prefix}.sq.{field}", arr_max_diff(rs[field], ps[field]))
    if "spanning_test" in r and "spanning_test" in p:
        rsp, psp = r["spanning_test"], p["spanning_test"]
        for field in ("sh2_benchmark", "sh2_combined", "delta_sh2", "grs_f_stat", "p_value", "wald_chi2_stat", "wald_chi2_pvalue"):
            record(checks, f"{prefix}.span.{field}", abs(rsp[field] - psp[field]))
        for field in ("alphas", "alpha_se_ols", "alpha_t_ols", "betas"):
            record(checks, f"{prefix}.span.{field}", arr_max_diff(rsp[field], psp[field]))
    if "hac_spanning_test" in r and "hac_spanning_test" in p:
        rh, ph = r["hac_spanning_test"], p["hac_spanning_test"]
        for field in ("wald_hac_stat", "wald_hac_pvalue"):
            record(checks, f"{prefix}.hac_span.{field}", abs(rh[field] - ph[field]))
        for field in ("alpha_se_hac", "alpha_t_hac", "alpha_p_hac"):
            record(checks, f"{prefix}.hac_span.{field}", arr_max_diff(rh[field], ph[field]))
    if "non_nested_comparison" in r and "non_nested_comparison" in p:
        rn, pn = r["non_nested_comparison"], p["non_nested_comparison"]
        for field in ("sh2_a", "sh2_b", "diff_sh2", "se_diff_iid", "se_diff_hac", "z_stat_iid", "z_stat_hac", "p_value_iid", "p_value_hac"):
            record(checks, f"{prefix}.non_nested.{field}", abs(rn[field] - pn[field]))


def main() -> None:
    bin_path = find_rust_binary()
    bench_py = os.environ.get("BENCH_PY", sys.executable)

    # 1. Run bench_python.py fresh.
    rc, py_out, py_err, py_total_wall_ms, _ = run_cmd_with_rss(
        [bench_py, str(REPO_ROOT / "benchmarks" / "bench_python.py")]
    )
    if rc != 0:
        raise RuntimeError(f"bench_python.py failed ({rc}):\n{py_err}\n{py_out}")
    py_data = json.loads(PY_RESULTS_PATH.read_text(encoding="utf-8"))

    checks: dict[str, dict[str, object]] = {}
    timings: dict[str, object] = {}

    # 2. Parity & Scale full-pipeline parity + warm benchmarks.
    for name in ("parity", "scale"):
        inp = str(DATA_DIR / f"{name}.csv")
        fac = str(DATA_DIR / f"{name}_factors.csv")

        rust_par, _, rust_par_rss = run_rust_json(
            bin_path, ["parity", "--input", inp, "--factors", fac, "-k", "5"]
        )
        rp = rust_par["parity"]
        pp = py_data[name]["results"]

        compare_pca(checks, f"{name}.pca", rp["pca"], pp["pca"])
        if "jacobi_vs_lanczos_max_eig_diff" in rp:
            record(checks, f"{name}.pca.jacobi_vs_lanczos_eig", float(rp["jacobi_vs_lanczos_max_eig_diff"]))
        compare_premia(checks, f"{name}.premia", rp["premia_inference"], pp["premia_inference"])
        compare_ipca(checks, f"{name}.ipca_restricted", rp["ipca_restricted"], pp["ipca_restricted"])
        compare_ipca(checks, f"{name}.ipca_unrestricted", rp["ipca_unrestricted"], pp["ipca_unrestricted"])
        compare_three_pass(checks, f"{name}.three_pass", rp["three_pass"], pp["three_pass"])
        compare_hlz(checks, f"{name}.hlz_asset_means", rp["hlz_asset_means"], pp["hlz_asset_means"])
        compare_sharpe(checks, f"{name}.sharpe", rp["sharpe"], pp["sharpe"])

        # Warm benchmark comparison (3 warm runs each).
        rust_bench, _, rust_bench_rss = run_rust_json(
            bin_path, ["bench", "--input", inp, "--factors", fac, "-k", "5", "--runs", "3"]
        )
        py_b = py_data[name]
        timings[name] = {
            "rust_load_ms": float(rust_bench["load_ms"]),
            "rust_cold_compute_ms": float(rust_bench["cold_compute_ms"]),
            "rust_cold_total_ms": float(rust_bench["cold_total_ms"]),
            "rust_warm_median_ms": float(rust_bench["median_ms"]),
            "rust_scale_ms_median": float(rust_bench["scale_ms_median"]),
            "rust_threads_scaling": rust_bench["threads_scaling"],
            "rust_warm_runs_ms": rust_bench["warm_runs_ms"],
            "rust_bench_rss_mb": float(rust_bench_rss),
            "rust_parity_rss_mb": float(rust_par_rss),
            "rust_threads": int(rust_bench["threads"]),
            "python_load_ms": float(py_b["load_ms"]),
            "python_cold_compute_ms": float(py_b["cold_compute_ms"]),
            "python_cold_total_ms": float(py_b["cold_total_ms"]),
            "python_warm_median_ms": float(py_b["median_ms"]),
            "python_scale_ms_median": float(py_data["scale_ms_median"]),
            "python_warm_runs_ms": py_b["warm_runs_ms"],
            "python_stage_medians_ms": py_b["stage_medians_ms"],
            "speedup_warm_compute": float(py_b["median_ms"]) / float(rust_bench["median_ms"]),
            "speedup_cold_total": float(py_b["cold_total_ms"]) / float(rust_bench["cold_total_ms"]),
            "speedup_load": float(py_b["load_ms"]) / float(rust_bench["load_ms"]),
        }

    # 3. Standalone HLZ factor-zoo parity (M=200 parity, M=315 scale).
    for zoo_name in ("parity_zoo", "scale_zoo"):
        rust_z, _, _ = run_rust_json(
            bin_path, ["parity", "--input", str(DATA_DIR / f"{zoo_name}.csv")]
        )
        compare_hlz(checks, zoo_name, rust_z["parity"]["hlz"], py_data[zoo_name]["hlz"])

    # 4. Pure-real empirical NY Fed ACM term premia panel (N=10, T=785, K=3).
    # ACM is a 5-factor affine model (rank 5: lambda_5 ~ 2.1e-11, lambda_6..10 ~ 1e-22 rounding noise),
    # so use --k-max 3 to keep all IC/PC/ER/GR quantities strictly within the nonzero rank-5 subspace.
    rust_acm, _, _ = run_rust_json(
        bin_path, ["parity", "--input", str(DATA_DIR / "real_acm_term_premia.csv"), "-k", "3", "--k-max", "3"]
    )
    compare_pca(checks, "real_acm.pca", rust_acm["parity"]["pca"], py_data["real_acm"]["results"]["pca"])
    compare_premia(checks, "real_acm.premia", rust_acm["parity"]["premia_inference"], py_data["real_acm"]["results"]["premia_inference"])
    compare_sharpe(checks, "real_acm.sharpe", rust_acm["parity"]["sharpe"], py_data["real_acm"]["results"]["sharpe"])
    compare_hlz(checks, "real_acm.hlz_asset_means", rust_acm["parity"]["hlz_asset_means"], py_data["real_acm"]["results"]["hlz_asset_means"])
    acm_full = py_data["real_acm"]["full_eigenvalues"]
    record_exact(checks, "real_acm.exact_rank_5_cliff", bool(acm_full[4] > 1e-12 and abs(acm_full[5]) < 1e-18), True)

    # 5. Optional cross-engine parity against StataNow and R artifacts when present.
    cross_engine: dict[str, object] = {}
    for eng_name, eng_path in (("stata", STATA_RESULTS_PATH), ("r", R_RESULTS_PATH)):
        if not eng_path.is_file():
            continue
        eng_data = json.loads(eng_path.read_text(encoding="utf-8"))
        eng_checks: dict[str, dict[str, object]] = {}
        for name, key in (("parity", "parity_metrics"), ("scale", "scale_metrics")):
            if key in eng_data:
                ep = eng_data[key]
                pp = py_data[name]["results"]
                compare_pca(eng_checks, f"{eng_name}.{name}.pca", ep["pca"], pp["pca"])
                compare_premia(eng_checks, f"{eng_name}.{name}.premia", ep["premia_inference"], pp["premia_inference"])
                compare_ipca(eng_checks, f"{eng_name}.{name}.ipca_restricted", ep["ipca_restricted"], pp["ipca_restricted"])
                compare_ipca(eng_checks, f"{eng_name}.{name}.ipca_unrestricted", ep["ipca_unrestricted"], pp["ipca_unrestricted"])
                compare_three_pass(eng_checks, f"{eng_name}.{name}.three_pass", ep["three_pass"], pp["three_pass"])
                compare_hlz(eng_checks, f"{eng_name}.{name}.hlz_asset_means", ep["hlz_asset_means"], pp["hlz_asset_means"])
                compare_sharpe(eng_checks, f"{eng_name}.{name}.sharpe", ep["sharpe"], pp["sharpe"])
        for z in ("parity_zoo", "scale_zoo"):
            if z in eng_data:
                compare_hlz(eng_checks, f"{eng_name}.{z}", eng_data[z]["hlz"], py_data[z]["hlz"])
        if "real_acm" in eng_data:
            er = eng_data["real_acm"]["results"]
            pr = py_data["real_acm"]["results"]
            compare_pca(eng_checks, f"{eng_name}.real_acm.pca", er["pca"], pr["pca"])
            compare_premia(eng_checks, f"{eng_name}.real_acm.premia", er["premia_inference"], pr["premia_inference"])
            compare_sharpe(eng_checks, f"{eng_name}.real_acm.sharpe", er["sharpe"], pr["sharpe"])
            compare_hlz(eng_checks, f"{eng_name}.real_acm.hlz", er["hlz_asset_means"], pr["hlz_asset_means"])
        eng_failed = {k: v for k, v in eng_checks.items() if not v["pass"]}
        eng_num = [(k, v["max_abs_diff"]) for k, v in eng_checks.items() if "max_abs_diff" in v]
        eng_worst = max(eng_num, key=lambda kv: kv[1]) if eng_num else ("none", 0.0)
        cross_engine[eng_name] = {
            "status": "PASS" if not eng_failed else "FAIL",
            "total_checks": len(eng_checks),
            "passed_checks": len(eng_checks) - len(eng_failed),
            "failed_checks": len(eng_failed),
            "worst_numeric_check": {"name": eng_worst[0], "max_abs_diff": float(eng_worst[1])},
        }
        checks.update(eng_checks)

    # Aggregate results.
    failed = {k: v for k, v in checks.items() if not v["pass"]}
    numeric_diffs = [
        (k, v["max_abs_diff"]) for k, v in checks.items() if "max_abs_diff" in v
    ]
    worst_key, worst_diff = max(numeric_diffs, key=lambda kv: kv[1]) if numeric_diffs else ("none", 0.0)

    summary = {
        "status": "PASS" if not failed else "FAIL",
        "tolerance": TOL,
        "rust_binary": str(bin_path),
        "python_peak_rss_mb": float(py_data["peak_rss_mb"]),
        "python_total_script_ms": float(py_total_wall_ms),
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": len(failed),
        "worst_numeric_check": {"name": worst_key, "max_abs_diff": float(worst_diff)},
        "cross_engine": cross_engine,
        "timings": timings,
        "failures": failed,
        "checks": checks,
    }

    PARITY_OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print concise JSON summary to stdout (full checks saved in benchmarks/parity_summary.json).
    compact = {k: v for k, v in summary.items() if k != "checks"}
    print(json.dumps(compact, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
