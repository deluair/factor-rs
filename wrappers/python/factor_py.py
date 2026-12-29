"""Zero-dependency Python wrapper around the pure-Rust ``factor-cli`` binary.

Requires only the Python standard library and NumPy (optional duck-typing support
for pandas DataFrames when passed, without importing or requiring pandas).

Every estimator marshals inputs to temporary CSV files with full IEEE-754 double
precision, invokes the compiled ``factor-cli`` binary with ``--json --full``, and
returns clean Python dictionaries containing ``numpy.ndarray`` (``float64``)
vectors and matrices.

Quick doctest example::

    >>> import numpy as np
    >>> import factor_py as fp
    >>> info = fp.info()
    >>> info["external_dependencies"]
    0
    >>> rng = np.random.default_rng(7)
    >>> f_true = rng.normal(0.01, 0.04, size=(2, 60))
    >>> load_true = rng.normal(0.0, 1.0, size=(20, 2))
    >>> returns = load_true @ f_true + rng.normal(0.0, 0.01, size=(20, 60))
    >>> res = fp.pca(returns, k=2, k_max=5)
    >>> res["loadings"].shape, res["factors"].shape, res["eigenvalues"].shape
    ((20, 2), (2, 60), (2,))
    >>> bool(res["total_r2"] > 0.85)
    True
    >>> res["information_criteria"]["k_opt_ic1"]
    2
    >>> hlz_res = fp.hlz({"F1": 4.5, "F2": 3.8, "F3": 1.1, "F4": 0.4}, alpha=0.05)
    >>> int(hlz_res["n_rejected_bhy"]) >= 1
    True
    >>> sh_res = fp.sharpe(f_true[:1], f_true[1:])
    >>> sh_res["betas"].shape
    (1, 1)
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "FactorCliError",
    "FactorEngine",
    "estimate",
    "find_factor_cli",
    "hlz",
    "info",
    "ipca",
    "pca",
    "sharpe",
    "three_pass",
]

PathLike = str | os.PathLike[str]


class FactorCliError(RuntimeError):
    """Raised when the ``factor-cli`` subprocess exits with a non-zero code."""

    def __init__(self, cmd: Sequence[str], returncode: int, stderr: str) -> None:
        self.cmd = list(cmd)
        self.returncode = int(returncode)
        self.stderr = stderr.strip()
        msg = f"factor-cli exited with status {self.returncode}: {self.stderr}"
        super().__init__(msg)


def find_factor_cli(binary: PathLike | None = None) -> Path:
    """Locate the compiled ``factor-cli`` executable.

    Search order:
      1. Explicit ``binary`` argument.
      2. ``FACTOR_CLI_BIN`` environment variable.
      3. ``$CARGO_TARGET_DIR/{release,debug}/factor-cli[.exe]``.
      4. Repository-relative ``target/{release,debug}/factor-cli[.exe]``.
      5. Current working directory ``target/{release,debug}/factor-cli[.exe]``.
      6. ``factor-cli`` on ``PATH``.
    """
    exe = "factor-cli.exe" if os.name == "nt" else "factor-cli"

    if binary is not None:
        p = Path(binary).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"Specified factor-cli binary is not executable: {p}")

    env_bin = os.environ.get("FACTOR_CLI_BIN")
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"FACTOR_CLI_BIN is not executable: {p}")

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        tdir = Path(cargo_target).expanduser()
        candidates.append(tdir / "release" / exe)
        candidates.append(tdir / "debug" / exe)

    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "target" / "release" / exe)
    candidates.append(repo_root / "target" / "debug" / exe)

    cwd = Path.cwd()
    candidates.append(cwd / "target" / "release" / exe)
    candidates.append(cwd / "target" / "debug" / exe)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    which = shutil.which(exe) or shutil.which("factor-cli")
    if which:
        return Path(which).resolve()

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not locate compiled `factor-cli` binary. Build it first with "
        "`cargo build --release --bin factor-cli` or set `FACTOR_CLI_BIN`. "
        f"Searched: {searched}"
    )


def _is_pathlike(obj: Any) -> bool:
    return isinstance(obj, (str, os.PathLike))


def _is_dataframe_like(obj: Any) -> bool:
    return hasattr(obj, "to_csv") and hasattr(obj, "columns")


def _fmt_float(val: float, *, allow_nan: bool = False, name: str = "value") -> str:
    f = float(val)
    if math.isnan(f):
        if allow_nan:
            return ""
        raise ValueError(f"{name} contains NaN where finite values are required")
    if not math.isfinite(f):
        raise ValueError(f"{name} contains non-finite value: {f!r}")
    if f == 0.0:
        return "0.0"
    return f"{f:.17g}"


def _write_wide_csv(
    path: Path,
    matrix: Any,
    *,
    row_prefix: str = "ASSET",
    id_header: str = "asset_id",
    row_names: Sequence[str] | None = None,
    col_names: Sequence[str] | None = None,
    allow_nan: bool = False,
    allow_1d: bool = False,
    name: str = "matrix",
) -> None:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1 and allow_1d:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    nrows, ncols = arr.shape
    if nrows == 0 or ncols == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")

    if row_names is not None:
        if len(row_names) != nrows:
            raise ValueError(
                f"Expected {nrows} row names for {name}, got {len(row_names)}"
            )
        r_labels = [str(r) for r in row_names]
    else:
        r_labels = [f"{row_prefix}_{i + 1:04d}" for i in range(nrows)]

    if col_names is not None:
        if len(col_names) != ncols:
            raise ValueError(
                f"Expected {ncols} column names for {name}, got {len(col_names)}"
            )
        c_labels = [str(c) for c in col_names]
    else:
        c_labels = [f"T{t + 1:04d}" for t in range(ncols)]

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([id_header, *c_labels])
        for i in range(nrows):
            row = [r_labels[i]]
            row.extend(
                _fmt_float(arr[i, j], allow_nan=allow_nan, name=name)
                for j in range(ncols)
            )
            writer.writerow(row)


def _write_long_panel_csv(
    path: Path,
    returns: Any,
    characteristics: Any,
    *,
    asset_ids: Sequence[str] | None = None,
    periods: Sequence[str] | None = None,
    char_names: Sequence[str] | None = None,
) -> None:
    r = np.asarray(returns, dtype=np.float64)
    z = np.asarray(characteristics, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"returns must have shape (N, T), got {r.shape}")
    n_assets, n_periods = r.shape
    if z.ndim != 3:
        raise ValueError(
            f"characteristics must have shape (T, N, L), got {z.shape}"
        )
    if z.shape[0] != n_periods or z.shape[1] != n_assets:
        raise ValueError(
            f"characteristics shape {z.shape} incompatible with returns shape {r.shape}; "
            "expected (T, N, L)"
        )
    n_chars = z.shape[2]
    if n_chars == 0:
        raise ValueError("characteristics must have at least L >= 1 column")

    a_labels = (
        [str(x) for x in asset_ids]
        if asset_ids is not None
        else [f"ASSET_{i + 1:04d}" for i in range(n_assets)]
    )
    p_labels = (
        [str(x) for x in periods]
        if periods is not None
        else [f"P{t + 1:04d}" for t in range(n_periods)]
    )
    c_labels = (
        [str(x) for x in char_names]
        if char_names is not None
        else [f"CHAR_{c + 1:02d}" for c in range(n_chars)]
    )
    if len(a_labels) != n_assets:
        raise ValueError(f"Expected {n_assets} asset_ids, got {len(a_labels)}")
    if len(p_labels) != n_periods:
        raise ValueError(f"Expected {n_periods} periods, got {len(p_labels)}")
    if len(c_labels) != n_chars:
        raise ValueError(f"Expected {n_chars} char_names, got {len(c_labels)}")

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["asset_id", "period", "ret", *c_labels])
        for i in range(n_assets):
            aid = a_labels[i]
            for t in range(n_periods):
                rv = float(r[i, t])
                if math.isnan(rv):
                    writer.writerow([aid, p_labels[t], "", *([""] * n_chars)])
                else:
                    row = [
                        aid,
                        p_labels[t],
                        _fmt_float(rv, allow_nan=False, name="returns"),
                    ]
                    row.extend(
                        _fmt_float(
                            z[t, i, c], allow_nan=False, name="characteristics"
                        )
                        for c in range(n_chars)
                    )
                    writer.writerow(row)


def _write_hlz_csv(
    path: Path,
    t_stats: Any,
    *,
    names: Sequence[str] | None = None,
    df: Sequence[float] | np.ndarray | None = None,
) -> None:
    if isinstance(t_stats, Mapping):
        label_list = [str(k) for k in t_stats]
        vals = np.asarray(list(t_stats.values()), dtype=np.float64)
    else:
        vals = np.asarray(t_stats, dtype=np.float64).reshape(-1)
        if names is not None:
            if len(names) != vals.size:
                raise ValueError(
                    f"Expected {vals.size} factor names, got {len(names)}"
                )
            label_list = [str(x) for x in names]
        else:
            label_list = [f"FACTOR_{i + 1:04d}" for i in range(vals.size)]

    if vals.size == 0:
        raise ValueError("t_stats must be non-empty")

    df_arr: np.ndarray | None = None
    if df is not None:
        df_arr = np.asarray(df, dtype=np.float64).reshape(-1)
        if df_arr.size == 1 and vals.size > 1:
            df_arr = np.full(vals.size, float(df_arr[0]), dtype=np.float64)
        elif df_arr.size != vals.size:
            raise ValueError(f"Expected {vals.size} df entries, got {df_arr.size}")

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if df_arr is None:
            writer.writerow(["factor_name", "t_stat"])
            for label, tv in zip(label_list, vals):
                writer.writerow([label, _fmt_float(tv, name="t_stats")])
        else:
            writer.writerow(["factor_name", "t_stat", "df"])
            for label, tv, dv in zip(label_list, vals, df_arr):
                writer.writerow(
                    [
                        label,
                        _fmt_float(tv, name="t_stats"),
                        _fmt_float(dv, name="df"),
                    ]
                )


def _to_f64_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _convert_pca_payload(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for key in (
        "eigenvalues",
        "explained_variance_ratio",
        "cumulative_variance_ratio",
        "loadings",
        "factors",
        "asset_r2",
    ):
        if key in out and out[key] is not None:
            out[key] = _to_f64_array(out[key])
    ic = out.get("information_criteria")
    if isinstance(ic, dict):
        ic_out = dict(ic)
        for key in (
            "mse_by_k",
            "ic_p1",
            "ic_p2",
            "ic_p3",
            "pc_p1",
            "pc_p2",
            "pc_p3",
            "er_ratio",
            "gr_ratio",
        ):
            if key in ic_out and ic_out[key] is not None:
                ic_out[key] = _to_f64_array(ic_out[key])
        out["information_criteria"] = ic_out
    return out


def _convert_ipca_payload(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for key in ("factor_means", "gamma_beta", "gamma_alpha", "factor_cov", "factors"):
        if key in out and out[key] is not None:
            out[key] = _to_f64_array(out[key])
    return out


def _convert_three_pass_payload(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for key in ("latent_risk_premia", "risk_premia", "cov_iid", "cov_hac"):
        if key in out and out[key] is not None:
            out[key] = _to_f64_array(out[key])

    diags = out.get("diagnostics")
    if isinstance(diags, list) and diags:
        out["factor_names"] = [str(d["name"]) for d in diags]
        for field in (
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
            out[field] = np.asarray([d[field] for d in diags], dtype=np.float64)
        out["is_weak_warning"] = np.asarray(
            [bool(d["is_weak_warning"]) for d in diags], dtype=bool
        )
        if "eta" in diags[0]:
            out["eta"] = np.asarray([d["eta"] for d in diags], dtype=np.float64)
    return out


def _convert_hlz_payload(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    tests = out.get("tests")
    if isinstance(tests, list) and tests:
        out["names"] = [str(t["name"]) for t in tests]
        out["original_index"] = np.asarray(
            [int(t["original_index"]) for t in tests], dtype=np.int64
        )
        out["rank"] = np.asarray([int(t["rank"]) for t in tests], dtype=np.int64)
        for field in (
            "t_stat",
            "raw_p_value",
            "p_bonferroni",
            "p_holm",
            "p_bh",
            "p_bhy",
        ):
            out[field] = np.asarray([t[field] for t in tests], dtype=np.float64)
        for bfield in (
            "reject_bonferroni",
            "reject_holm",
            "reject_bh",
            "reject_bhy",
        ):
            out[bfield] = np.asarray([bool(t[bfield]) for t in tests], dtype=bool)
    return out


def _convert_sharpe_payload(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for key in ("alphas", "alpha_se_ols", "alpha_t_ols", "betas"):
        if key in out and out[key] is not None:
            out[key] = _to_f64_array(out[key])
    return out


def _convert_estimate_payload(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    est = out.get("estimates")
    if not isinstance(est, dict):
        return out
    est_out = dict(est)
    if isinstance(est_out.get("pca"), dict):
        est_out["pca"] = _convert_pca_payload(est_out["pca"])
    for key in ("ipca_restricted", "ipca_unrestricted"):
        if isinstance(est_out.get(key), dict):
            est_out[key] = _convert_ipca_payload(est_out[key])
    if isinstance(est_out.get("three_pass"), dict):
        est_out["three_pass"] = _convert_three_pass_payload(est_out["three_pass"])
    for key in ("hlz", "hlz_asset_means"):
        if isinstance(est_out.get(key), dict):
            est_out[key] = _convert_hlz_payload(est_out[key])
    if isinstance(est_out.get("sharpe"), dict):
        sh_out = dict(est_out["sharpe"])
        if isinstance(sh_out.get("squared_sharpe"), dict):
            sq = dict(sh_out["squared_sharpe"])
            for k in ("tangency_weights", "mean_returns", "cov_mle"):
                if k in sq and sq[k] is not None:
                    sq[k] = _to_f64_array(sq[k])
            sh_out["squared_sharpe"] = sq
        if isinstance(sh_out.get("spanning_test"), dict):
            sh_out["spanning_test"] = _convert_sharpe_payload(sh_out["spanning_test"])
        if isinstance(sh_out.get("hac_spanning_test"), dict):
            hac = dict(sh_out["hac_spanning_test"])
            for k in ("alpha_se_hac", "alpha_t_hac", "alpha_p_hac"):
                if k in hac and hac[k] is not None:
                    hac[k] = _to_f64_array(hac[k])
            sh_out["hac_spanning_test"] = hac
        est_out["sharpe"] = sh_out
    out["estimates"] = est_out
    return out


class FactorEngine:
    """Ergonomic Python interface to the compiled ``factor-cli`` Rust engine."""

    def __init__(
        self,
        binary: PathLike | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.binary = find_factor_cli(binary)
        self.threads = threads

    def _run_json(self, args: Sequence[str], *, threads: int | None = None) -> dict[str, Any]:
        eff_threads = self.threads if threads is None else threads
        cmd = [str(self.binary), *args]
        if eff_threads is not None:
            cmd.extend(["--threads", str(int(eff_threads))])
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise FactorCliError(cmd, proc.returncode, proc.stderr or proc.stdout)
        return json.loads(proc.stdout)

    def info(self) -> dict[str, Any]:
        """Return ``factor-cli`` version, estimator list, and available threads."""
        return self._run_json(["info"])

    def pca(
        self,
        returns: Any,
        k: int = 5,
        *,
        k_max: int | None = None,
        demean: str = "none",
        solver: str = "auto",
        asset_ids: Sequence[str] | None = None,
        periods: Sequence[str] | None = None,
        full: bool = True,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Connor-Korajczyk (1986) Asymptotic PCA + Bai-Ng / Ahn-Horenstein IC.

        Parameters
        ----------
        returns
            2D array-like of shape ``(N, T)`` (assets x periods), a DataFrame, or a
            path to a wide/long CSV file.
        k
            Number of latent factors to extract.
        k_max
            Maximum factor count for Bai-Ng IC and Ahn-Horenstein ER/GR criteria.
        demean
            One of ``"none"``, ``"ts"``, ``"cs"``, ``"double"``.
        solver
            One of ``"auto"``, ``"jacobi"``, ``"lanczos"``.
        full
            When ``True`` (default), includes ``loadings`` ``(N, K)``, ``factors``
            ``(K, T)``, ``asset_r2`` ``(N,)``, and full IC curves.
        """
        with tempfile.TemporaryDirectory(prefix="factor_py_pca_") as tmp:
            if _is_pathlike(returns):
                input_path = Path(returns)
            elif _is_dataframe_like(returns):
                input_path = Path(tmp) / "returns.csv"
                returns.to_csv(input_path, index=False)
            else:
                input_path = Path(tmp) / "returns.csv"
                _write_wide_csv(
                    input_path,
                    returns,
                    row_prefix="ASSET",
                    id_header="asset_id",
                    row_names=asset_ids,
                    col_names=periods,
                    allow_nan=True,
                    name="returns",
                )

            args = [
                "pca",
                "--input",
                str(input_path),
                "-k",
                str(int(k)),
                "--demean",
                str(demean),
                "--solver",
                str(solver),
                "--json",
            ]
            if k_max is not None:
                args.extend(["--k-max", str(int(k_max))])
            if full:
                args.append("--full")
            raw = self._run_json(args, threads=threads)
        return _convert_pca_payload(raw)

    def ipca(
        self,
        returns: Any,
        characteristics: Any | None = None,
        *,
        k: int = 5,
        include_alpha: bool = False,
        asset_ids: Sequence[str] | None = None,
        periods: Sequence[str] | None = None,
        char_names: Sequence[str] | None = None,
        full: bool = True,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Kelly-Pruitt-Su (2019) Instrumented PCA via Alternating Least Squares.

        Parameters
        ----------
        returns
            Either:
              - a path to a long panel CSV (``asset_id, period, ret, <chars...>``),
              - a long DataFrame with those columns (``characteristics=None``), or
              - a 2D array ``(N, T)`` paired with 3D ``characteristics`` ``(T, N, L)``.
        characteristics
            3D array ``(T, N, L)`` when ``returns`` is an ``(N, T)`` NumPy array.
        k
            Number of latent IPCA factors.
        include_alpha
            If ``True``, estimate unrestricted IPCA with pricing-error vector
            ``gamma_alpha``.
        full
            When ``True`` (default), returns ``gamma_beta`` ``(L, K)``,
            ``gamma_alpha`` ``(L,)``, ``factors`` ``(K, T)``, and ``factor_cov`` ``(K, K)``.
        """
        with tempfile.TemporaryDirectory(prefix="factor_py_ipca_") as tmp:
            if characteristics is None and _is_pathlike(returns):
                input_path = Path(returns)
            elif characteristics is None and _is_dataframe_like(returns):
                input_path = Path(tmp) / "panel.csv"
                returns.to_csv(input_path, index=False)
            else:
                if characteristics is None:
                    raise ValueError(
                        "Pass either a long-panel CSV/DataFrame or both "
                        "`returns` (N, T) and `characteristics` (T, N, L)."
                    )
                input_path = Path(tmp) / "panel.csv"
                _write_long_panel_csv(
                    input_path,
                    returns,
                    characteristics,
                    asset_ids=asset_ids,
                    periods=periods,
                    char_names=char_names,
                )

            args = ["ipca", "--input", str(input_path), "-k", str(int(k)), "--json"]
            if include_alpha:
                args.append("--include-alpha")
            if full:
                args.append("--full")
            raw = self._run_json(args, threads=threads)
        return _convert_ipca_payload(raw)

    def three_pass(
        self,
        returns: Any,
        factors: Any,
        *,
        k: int = 5,
        zero_beta: bool = False,
        solver: str = "auto",
        factor_names: Sequence[str] | None = None,
        full: bool = True,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Giglio-Xiu (2021) 3-Pass omitted-factor-robust risk premia estimator.

        Parameters
        ----------
        returns
            2D array ``(N, T)`` of asset excess returns or path to wide CSV.
        factors
            2D array ``(D, T)`` (or 1D ``(T,)``) of candidate factors or path to CSV.
        k
            Number of latent factors extracted in Pass 1.
        zero_beta
            If ``True``, include a free zero-beta intercept in Pass 2.
        """
        with tempfile.TemporaryDirectory(prefix="factor_py_3pass_") as tmp:
            if _is_pathlike(returns):
                ret_path = Path(returns)
            elif _is_dataframe_like(returns):
                ret_path = Path(tmp) / "returns.csv"
                returns.to_csv(ret_path, index=False)
            else:
                ret_path = Path(tmp) / "returns.csv"
                _write_wide_csv(
                    ret_path,
                    returns,
                    row_prefix="ASSET",
                    id_header="asset_id",
                    name="returns",
                )

            if _is_pathlike(factors):
                fac_path = Path(factors)
            elif _is_dataframe_like(factors):
                fac_path = Path(tmp) / "factors.csv"
                factors.to_csv(fac_path, index=False)
            else:
                fac_path = Path(tmp) / "factors.csv"
                _write_wide_csv(
                    fac_path,
                    factors,
                    row_prefix="FACTOR",
                    id_header="factor_name",
                    row_names=factor_names,
                    allow_1d=True,
                    name="factors",
                )

            args = [
                "three-pass",
                "--returns",
                str(ret_path),
                "--factors",
                str(fac_path),
                "-k",
                str(int(k)),
                "--solver",
                str(solver),
                "--json",
            ]
            if zero_beta:
                args.append("--zero-beta")
            if full:
                args.append("--full")
            raw = self._run_json(args, threads=threads)
        return _convert_three_pass_payload(raw)

    def hlz(
        self,
        t_stats: Any,
        *,
        names: Sequence[str] | None = None,
        df: Sequence[float] | np.ndarray | None = None,
        alpha: float = 0.05,
        full: bool = True,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Harvey-Liu-Zhu (2016) Bonferroni / Holm / BH / BHY multiple testing.

        Parameters
        ----------
        t_stats
            1D array-like of t-statistics, a ``{name: t_stat}`` mapping, a DataFrame
            with ``factor_name, t_stat[, df]``, or a path to a factor-zoo CSV.
        names
            Optional factor names matching ``t_stats``.
        df
            Optional Student-t degrees of freedom (scalar or vector of length ``M``).
        alpha
            Family-wise / FDR target level in ``(0, 1)``.
        """
        with tempfile.TemporaryDirectory(prefix="factor_py_hlz_") as tmp:
            if _is_pathlike(t_stats):
                input_path = Path(t_stats)
            elif _is_dataframe_like(t_stats):
                input_path = Path(tmp) / "zoo.csv"
                t_stats.to_csv(input_path, index=False)
            else:
                input_path = Path(tmp) / "zoo.csv"
                _write_hlz_csv(input_path, t_stats, names=names, df=df)

            args = [
                "hlz",
                "--input",
                str(input_path),
                "--alpha",
                _fmt_float(alpha, name="alpha"),
                "--json",
            ]
            if full:
                args.append("--full")
            raw = self._run_json(args, threads=threads)
        return _convert_hlz_payload(raw)

    def sharpe(
        self,
        benchmark: Any,
        test_factors: Any,
        *,
        full: bool = True,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Barillas-Shanken (2017) squared Sharpe alpha & GRS spanning test.

        Parameters
        ----------
        benchmark
            2D array ``(K1, T)`` (or 1D ``(T,)``) of benchmark factor returns or CSV path.
        test_factors
            2D array ``(K2, T)`` (or 1D ``(T,)``) of candidate/excluded factor returns or CSV path.
        """
        with tempfile.TemporaryDirectory(prefix="factor_py_sharpe_") as tmp:
            if _is_pathlike(benchmark):
                bench_path = Path(benchmark)
            elif _is_dataframe_like(benchmark):
                bench_path = Path(tmp) / "benchmark.csv"
                benchmark.to_csv(bench_path, index=False)
            else:
                bench_path = Path(tmp) / "benchmark.csv"
                _write_wide_csv(
                    bench_path,
                    benchmark,
                    row_prefix="BENCH",
                    id_header="factor_name",
                    allow_1d=True,
                    name="benchmark",
                )

            if _is_pathlike(test_factors):
                fac_path = Path(test_factors)
            elif _is_dataframe_like(test_factors):
                fac_path = Path(tmp) / "factors.csv"
                test_factors.to_csv(fac_path, index=False)
            else:
                fac_path = Path(tmp) / "factors.csv"
                _write_wide_csv(
                    fac_path,
                    test_factors,
                    row_prefix="TEST",
                    id_header="factor_name",
                    allow_1d=True,
                    name="test_factors",
                )

            args = [
                "sharpe",
                "--benchmark",
                str(bench_path),
                "--factors",
                str(fac_path),
                "--json",
            ]
            if full:
                args.append("--full")
            raw = self._run_json(args, threads=threads)
        return _convert_sharpe_payload(raw)

    def estimate(
        self,
        input_path: PathLike,
        *,
        factors: PathLike | None = None,
        k: int | None = None,
        k_max: int | None = None,
        alpha: float | None = None,
        demean: str = "none",
        solver: str = "auto",
        zero_beta: bool = False,
        full: bool = False,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Run the unified ``factor-cli estimate`` pipeline on any supported CSV."""
        args = [
            "estimate",
            "--input",
            str(Path(input_path)),
            "--demean",
            str(demean),
            "--solver",
            str(solver),
        ]
        if factors is not None:
            args.extend(["--factors", str(Path(factors))])
        if k is not None:
            args.extend(["-k", str(int(k))])
        if k_max is not None:
            args.extend(["--k-max", str(int(k_max))])
        if alpha is not None:
            args.extend(["--alpha", _fmt_float(alpha, name="alpha")])
        if zero_beta:
            args.append("--zero-beta")
        if full:
            args.append("--full")
        raw = self._run_json(args, threads=threads)
        return _convert_estimate_payload(raw)


def info(binary: PathLike | None = None) -> dict[str, Any]:
    """Return ``factor-cli`` metadata JSON."""
    return FactorEngine(binary=binary).info()


def pca(
    returns: Any,
    k: int = 5,
    *,
    k_max: int | None = None,
    demean: str = "none",
    solver: str = "auto",
    asset_ids: Sequence[str] | None = None,
    periods: Sequence[str] | None = None,
    full: bool = True,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> dict[str, Any]:
    """Run Connor-Korajczyk (1986) Asymptotic PCA via ``factor-cli``."""
    return FactorEngine(binary=binary, threads=threads).pca(
        returns,
        k=k,
        k_max=k_max,
        demean=demean,
        solver=solver,
        asset_ids=asset_ids,
        periods=periods,
        full=full,
    )


def ipca(
    returns: Any,
    characteristics: Any | None = None,
    *,
    k: int = 5,
    include_alpha: bool = False,
    asset_ids: Sequence[str] | None = None,
    periods: Sequence[str] | None = None,
    char_names: Sequence[str] | None = None,
    full: bool = True,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> dict[str, Any]:
    """Run Kelly-Pruitt-Su (2019) Instrumented PCA via ``factor-cli``."""
    return FactorEngine(binary=binary, threads=threads).ipca(
        returns,
        characteristics,
        k=k,
        include_alpha=include_alpha,
        asset_ids=asset_ids,
        periods=periods,
        char_names=char_names,
        full=full,
    )


def three_pass(
    returns: Any,
    factors: Any,
    *,
    k: int = 5,
    zero_beta: bool = False,
    solver: str = "auto",
    factor_names: Sequence[str] | None = None,
    full: bool = True,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> dict[str, Any]:
    """Run Giglio-Xiu (2021) 3-Pass estimator via ``factor-cli``."""
    return FactorEngine(binary=binary, threads=threads).three_pass(
        returns,
        factors,
        k=k,
        zero_beta=zero_beta,
        solver=solver,
        factor_names=factor_names,
        full=full,
    )


def hlz(
    t_stats: Any,
    *,
    names: Sequence[str] | None = None,
    df: Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
    full: bool = True,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> dict[str, Any]:
    """Run Harvey-Liu-Zhu (2016) multiple testing via ``factor-cli``."""
    return FactorEngine(binary=binary, threads=threads).hlz(
        t_stats,
        names=names,
        df=df,
        alpha=alpha,
        full=full,
    )


def sharpe(
    benchmark: Any,
    test_factors: Any,
    *,
    full: bool = True,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> dict[str, Any]:
    """Run Barillas-Shanken (2017) squared Sharpe / GRS spanning test via ``factor-cli``."""
    return FactorEngine(binary=binary, threads=threads).sharpe(
        benchmark,
        test_factors,
        full=full,
    )


def estimate(
    input_path: PathLike,
    *,
    factors: PathLike | None = None,
    k: int | None = None,
    k_max: int | None = None,
    alpha: float | None = None,
    demean: str = "none",
    solver: str = "auto",
    zero_beta: bool = False,
    full: bool = False,
    threads: int | None = None,
    binary: PathLike | None = None,
) -> dict[str, Any]:
    """Run the full ``factor-cli estimate`` pipeline on a CSV file."""
    return FactorEngine(binary=binary, threads=threads).estimate(
        input_path,
        factors=factors,
        k=k,
        k_max=k_max,
        alpha=alpha,
        demean=demean,
        solver=solver,
        zero_beta=zero_beta,
        full=full,
    )


def _run_example() -> None:
    """Runnable end-to-end showcase across all 5 estimators + doctests."""
    import doctest

    failures, attempted = doctest.testmod(verbose=False)
    if failures > 0:
        raise SystemExit(f"doctest failed: {failures}/{attempted}")

    engine = FactorEngine()
    meta = engine.info()
    print(f"factor-cli {meta['version']} ({engine.binary}) | doctests: {attempted} passed")

    rng = np.random.default_rng(42)
    n_assets, n_periods, n_chars, k = 40, 80, 5, 3
    z = rng.normal(0.0, 1.0, size=(n_periods, n_assets, n_chars))
    z[:, :, 0] = 1.0
    gamma_true = np.zeros((n_chars, k))
    gamma_true[1, 0] = 1.0
    gamma_true[2, 1] = 1.0
    gamma_true[3, 2] = 1.0
    f_true = rng.normal(0.008, 0.04, size=(k, n_periods))
    returns = np.empty((n_assets, n_periods), dtype=np.float64)
    for t in range(n_periods):
        returns[:, t] = z[t] @ gamma_true @ f_true[:, t] + rng.normal(0.0, 0.015, size=n_assets)

    pca_res = engine.pca(returns, k=k, k_max=6)
    ipca_res = engine.ipca(returns, z, k=k, include_alpha=False)
    candidates = np.vstack([f_true[0] + rng.normal(0.0, 0.01, n_periods), rng.normal(0.0, 0.03, n_periods)])
    gx_res = engine.three_pass(returns, candidates, k=k, factor_names=["TRUE_NOISY", "SPURIOUS"])
    hlz_res = engine.hlz(np.array([4.6, 3.7, 2.5, 1.8, 0.6]), alpha=0.05)
    sh_res = engine.sharpe(f_true[:1], f_true[1:])

    print(
        f"1. PCA:       R2={pca_res['total_r2']:.4f}, loadings={pca_res['loadings'].shape}, "
        f"ICp1={pca_res['information_criteria']['k_opt_ic1']}"
    )
    print(
        f"2. IPCA:      R2={ipca_res['total_r2']:.4f}, gamma_beta={ipca_res['gamma_beta'].shape}, "
        f"iters={ipca_res['iterations']}"
    )
    print(
        f"3. 3-Pass:    R2_CS={gx_res['cross_sectional_r2']:.4f}, "
        f"premia={np.round(gx_res['risk_premia'], 5).tolist()}"
    )
    print(
        f"4. HLZ:       BHY_rej={hlz_res['n_rejected_bhy']}/{hlz_res['m_effective']}, "
        f"bhy_t_hurdle={hlz_res['hurdles']['bhy_first_t_hurdle']:.3f}"
    )
    print(
        f"5. Sharpe:    Delta_Sh2={sh_res['delta_sh2']:.4f}, "
        f"GRS F({sh_res['df1']},{sh_res['df2']})={sh_res['grs_f_stat']:.3f} (p={sh_res['p_value']:.3e})"
    )


if __name__ == "__main__":
    _run_example()
