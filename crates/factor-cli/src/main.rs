//! Zero-dependency production CLI front-end for `factor-core`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use factor_core::io::{read_csv_file, CsvConfig, CsvTable, JsonValue};
use factor_core::pca::DemeanMode;
use factor_core::stats::{student_t_two_sided_pvalue, HacConfig};
use factor_core::{
    asymptotic_pca, available_parallelism_count, barillas_shanken_hac_spanning_test,
    barillas_shanken_non_nested_test, barillas_shanken_spanning_test, build_managed_portfolios,
    current_num_threads, evaluate_factor_zoo, fit_ipca, fit_ipca_managed, giglio_xiu_three_pass,
    hlz_haircut_sharpe, pca_factor_premia_inference, romano_wolf_stepdown_fwer,
    simulate_benchmark_panel, simulate_factor_zoo, squared_sharpe, with_num_threads,
    BenchmarkDgpConfig, CharacteristicTransform, EigenConfig, EigenSolverMethod, EquityPanel,
    FactorError, FactorHypothesis, FactorZooDgpConfig, IpcaConfig, Matrix, MultipleTestingConfig,
    PcaConfig, PcaDualForm, Result, SharpeTestConfig, ThreePassConfig,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "\
factor-cli {VERSION} — Empirical Asset Pricing in Pure Base Rust

USAGE:
    factor-cli <COMMAND> [OPTIONS]

COMMANDS:
    estimate        Run estimator pipeline on CSV data and emit JSON with elapsed_ms
    parity          Run exact parity suite on CSV data and write full machine-readable JSON
    bench           Run cold + warm end-to-end timings and emit median ms + key estimates
    demo            Run self-contained synthetic example across all 5 core estimators
    info            Print library version, estimators, and benchmark presets (JSON)
    pca             Run Connor-Korajczyk (1986) asymptotic PCA + Bai-Ng / Ahn-Horenstein criteria
    ipca            Run Kelly-Pruitt-Su (2019) Instrumented PCA (ALS)
    three-pass      Run Giglio-Xiu (2021) 3-pass omitted-factor-robust estimator
    hlz             Run Harvey-Liu-Zhu (2016) Bonferroni/Holm/BH/BHY multiple testing
    sharpe          Run Barillas-Shanken (2017) squared Sharpe alpha & GRS spanning test
    help            Show this help message
    version         Show version string

COMMON OPTIONS:
    --input <PATH>                Input CSV file (wide returns, long IPCA panel, or HLZ t-stats)
    --output <PATH>               Write JSON output to file (in addition to stdout)
    --threads <N>                 Worker thread count for std::thread::scope (default: auto)
    --runs <R>                    Number of warm timing runs for bench (default: 3)
    --preset <benchmark|parity>   Built-in synthetic DGP preset (default: parity)
    --returns <PATH>              CSV file of N x T excess returns
    --factors <PATH>              CSV file of D x T candidate/test factors
    --benchmark <PATH>            CSV file of K1 x T benchmark factors for sharpe spanning test
    -k, --factors-count <K>       Number of latent factors K (default: 5, clamped to valid domain)
    --k-max <KMAX>                Max factors for Bai-Ng / Ahn-Horenstein IC
    --alpha <ALPHA>               Significance level for hlz (default: 0.05)
    --demean <none|ts|cs|double>  PCA demeaning mode (default: none)
    --include-alpha               Estimate unrestricted IPCA with Gamma_alpha
    --zero-beta                   Include zero-beta rate in Giglio-Xiu Pass 2
    --solver <auto|jacobi|lanczos> Eigensolver backend (default: auto)
    --skip-cols <N>               Leading identifier columns to skip in wide CSV
    --json                        Emit structured JSON output
    --full                        Include full matrices/tables (loadings, factors, gamma_beta, tests, cov) in JSON
    -h, --help                    Show help
    -V, --version                 Show version"
    );
}

#[derive(Default)]
struct CliOpts {
    preset: Option<String>,
    returns_path: Option<String>,
    factors_path: Option<String>,
    benchmark_path: Option<String>,
    input_path: Option<String>,
    output_path: Option<String>,
    k: Option<usize>,
    k_max: Option<usize>,
    alpha: Option<f64>,
    runs: Option<usize>,
    threads: Option<usize>,
    demean: Option<String>,
    include_alpha: bool,
    zero_beta: bool,
    solver: Option<String>,
    skip_cols: Option<usize>,
    json: bool,
    full: bool,
}

fn parse_opts(args: &[String]) -> Result<CliOpts> {
    let mut opts = CliOpts::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx).cloned().ok_or_else(|| {
                FactorError::invalid_parameter(name, "<missing>", "flag requires a value")
            })
        };
        match flag {
            "--preset" => opts.preset = Some(next_val(&mut i, "--preset")?),
            "--returns" => opts.returns_path = Some(next_val(&mut i, "--returns")?),
            "--factors" => opts.factors_path = Some(next_val(&mut i, "--factors")?),
            "--benchmark" => opts.benchmark_path = Some(next_val(&mut i, "--benchmark")?),
            "--input" => opts.input_path = Some(next_val(&mut i, "--input")?),
            "--output" => opts.output_path = Some(next_val(&mut i, "--output")?),
            "-k" | "--k" | "--factors-count" => {
                let s = next_val(&mut i, "--factors-count")?;
                let v: usize = s.parse().map_err(|_| {
                    FactorError::invalid_parameter("k", &s, "must be a positive integer")
                })?;
                if v == 0 {
                    return Err(FactorError::invalid_parameter(
                        "k",
                        "0",
                        "must be at least 1",
                    ));
                }
                opts.k = Some(v);
            }
            "--k-max" => {
                let s = next_val(&mut i, "--k-max")?;
                let v: usize = s.parse().map_err(|_| {
                    FactorError::invalid_parameter("k_max", &s, "must be a positive integer")
                })?;
                if v == 0 {
                    return Err(FactorError::invalid_parameter(
                        "k_max",
                        "0",
                        "must be at least 1",
                    ));
                }
                opts.k_max = Some(v);
            }
            "--alpha" => {
                let s = next_val(&mut i, "--alpha")?;
                let v: f64 = s.parse().map_err(|_| {
                    FactorError::invalid_parameter("alpha", &s, "must be a valid float in (0, 1)")
                })?;
                opts.alpha = Some(v);
            }
            "--runs" => {
                let s = next_val(&mut i, "--runs")?;
                let v: usize = s.parse().map_err(|_| {
                    FactorError::invalid_parameter("runs", &s, "must be a positive integer")
                })?;
                if v == 0 {
                    return Err(FactorError::invalid_parameter(
                        "runs",
                        "0",
                        "must be at least 1",
                    ));
                }
                opts.runs = Some(v);
            }
            "--threads" => {
                let s = next_val(&mut i, "--threads")?;
                let v: usize = s.parse().map_err(|_| {
                    FactorError::invalid_parameter("threads", &s, "must be a positive integer")
                })?;
                if v == 0 {
                    return Err(FactorError::invalid_parameter(
                        "threads",
                        "0",
                        "must be at least 1",
                    ));
                }
                opts.threads = Some(v);
            }
            "--skip-cols" => {
                let s = next_val(&mut i, "--skip-cols")?;
                let v: usize = s.parse().map_err(|_| {
                    FactorError::invalid_parameter(
                        "skip_cols",
                        &s,
                        "must be a non-negative integer",
                    )
                })?;
                opts.skip_cols = Some(v);
            }
            "--demean" => opts.demean = Some(next_val(&mut i, "--demean")?),
            "--solver" => opts.solver = Some(next_val(&mut i, "--solver")?),
            "--include-alpha" => opts.include_alpha = true,
            "--zero-beta" => opts.zero_beta = true,
            "--json" => opts.json = true,
            "--full" => opts.full = true,
            other => {
                return Err(FactorError::invalid_parameter(
                    "option",
                    other,
                    "unrecognized CLI flag",
                ));
            }
        }
        i += 1;
    }
    Ok(opts)
}

fn parse_solver(s: Option<&str>) -> Result<EigenSolverMethod> {
    match s.unwrap_or("auto") {
        "auto" => Ok(EigenSolverMethod::Auto),
        "jacobi" => Ok(EigenSolverMethod::CyclicJacobi),
        "lanczos" => Ok(EigenSolverMethod::SymmetricLanczos),
        other => Err(FactorError::invalid_parameter(
            "solver",
            other,
            "must be one of: auto, jacobi, lanczos",
        )),
    }
}

fn parse_demean(s: Option<&str>) -> Result<DemeanMode> {
    match s.unwrap_or("none") {
        "none" => Ok(DemeanMode::None),
        "ts" | "time" | "time_series" => Ok(DemeanMode::TimeSeries),
        "cs" | "cross" | "cross_section" => Ok(DemeanMode::CrossSection),
        "double" | "both" => Ok(DemeanMode::Double),
        other => Err(FactorError::invalid_parameter(
            "demean",
            other,
            "must be one of: none, ts, cs, double",
        )),
    }
}

fn preset_config(preset: Option<&str>) -> Result<BenchmarkDgpConfig> {
    match preset.unwrap_or("parity") {
        "parity" => Ok(BenchmarkDgpConfig::parity_preset()),
        "benchmark" => Ok(BenchmarkDgpConfig::full_benchmark()),
        other => Err(FactorError::invalid_parameter(
            "preset",
            other,
            "must be 'parity' or 'benchmark'",
        )),
    }
}

fn matrix_to_json(m: &Matrix) -> JsonValue {
    let rows = m.nrows();
    let cols = m.ncols();
    let data = m.as_slice();
    let arr = (0..rows)
        .map(|r| JsonValue::from_f64_slice(&data[r * cols..(r + 1) * cols]))
        .collect();
    JsonValue::Array(arr)
}

fn dual_form_str(dual: PcaDualForm) -> &'static str {
    match dual {
        PcaDualForm::SmallT => "small_t",
        PcaDualForm::SmallN => "small_n",
    }
}

fn write_and_print_json(output_path: Option<&str>, payload: &JsonValue) -> Result<()> {
    let text = payload.to_pretty_string(2);
    if let Some(path_str) = output_path {
        let path = Path::new(path_str);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, format!("{text}\n"))?;
    }
    println!("{text}");
    Ok(())
}

fn require_input<'a>(opts: &'a CliOpts, cmd: &str) -> Result<&'a str> {
    opts.input_path
        .as_deref()
        .or(opts.returns_path.as_deref())
        .ok_or_else(|| {
            FactorError::invalid_parameter(
                "--input",
                "<missing>",
                format!("command '{cmd}' requires --input <csv>"),
            )
        })
}

enum LoadedDataset {
    LongPanel {
        panel: EquityPanel,
    },
    WidePanel {
        panel: EquityPanel,
        skipped_cols: usize,
    },
    FactorZoo {
        hypotheses: Vec<FactorHypothesis>,
    },
}

fn parse_cell_optional_f64(cell: &str, line: usize, col: usize) -> Result<Option<f64>> {
    let trimmed = cell.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let v: f64 = trimmed.parse().map_err(|_| {
        FactorError::parse_error(line, col, format!("failed to parse '{trimmed}' as f64"))
    })?;
    if !v.is_finite() {
        return Err(FactorError::non_finite("parse_csv_matrix", line, col, v));
    }
    Ok(Some(v))
}

fn detect_long_panel_columns(headers: &[String]) -> Option<(usize, usize, usize, Vec<usize>)> {
    let lower: Vec<String> = headers
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    let find_any =
        |keys: &[&str]| -> Option<usize> { lower.iter().position(|h| keys.iter().any(|k| h == k)) };
    let asset_col = find_any(&[
        "asset", "asset_id", "permno", "ticker", "id", "entity", "stock",
    ])?;
    let period_col = find_any(&["period", "date", "obs_date", "month", "time", "t"])?;
    let ret_col = find_any(&["ret", "return", "excess_return", "excess_ret", "r"])?;
    if asset_col == period_col || asset_col == ret_col || period_col == ret_col {
        return None;
    }
    let char_cols: Vec<usize> = (0..headers.len())
        .filter(|&c| c != asset_col && c != period_col && c != ret_col)
        .collect();
    if char_cols.is_empty() {
        return None;
    }
    Some((asset_col, period_col, ret_col, char_cols))
}

fn is_hlz_table(tbl: &CsvTable, skip_cols_opt: Option<usize>) -> bool {
    if skip_cols_opt.is_some() {
        return false;
    }
    let ncols = tbl.ncols();
    if !(2..=3).contains(&ncols) || tbl.nrows() == 0 {
        return false;
    }
    let has_t_header = tbl.headers.iter().any(|h| {
        let l = h.trim().to_ascii_lowercase();
        l == "t_stat" || l == "tstat" || l == "t_value" || l == "t"
    });
    if has_t_header {
        return true;
    }
    if ncols == 2 {
        let col0_non_numeric = tbl
            .rows
            .iter()
            .any(|r| r.first().is_some_and(|c| c.trim().parse::<f64>().is_err()));
        let col1_numeric = tbl
            .rows
            .iter()
            .all(|r| r.get(1).is_some_and(|c| c.trim().parse::<f64>().is_ok()));
        return col0_non_numeric && col1_numeric;
    }
    false
}

fn load_hlz_from_table(tbl: &CsvTable) -> Result<Vec<FactorHypothesis>> {
    let lower: Vec<String> = tbl
        .headers
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    let t_col = lower
        .iter()
        .position(|h| h == "t_stat" || h == "tstat" || h == "t_value" || h == "t")
        .unwrap_or(1);
    let name_col = lower
        .iter()
        .position(|h| h == "name" || h == "factor" || h == "factor_name" || h == "id")
        .unwrap_or(if t_col == 0 { 1 } else { 0 });
    let df_col = lower
        .iter()
        .position(|h| h == "df" || h == "dof" || h == "degrees_of_freedom")
        .or_else(|| {
            if tbl.ncols() == 3 && name_col != 2 && t_col != 2 {
                Some(2)
            } else {
                None
            }
        });

    let names = tbl.col_str(name_col)?;
    let t_stats = tbl.col_f64(t_col)?;
    let dfs = match df_col {
        Some(c) => Some(tbl.col_f64(c)?),
        None => None,
    };

    Ok(names
        .into_iter()
        .zip(t_stats)
        .enumerate()
        .map(|(idx, (name, t))| match &dfs {
            Some(df_vec) => FactorHypothesis::with_df(name, t, df_vec[idx]),
            None => FactorHypothesis::new(name, t),
        })
        .collect())
}

fn build_long_panel(
    tbl: &CsvTable,
    asset_col: usize,
    period_col: usize,
    ret_col: usize,
    char_cols: &[usize],
) -> Result<EquityPanel> {
    let mut asset_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut period_map: BTreeMap<String, usize> = BTreeMap::new();
    for row in &tbl.rows {
        asset_map.entry(row[asset_col].clone()).or_insert(0);
        period_map.entry(row[period_col].clone()).or_insert(0);
    }
    let asset_ids: Vec<String> = asset_map.keys().cloned().collect();
    let period_labels: Vec<String> = period_map.keys().cloned().collect();
    for (idx, v) in asset_map.values_mut().enumerate() {
        *v = idx;
    }
    for (idx, v) in period_map.values_mut().enumerate() {
        *v = idx;
    }

    let n = asset_ids.len();
    let t = period_labels.len();
    let l = char_cols.len();
    if n < 2 || t < 2 {
        return Err(FactorError::insufficient_observations(
            2,
            n.min(t),
            "long panel CSV requires at least 2 assets and 2 periods",
        ));
    }

    let mut r_data = vec![0.0_f64; n * t];
    let mut mask = vec![false; n * t];
    let mut z_flat = vec![0.0_f64; t * n * l];

    for (r_idx, row) in tbl.rows.iter().enumerate() {
        let a_idx = *asset_map.get(&row[asset_col]).ok_or_else(|| {
            FactorError::parse_error(r_idx + 1, asset_col + 1, "missing asset key")
        })?;
        let p_idx = *period_map.get(&row[period_col]).ok_or_else(|| {
            FactorError::parse_error(r_idx + 1, period_col + 1, "missing period key")
        })?;
        let r_val = parse_cell_optional_f64(&row[ret_col], r_idx + 1, ret_col + 1)?;
        if let Some(rv) = r_val {
            r_data[a_idx * t + p_idx] = rv;
            mask[a_idx * t + p_idx] = true;
            let z_off = p_idx * n * l + a_idx * l;
            for (c_out, &c_src) in char_cols.iter().enumerate() {
                let zv = parse_cell_optional_f64(&row[c_src], r_idx + 1, c_src + 1)?.ok_or_else(
                    || {
                        FactorError::parse_error(
                            r_idx + 1,
                            c_src + 1,
                            "missing characteristic value for observed return",
                        )
                    },
                )?;
                z_flat[z_off + c_out] = zv;
            }
        }
    }

    let mut chars = Vec::with_capacity(t);
    for p_idx in 0..t {
        let start = p_idx * n * l;
        chars.push(Matrix::from_vec(
            n,
            l,
            z_flat[start..start + n * l].to_vec(),
        )?);
    }

    let returns = Matrix::from_vec(n, t, r_data)?;
    let mut panel = EquityPanel::with_characteristics(returns, chars)?;
    if mask.iter().any(|&obs| !obs) {
        panel = panel.with_observed_mask(mask)?;
    }
    panel.asset_ids = Some(asset_ids);
    panel.period_labels = Some(period_labels);
    panel.characteristic_names = Some(char_cols.iter().map(|&c| tbl.headers[c].clone()).collect());
    Ok(panel)
}

fn auto_detect_skip_cols(tbl: &CsvTable) -> usize {
    let ncols = tbl.ncols();
    let mut skip = 0usize;
    while skip < ncols {
        let is_numeric = tbl.rows.iter().all(|row| {
            let cell = row[skip].trim();
            cell.is_empty() || cell.parse::<f64>().is_ok()
        });
        if is_numeric {
            break;
        }
        skip += 1;
    }
    skip
}

fn load_wide_panel(tbl: &CsvTable, skip_cols: usize) -> Result<EquityPanel> {
    let nrows = tbl.nrows();
    let total_cols = tbl.ncols();
    if nrows == 0 {
        return Err(FactorError::insufficient_observations(1, 0, "wide CSV"));
    }
    if skip_cols >= total_cols {
        return Err(FactorError::invalid_parameter(
            "skip_cols",
            format!("{skip_cols}"),
            format!("no numeric columns remain after skipping {skip_cols} of {total_cols} columns"),
        ));
    }
    let ncols = total_cols - skip_cols;
    let mut data = vec![0.0_f64; nrows * ncols];
    let mut mask = vec![true; nrows * ncols];
    let mut has_missing = false;

    for (r_idx, row) in tbl.rows.iter().enumerate() {
        for (c_out, c_src) in (skip_cols..total_cols).enumerate() {
            match parse_cell_optional_f64(&row[c_src], r_idx + 1, c_src + 1)? {
                Some(v) => data[r_idx * ncols + c_out] = v,
                None => {
                    mask[r_idx * ncols + c_out] = false;
                    has_missing = true;
                }
            }
        }
    }

    let returns = Matrix::from_vec(nrows, ncols, data)?;
    let mut panel = EquityPanel::from_returns(returns)?;
    if has_missing {
        panel = panel.with_observed_mask(mask)?;
    }
    if skip_cols > 0 {
        panel.asset_ids = Some(tbl.rows.iter().map(|r| r[0].clone()).collect());
    }
    if !tbl.headers.is_empty() {
        panel.period_labels = Some(tbl.headers[skip_cols..].to_vec());
    }
    Ok(panel)
}

fn load_dataset(path: &str, skip_cols_opt: Option<usize>) -> Result<LoadedDataset> {
    let tbl = read_csv_file(Path::new(path), CsvConfig::default())?;
    if tbl.nrows() == 0 {
        return Err(FactorError::insufficient_observations(1, 0, path));
    }

    if skip_cols_opt.is_none() {
        if let Some((a_col, p_col, r_col, c_cols)) = detect_long_panel_columns(&tbl.headers) {
            let panel = build_long_panel(&tbl, a_col, p_col, r_col, &c_cols)?;
            return Ok(LoadedDataset::LongPanel { panel });
        }
    }

    if is_hlz_table(&tbl, skip_cols_opt) {
        let hypotheses = load_hlz_from_table(&tbl)?;
        return Ok(LoadedDataset::FactorZoo { hypotheses });
    }

    let skip_cols = skip_cols_opt.unwrap_or_else(|| auto_detect_skip_cols(&tbl));
    let panel = load_wide_panel(&tbl, skip_cols)?;
    Ok(LoadedDataset::WidePanel {
        panel,
        skipped_cols: skip_cols,
    })
}

fn load_factors_matrix(path: &str, skip_cols_opt: Option<usize>) -> Result<Matrix> {
    let (mat, _) = load_factors_with_names(path, skip_cols_opt)?;
    Ok(mat)
}

fn load_factors_with_names(
    path: &str,
    skip_cols_opt: Option<usize>,
) -> Result<(Matrix, Option<Vec<String>>)> {
    let tbl = read_csv_file(Path::new(path), CsvConfig::default())?;
    let skip = skip_cols_opt.unwrap_or_else(|| auto_detect_skip_cols(&tbl));
    let names = if skip > 0 {
        Some(tbl.col_str(0)?)
    } else {
        None
    };
    let mat = tbl.to_numeric_matrix(skip)?;
    Ok((mat, names))
}

fn resolve_k(min_dim: usize, requested: Option<usize>) -> Result<usize> {
    if min_dim == 0 {
        return Err(FactorError::insufficient_observations(1, 0, "resolve_k"));
    }
    match requested {
        Some(k) => {
            if k > min_dim {
                return Err(FactorError::invalid_parameter(
                    "k",
                    format!("{k}"),
                    format!("must satisfy 1 <= k <= min(N, T) ({min_dim})"),
                ));
            }
            Ok(k)
        }
        None => Ok(5.min(min_dim.saturating_sub(1)).max(1)),
    }
}

fn hlz_result_to_json(res: &factor_core::MultipleTestingResult, include_tests: bool) -> JsonValue {
    let mut entries = vec![
        (
            "m_effective".to_string(),
            JsonValue::Int(res.m_effective as i64),
        ),
        ("alpha".to_string(), JsonValue::Number(res.config.alpha)),
        ("c_m".to_string(), JsonValue::Number(res.c_m)),
        (
            "n_rejected_raw".to_string(),
            JsonValue::Int(res.n_rejected_raw as i64),
        ),
        (
            "n_rejected_bonferroni".to_string(),
            JsonValue::Int(res.n_rejected_bonferroni as i64),
        ),
        (
            "n_rejected_holm".to_string(),
            JsonValue::Int(res.n_rejected_holm as i64),
        ),
        (
            "n_rejected_bh".to_string(),
            JsonValue::Int(res.n_rejected_bh as i64),
        ),
        (
            "n_rejected_bhy".to_string(),
            JsonValue::Int(res.n_rejected_bhy as i64),
        ),
        (
            "hurdles".to_string(),
            JsonValue::Object(vec![
                (
                    "single_test_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.single_test_t_hurdle),
                ),
                (
                    "bonferroni_p_cutoff".to_string(),
                    JsonValue::Number(res.hurdles.bonferroni_p_cutoff),
                ),
                (
                    "bonferroni_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.bonferroni_t_hurdle),
                ),
                (
                    "holm_min_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.holm_min_t_hurdle),
                ),
                (
                    "bh_first_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.bh_first_t_hurdle),
                ),
                (
                    "bhy_first_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.bhy_first_t_hurdle),
                ),
                (
                    "bhy_median_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.bhy_median_t_hurdle),
                ),
                (
                    "bhy_last_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.bhy_last_t_hurdle),
                ),
                (
                    "empirical_bhy_t_hurdle".to_string(),
                    JsonValue::Number(res.hurdles.empirical_bhy_t_hurdle),
                ),
            ]),
        ),
    ];
    if include_tests {
        let tests_json = res
            .tests
            .iter()
            .map(|t| {
                JsonValue::Object(vec![
                    ("name".to_string(), JsonValue::String(t.name.clone())),
                    (
                        "original_index".to_string(),
                        JsonValue::Int(t.original_index as i64),
                    ),
                    ("rank".to_string(), JsonValue::Int(t.rank as i64)),
                    ("t_stat".to_string(), JsonValue::Number(t.t_stat)),
                    ("raw_p_value".to_string(), JsonValue::Number(t.raw_p_value)),
                    (
                        "p_bonferroni".to_string(),
                        JsonValue::Number(t.p_bonferroni),
                    ),
                    ("p_holm".to_string(), JsonValue::Number(t.p_holm)),
                    ("p_bh".to_string(), JsonValue::Number(t.p_bh)),
                    ("p_bhy".to_string(), JsonValue::Number(t.p_bhy)),
                    (
                        "reject_bonferroni".to_string(),
                        JsonValue::Bool(t.reject_bonferroni),
                    ),
                    ("reject_holm".to_string(), JsonValue::Bool(t.reject_holm)),
                    ("reject_bh".to_string(), JsonValue::Bool(t.reject_bh)),
                    ("reject_bhy".to_string(), JsonValue::Bool(t.reject_bhy)),
                ])
            })
            .collect();
        entries.push(("tests".to_string(), JsonValue::Array(tests_json)));
    }
    JsonValue::Object(entries)
}

fn ipca_result_to_json(res: &factor_core::IpcaResult, full: bool) -> JsonValue {
    let mut entries = vec![
        ("converged".to_string(), JsonValue::Bool(res.converged)),
        (
            "iterations".to_string(),
            JsonValue::Int(res.iterations as i64),
        ),
        ("final_diff".to_string(), JsonValue::Number(res.final_diff)),
        ("total_r2".to_string(), JsonValue::Number(res.total_r2)),
        (
            "predictive_r2".to_string(),
            JsonValue::Number(res.predictive_r2),
        ),
        (
            "managed_total_r2".to_string(),
            JsonValue::Number(res.managed_total_r2),
        ),
        (
            "managed_predictive_r2".to_string(),
            JsonValue::Number(res.managed_predictive_r2),
        ),
        (
            "factor_means".to_string(),
            JsonValue::from_f64_slice(&res.factor_means),
        ),
        (
            "initial_objective".to_string(),
            JsonValue::Number(res.objective_history.first().copied().unwrap_or(0.0)),
        ),
        (
            "final_objective".to_string(),
            JsonValue::Number(res.objective_history.last().copied().unwrap_or(0.0)),
        ),
    ];
    if full {
        entries.push(("gamma_beta".to_string(), matrix_to_json(&res.gamma_beta)));
        entries.push((
            "gamma_alpha".to_string(),
            match &res.gamma_alpha {
                Some(ga) => JsonValue::from_f64_slice(ga),
                None => JsonValue::Null,
            },
        ));
        entries.push(("factor_cov".to_string(), matrix_to_json(&res.factor_cov)));
        entries.push(("factors".to_string(), matrix_to_json(&res.factors)));
    }
    JsonValue::Object(entries)
}

fn three_pass_result_to_json(res: &factor_core::ThreePassResult, full: bool) -> JsonValue {
    let diag_json: Vec<JsonValue> = res
        .diagnostics
        .iter()
        .map(|d| {
            let mut item = vec![
                ("name".to_string(), JsonValue::String(d.name.clone())),
                (
                    "risk_premium".to_string(),
                    JsonValue::Number(d.risk_premium),
                ),
                (
                    "std_error_iid".to_string(),
                    JsonValue::Number(d.std_error_iid),
                ),
                (
                    "std_error_hac".to_string(),
                    JsonValue::Number(d.std_error_hac),
                ),
                ("t_stat_iid".to_string(), JsonValue::Number(d.t_stat_iid)),
                ("t_stat_hac".to_string(), JsonValue::Number(d.t_stat_hac)),
                ("p_value_iid".to_string(), JsonValue::Number(d.p_value_iid)),
                ("p_value_hac".to_string(), JsonValue::Number(d.p_value_hac)),
                ("r_squared".to_string(), JsonValue::Number(d.r_squared)),
                ("weak_f_stat".to_string(), JsonValue::Number(d.weak_f_stat)),
                (
                    "weak_f_pvalue".to_string(),
                    JsonValue::Number(d.weak_f_pvalue),
                ),
                (
                    "is_weak_warning".to_string(),
                    JsonValue::Bool(d.is_weak_warning),
                ),
                (
                    "measurement_error_var".to_string(),
                    JsonValue::Number(d.measurement_error_var),
                ),
            ];
            if full {
                item.push(("eta".to_string(), JsonValue::from_f64_slice(&d.eta)));
            }
            JsonValue::Object(item)
        })
        .collect();

    let mut entries = vec![
        (
            "n_factors".to_string(),
            JsonValue::Int(res.n_factors as i64),
        ),
        (
            "latent_risk_premia".to_string(),
            JsonValue::from_f64_slice(&res.latent_risk_premia),
        ),
        (
            "zero_beta_rate".to_string(),
            match res.zero_beta_rate {
                Some(z) => JsonValue::Number(z),
                None => JsonValue::Null,
            },
        ),
        (
            "risk_premia".to_string(),
            JsonValue::from_f64_slice(&res.risk_premia),
        ),
        (
            "cross_sectional_r2".to_string(),
            JsonValue::Number(res.cross_sectional_r2),
        ),
        (
            "pca_total_r2".to_string(),
            JsonValue::Number(res.pca_total_r2),
        ),
        ("diagnostics".to_string(), JsonValue::Array(diag_json)),
    ];
    if full {
        entries.push(("cov_iid".to_string(), matrix_to_json(&res.cov_iid)));
        entries.push(("cov_hac".to_string(), matrix_to_json(&res.cov_hac)));
    }
    JsonValue::Object(entries)
}

fn pca_result_to_json(
    res: &factor_core::PcaResult,
    n_assets: usize,
    n_periods: usize,
    k: usize,
    full: bool,
) -> JsonValue {
    let mut entries = vec![
        ("n_assets".to_string(), JsonValue::Int(n_assets as i64)),
        ("n_periods".to_string(), JsonValue::Int(n_periods as i64)),
        ("k".to_string(), JsonValue::Int(k as i64)),
        (
            "dual_form".to_string(),
            JsonValue::String(dual_form_str(res.dual_form).to_string()),
        ),
        (
            "eigenvalues".to_string(),
            JsonValue::from_f64_slice(&res.eigenvalues),
        ),
        (
            "explained_variance_ratio".to_string(),
            JsonValue::from_f64_slice(&res.explained_variance_ratio),
        ),
        (
            "cumulative_variance_ratio".to_string(),
            JsonValue::from_f64_slice(&res.cumulative_variance_ratio),
        ),
        ("total_r2".to_string(), JsonValue::Number(res.total_r2)),
        (
            "sigma_sq_hat".to_string(),
            JsonValue::Number(res.sigma_sq_hat),
        ),
    ];
    if let Some(ic) = &res.information_criteria {
        let mut ic_entries = vec![
            ("k_max".to_string(), JsonValue::Int(ic.k_max as i64)),
            ("k_opt_ic1".to_string(), JsonValue::Int(ic.k_opt_ic1 as i64)),
            ("k_opt_ic2".to_string(), JsonValue::Int(ic.k_opt_ic2 as i64)),
            ("k_opt_ic3".to_string(), JsonValue::Int(ic.k_opt_ic3 as i64)),
            ("k_opt_er".to_string(), JsonValue::Int(ic.k_opt_er as i64)),
            ("k_opt_gr".to_string(), JsonValue::Int(ic.k_opt_gr as i64)),
        ];
        if full {
            ic_entries.push((
                "mse_by_k".to_string(),
                JsonValue::from_f64_slice(&ic.mse_by_k),
            ));
            ic_entries.push(("ic_p1".to_string(), JsonValue::from_f64_slice(&ic.ic_p1)));
            ic_entries.push(("ic_p2".to_string(), JsonValue::from_f64_slice(&ic.ic_p2)));
            ic_entries.push(("ic_p3".to_string(), JsonValue::from_f64_slice(&ic.ic_p3)));
            ic_entries.push(("pc_p1".to_string(), JsonValue::from_f64_slice(&ic.pc_p1)));
            ic_entries.push(("pc_p2".to_string(), JsonValue::from_f64_slice(&ic.pc_p2)));
            ic_entries.push(("pc_p3".to_string(), JsonValue::from_f64_slice(&ic.pc_p3)));
            ic_entries.push((
                "er_ratio".to_string(),
                JsonValue::from_f64_slice(&ic.er_ratio),
            ));
            ic_entries.push((
                "gr_ratio".to_string(),
                JsonValue::from_f64_slice(&ic.gr_ratio),
            ));
        }
        entries.push((
            "information_criteria".to_string(),
            JsonValue::Object(ic_entries),
        ));
    }
    if full {
        entries.push(("loadings".to_string(), matrix_to_json(&res.loadings)));
        entries.push(("factors".to_string(), matrix_to_json(&res.factors)));
        if res.asset_r2.len() <= 1000 {
            entries.push((
                "asset_r2".to_string(),
                JsonValue::from_f64_slice(&res.asset_r2),
            ));
        }
    }
    JsonValue::Object(entries)
}

fn premia_inference_to_json(summary: &[factor_core::PcaFactorPremiaSummary]) -> JsonValue {
    JsonValue::Array(
        summary
            .iter()
            .map(|s| {
                JsonValue::Object(vec![
                    (
                        "factor_index".to_string(),
                        JsonValue::Int(s.factor_index as i64),
                    ),
                    ("mean".to_string(), JsonValue::Number(s.mean)),
                    ("se_iid".to_string(), JsonValue::Number(s.se_iid)),
                    ("se_hac".to_string(), JsonValue::Number(s.se_hac)),
                    ("t_stat_iid".to_string(), JsonValue::Number(s.t_stat_iid)),
                    ("t_stat_hac".to_string(), JsonValue::Number(s.t_stat_hac)),
                    ("p_value_iid".to_string(), JsonValue::Number(s.p_value_iid)),
                    ("p_value_hac".to_string(), JsonValue::Number(s.p_value_hac)),
                ])
            })
            .collect(),
    )
}

fn compute_sharpe_suite_json(factors: &Matrix, full: bool) -> Result<JsonValue> {
    let k = factors.nrows();
    let t = factors.ncols();
    let cfg = SharpeTestConfig::default();
    if t <= k {
        return Ok(JsonValue::Object(vec![(
            "status".to_string(),
            JsonValue::String("skipped_insufficient_periods".to_string()),
        )]));
    }
    let sh = squared_sharpe(factors, &cfg)?;
    let mut sh_entries = vec![
        ("k_factors".to_string(), JsonValue::Int(sh.k_factors as i64)),
        ("t_obs".to_string(), JsonValue::Int(sh.t_obs as i64)),
        ("sh2_sample".to_string(), JsonValue::Number(sh.sh2_sample)),
        (
            "sh2_unbiased".to_string(),
            match sh.sh2_unbiased {
                Some(v) => JsonValue::Number(v),
                None => JsonValue::Null,
            },
        ),
        (
            "sharpe_sample".to_string(),
            JsonValue::Number(sh.sharpe_sample),
        ),
        (
            "sharpe_annualized".to_string(),
            JsonValue::Number(sh.sharpe_annualized),
        ),
        (
            "tangency_weights".to_string(),
            JsonValue::from_f64_slice(&sh.tangency_weights),
        ),
    ];
    if full {
        sh_entries.push((
            "mean_returns".to_string(),
            JsonValue::from_f64_slice(&sh.mean_returns),
        ));
        sh_entries.push(("cov_mle".to_string(), matrix_to_json(&sh.cov_mle)));
    }
    let mut root = vec![("squared_sharpe".to_string(), JsonValue::Object(sh_entries))];

    if k >= 2 && t > k + 1 {
        let k1 = (k / 2).max(1);
        let k2 = k - k1;
        let src = factors.as_slice();
        let f1 = Matrix::from_vec(k1, t, src[..k1 * t].to_vec())?;
        let f2 = Matrix::from_vec(k2, t, src[k1 * t..].to_vec())?;
        let span = barillas_shanken_spanning_test(&f1, &f2, &cfg)?;
        let mut span_entries = vec![
            ("k1".to_string(), JsonValue::Int(span.k1 as i64)),
            ("k2".to_string(), JsonValue::Int(span.k2 as i64)),
            (
                "sh2_benchmark".to_string(),
                JsonValue::Number(span.sh2_benchmark),
            ),
            (
                "sh2_combined".to_string(),
                JsonValue::Number(span.sh2_combined),
            ),
            ("delta_sh2".to_string(), JsonValue::Number(span.delta_sh2)),
            ("grs_f_stat".to_string(), JsonValue::Number(span.grs_f_stat)),
            ("df1".to_string(), JsonValue::Int(span.df1 as i64)),
            ("df2".to_string(), JsonValue::Int(span.df2 as i64)),
            ("p_value".to_string(), JsonValue::Number(span.p_value)),
            (
                "wald_chi2_stat".to_string(),
                JsonValue::Number(span.wald_chi2_stat),
            ),
            (
                "wald_chi2_pvalue".to_string(),
                JsonValue::Number(span.wald_chi2_pvalue),
            ),
        ];
        if full {
            span_entries.push((
                "alphas".to_string(),
                JsonValue::from_f64_slice(&span.alphas),
            ));
            span_entries.push((
                "alpha_se_ols".to_string(),
                JsonValue::from_f64_slice(&span.alpha_se_ols),
            ));
            span_entries.push((
                "alpha_t_ols".to_string(),
                JsonValue::from_f64_slice(&span.alpha_t_ols),
            ));
            span_entries.push(("betas".to_string(), matrix_to_json(&span.betas)));
        }
        root.push(("spanning_test".to_string(), JsonValue::Object(span_entries)));

        let hac_span = barillas_shanken_hac_spanning_test(&f1, &f2, &cfg)?;
        let mut hac_entries = vec![
            (
                "wald_hac_stat".to_string(),
                JsonValue::Number(hac_span.wald_hac_stat),
            ),
            (
                "wald_hac_pvalue".to_string(),
                JsonValue::Number(hac_span.wald_hac_pvalue),
            ),
        ];
        if full {
            hac_entries.push((
                "alpha_se_hac".to_string(),
                JsonValue::from_f64_slice(&hac_span.alpha_se_hac),
            ));
            hac_entries.push((
                "alpha_t_hac".to_string(),
                JsonValue::from_f64_slice(&hac_span.alpha_t_hac),
            ));
            hac_entries.push((
                "alpha_p_hac".to_string(),
                JsonValue::from_f64_slice(&hac_span.alpha_p_hac),
            ));
        }
        root.push((
            "hac_spanning_test".to_string(),
            JsonValue::Object(hac_entries),
        ));

        let cmp = barillas_shanken_non_nested_test("ModelA", &f1, "ModelB", &f2, &cfg)?;
        root.push((
            "non_nested_comparison".to_string(),
            JsonValue::Object(vec![
                ("sh2_a".to_string(), JsonValue::Number(cmp.sh2_a)),
                ("sh2_b".to_string(), JsonValue::Number(cmp.sh2_b)),
                ("diff_sh2".to_string(), JsonValue::Number(cmp.diff_sh2)),
                (
                    "se_diff_iid".to_string(),
                    JsonValue::Number(cmp.se_diff_iid),
                ),
                (
                    "se_diff_hac".to_string(),
                    JsonValue::Number(cmp.se_diff_hac),
                ),
                ("z_stat_iid".to_string(), JsonValue::Number(cmp.z_stat_iid)),
                ("z_stat_hac".to_string(), JsonValue::Number(cmp.z_stat_hac)),
                (
                    "p_value_iid".to_string(),
                    JsonValue::Number(cmp.p_value_iid),
                ),
                (
                    "p_value_hac".to_string(),
                    JsonValue::Number(cmp.p_value_hac),
                ),
                (
                    "is_degenerate_nested".to_string(),
                    JsonValue::Bool(cmp.is_degenerate_nested),
                ),
            ]),
        ));
    }

    Ok(JsonValue::Object(root))
}

fn asset_mean_hypotheses(panel: &EquityPanel) -> Result<Vec<FactorHypothesis>> {
    let n = panel.n_assets();
    let t = panel.n_periods();
    let data = panel.returns.as_slice();
    let mask = panel.observed_mask.as_deref();
    let mut hyps = Vec::with_capacity(n);

    for i in 0..n {
        let mut count = 0usize;
        let mut mean = 0.0_f64;
        let mut m2 = 0.0_f64;
        for p in 0..t {
            if mask.is_none_or(|m| m[i * t + p]) {
                let x = data[i * t + p];
                count += 1;
                let delta = x - mean;
                mean += delta / (count as f64);
                m2 += delta * (x - mean);
            }
        }
        let t_stat = if count >= 2 {
            let var_u = m2 / ((count - 1) as f64);
            let se = (var_u / (count as f64)).sqrt();
            if se > (1e-14 * mean.abs()).max(1e-300) {
                mean / se
            } else {
                0.0
            }
        } else {
            0.0
        };
        let label = panel
            .asset_ids
            .as_ref()
            .and_then(|ids| ids.get(i))
            .cloned()
            .unwrap_or_else(|| format!("ASSET_{:04}", i + 1));
        hyps.push(FactorHypothesis::new(label, t_stat));
    }
    Ok(hyps)
}

fn run_pipeline_on_dataset(
    dataset: &LoadedDataset,
    preloaded_factors: Option<&(Matrix, Option<Vec<String>>)>,
    opts: &CliOpts,
    full_parity: bool,
) -> Result<(String, JsonValue)> {
    let solver = parse_solver(opts.solver.as_deref())?;
    let demean = parse_demean(opts.demean.as_deref())?;
    let alpha = opts.alpha.unwrap_or(0.05);

    match dataset {
        LoadedDataset::FactorZoo { hypotheses } => {
            let cfg = MultipleTestingConfig {
                alpha,
                ..MultipleTestingConfig::default()
            };
            let res = evaluate_factor_zoo(hypotheses, &cfg)?;
            let obj = JsonValue::Object(vec![(
                "hlz".to_string(),
                hlz_result_to_json(&res, full_parity || hypotheses.len() <= 500),
            )]);
            Ok(("factor_zoo".to_string(), obj))
        }
        LoadedDataset::WidePanel {
            panel,
            skipped_cols,
        } => {
            let n = panel.n_assets();
            let t = panel.n_periods();
            let min_dim = n.min(t);
            let k = resolve_k(min_dim, opts.k)?;
            let k_max = opts.k_max.or_else(|| {
                if min_dim >= 2 {
                    Some(8.min(min_dim - 1))
                } else {
                    None
                }
            });

            let mut pca_cfg = PcaConfig::new(k);
            pca_cfg.solver = solver;
            pca_cfg.demean = demean;
            pca_cfg.max_factors_ic = k_max;
            let pca = asymptotic_pca(panel, &pca_cfg)?;

            let mut entries = vec![
                (
                    "skipped_cols".to_string(),
                    JsonValue::Int(*skipped_cols as i64),
                ),
                (
                    "pca".to_string(),
                    pca_result_to_json(&pca, n, t, k, full_parity),
                ),
            ];

            if full_parity && panel.observed_mask.is_none() && (4..=400).contains(&min_dim) {
                let mut cfg_jac = pca_cfg;
                cfg_jac.solver = EigenSolverMethod::CyclicJacobi;
                cfg_jac.max_factors_ic = None;
                let mut cfg_lan = pca_cfg;
                cfg_lan.solver = EigenSolverMethod::SymmetricLanczos;
                cfg_lan.max_factors_ic = None;
                if let (Ok(r_jac), Ok(r_lan)) = (
                    asymptotic_pca(panel, &cfg_jac),
                    asymptotic_pca(panel, &cfg_lan),
                ) {
                    let max_diff = r_jac
                        .eigenvalues
                        .iter()
                        .zip(r_lan.eigenvalues.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    entries.push((
                        "jacobi_vs_lanczos_max_eig_diff".to_string(),
                        JsonValue::Number(max_diff),
                    ));
                }
            }

            if t >= 2 {
                let premia = pca_factor_premia_inference(&pca.factors, &HacConfig::default())?;
                entries.push((
                    "premia_inference".to_string(),
                    premia_inference_to_json(&premia),
                ));
                entries.push((
                    "sharpe".to_string(),
                    compute_sharpe_suite_json(&pca.factors, full_parity)?,
                ));
            }

            let mt_cfg = MultipleTestingConfig {
                alpha,
                ..MultipleTestingConfig::default()
            };
            let asset_hyps = asset_mean_hypotheses(panel)?;
            if !asset_hyps.is_empty() {
                let hlz = evaluate_factor_zoo(&asset_hyps, &mt_cfg)?;
                entries.push((
                    "hlz_asset_means".to_string(),
                    hlz_result_to_json(&hlz, full_parity),
                ));
            }

            if let Some((candidates, cand_names)) = preloaded_factors {
                let mut gx_cfg = ThreePassConfig::new(
                    k.min(n.saturating_sub(2)).min(t.saturating_sub(2)).max(1),
                );
                gx_cfg.include_zero_beta = opts.zero_beta;
                gx_cfg.pca_solver = solver;
                let gx = giglio_xiu_three_pass(
                    &panel.returns,
                    candidates,
                    cand_names.as_deref(),
                    &gx_cfg,
                )?;
                entries.push((
                    "three_pass".to_string(),
                    three_pass_result_to_json(&gx, full_parity),
                ));
            }

            Ok(("wide_panel".to_string(), JsonValue::Object(entries)))
        }
        LoadedDataset::LongPanel { panel } => {
            let n = panel.n_assets();
            let t = panel.n_periods();
            let l = panel.n_characteristics().unwrap_or(0);
            let min_dim = n.min(t);
            let k = resolve_k(min_dim.min(l.max(1)), opts.k)?;
            let k_max = opts.k_max.or_else(|| {
                if min_dim >= 2 {
                    Some(8.min(min_dim - 1))
                } else {
                    None
                }
            });

            let mut pca_cfg = PcaConfig::new(k);
            pca_cfg.solver = solver;
            pca_cfg.demean = demean;
            pca_cfg.max_factors_ic = k_max;
            let pca = asymptotic_pca(panel, &pca_cfg)?;

            // Build characteristic-managed portfolios ONCE and share across restricted and
            // unrestricted IPCA (exact parity with Python, R, and Stata pipelines).
            let managed = build_managed_portfolios(panel, CharacteristicTransform::None, true)?;
            let ipca_res = fit_ipca_managed(&managed, &IpcaConfig::restricted(k))?;
            let ipca_unres = fit_ipca_managed(&managed, &IpcaConfig::unrestricted(k))?;

            let mut entries = vec![
                ("n_characteristics".to_string(), JsonValue::Int(l as i64)),
                (
                    "pca".to_string(),
                    pca_result_to_json(&pca, n, t, k, full_parity),
                ),
                (
                    "ipca_restricted".to_string(),
                    ipca_result_to_json(&ipca_res, full_parity),
                ),
                (
                    "ipca_unrestricted".to_string(),
                    ipca_result_to_json(&ipca_unres, full_parity),
                ),
            ];

            if t >= 2 {
                let premia = pca_factor_premia_inference(&pca.factors, &HacConfig::default())?;
                entries.push((
                    "premia_inference".to_string(),
                    premia_inference_to_json(&premia),
                ));
                entries.push((
                    "sharpe".to_string(),
                    compute_sharpe_suite_json(&ipca_res.factors, full_parity)?,
                ));
            }

            let mt_cfg = MultipleTestingConfig {
                alpha,
                ..MultipleTestingConfig::default()
            };
            let asset_hyps = asset_mean_hypotheses(panel)?;
            if !asset_hyps.is_empty() {
                let hlz = evaluate_factor_zoo(&asset_hyps, &mt_cfg)?;
                entries.push((
                    "hlz_asset_means".to_string(),
                    hlz_result_to_json(&hlz, full_parity),
                ));
            }

            if let Some((candidates, cand_names)) = preloaded_factors {
                let mut gx_cfg = ThreePassConfig::new(k);
                gx_cfg.include_zero_beta = opts.zero_beta;
                gx_cfg.pca_solver = solver;
                let gx = giglio_xiu_three_pass(
                    &panel.returns,
                    candidates,
                    cand_names.as_deref(),
                    &gx_cfg,
                )?;
                entries.push((
                    "three_pass".to_string(),
                    three_pass_result_to_json(&gx, full_parity),
                ));
            }

            Ok(("long_panel".to_string(), JsonValue::Object(entries)))
        }
    }
}

fn cmd_estimate(opts: &CliOpts) -> Result<()> {
    let input = require_input(opts, "estimate")?;
    with_num_threads(opts.threads, || {
        let t0 = Instant::now();
        let dataset = load_dataset(input, opts.skip_cols)?;
        let preloaded_factors = match &opts.factors_path {
            Some(fp) => Some(load_factors_with_names(fp, opts.skip_cols)?),
            None => None,
        };
        let (mode, results) =
            run_pipeline_on_dataset(&dataset, preloaded_factors.as_ref(), opts, opts.full)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let payload = JsonValue::Object(vec![
            (
                "command".to_string(),
                JsonValue::String("estimate".to_string()),
            ),
            ("input".to_string(), JsonValue::String(input.to_string())),
            ("mode".to_string(), JsonValue::String(mode)),
            (
                "threads".to_string(),
                JsonValue::Int(current_num_threads() as i64),
            ),
            ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
            ("estimates".to_string(), results),
        ]);
        write_and_print_json(opts.output_path.as_deref(), &payload)
    })
}

fn cmd_parity(opts: &CliOpts) -> Result<()> {
    let input = require_input(opts, "parity")?;
    with_num_threads(opts.threads, || {
        let t0 = Instant::now();
        let dataset = load_dataset(input, opts.skip_cols)?;
        let preloaded_factors = match &opts.factors_path {
            Some(fp) => Some(load_factors_with_names(fp, opts.skip_cols)?),
            None => None,
        };
        let (mode, results) =
            run_pipeline_on_dataset(&dataset, preloaded_factors.as_ref(), opts, true)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let payload = JsonValue::Object(vec![
            (
                "command".to_string(),
                JsonValue::String("parity".to_string()),
            ),
            ("input".to_string(), JsonValue::String(input.to_string())),
            ("mode".to_string(), JsonValue::String(mode)),
            (
                "threads".to_string(),
                JsonValue::Int(current_num_threads() as i64),
            ),
            ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
            ("parity".to_string(), results),
        ]);
        write_and_print_json(opts.output_path.as_deref(), &payload)
    })
}

fn median_sorted(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn cmd_bench(opts: &CliOpts) -> Result<()> {
    let input = require_input(opts, "bench")?;
    let runs = opts.runs.unwrap_or(3);
    with_num_threads(opts.threads, || {
        // Cold end-to-end timing (file load for both panel & factors + first estimation).
        let t_cold_total = Instant::now();
        let dataset = load_dataset(input, opts.skip_cols)?;
        let preloaded_factors = match &opts.factors_path {
            Some(fp) => Some(load_factors_with_names(fp, opts.skip_cols)?),
            None => None,
        };
        let load_ms = t_cold_total.elapsed().as_secs_f64() * 1_000.0;

        let t_cold_compute = Instant::now();
        let (mode, mut last_estimates) =
            run_pipeline_on_dataset(&dataset, preloaded_factors.as_ref(), opts, false)?;
        let cold_compute_ms = t_cold_compute.elapsed().as_secs_f64() * 1_000.0;
        let cold_total_ms = t_cold_total.elapsed().as_secs_f64() * 1_000.0;

        // Warm compute timings (zero disk I/O inside compute loop, matching Python/R/Stata).
        let mut warm_runs_ms = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t_run = Instant::now();
            let (_, est) =
                run_pipeline_on_dataset(&dataset, preloaded_factors.as_ref(), opts, false)?;
            warm_runs_ms.push(t_run.elapsed().as_secs_f64() * 1_000.0);
            last_estimates = est;
        }

        let median_ms = median_sorted(&warm_runs_ms);
        let min_ms = warm_runs_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let max_ms = warm_runs_ms
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mean_ms = warm_runs_ms.iter().sum::<f64>() / (warm_runs_ms.len() as f64);

        // Thread scaling comparison: 1 thread vs N threads on the exact same in-memory dataset.
        let active_threads = current_num_threads();
        let max_threads = available_parallelism_count();
        let target_n = if active_threads > 1 {
            active_threads
        } else {
            max_threads
        };
        let (threads_1_ms, threads_n_ms) = if target_n == 1 {
            (median_ms, median_ms)
        } else if active_threads == 1 {
            let mut n_runs_ms = Vec::with_capacity(runs);
            with_num_threads(Some(target_n), || {
                for _ in 0..runs {
                    let t_run = Instant::now();
                    let _ =
                        run_pipeline_on_dataset(&dataset, preloaded_factors.as_ref(), opts, false)?;
                    n_runs_ms.push(t_run.elapsed().as_secs_f64() * 1_000.0);
                }
                Ok(())
            })?;
            (median_ms, median_sorted(&n_runs_ms))
        } else {
            let mut one_runs_ms = Vec::with_capacity(runs);
            with_num_threads(Some(1), || {
                for _ in 0..runs {
                    let t_run = Instant::now();
                    let _ =
                        run_pipeline_on_dataset(&dataset, preloaded_factors.as_ref(), opts, false)?;
                    one_runs_ms.push(t_run.elapsed().as_secs_f64() * 1_000.0);
                }
                Ok(())
            })?;
            (median_sorted(&one_runs_ms), median_ms)
        };
        let scaling_speedup = if threads_n_ms > 0.0 {
            threads_1_ms / threads_n_ms
        } else {
            1.0
        };
        let mut ts_entries = vec![("1".to_string(), JsonValue::Number(threads_1_ms))];
        if target_n != 1 {
            ts_entries.push((format!("{target_n}"), JsonValue::Number(threads_n_ms)));
        }
        ts_entries.push(("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)));
        ts_entries.push(("threads_n".to_string(), JsonValue::Int(target_n as i64)));
        ts_entries.push(("threads_n_ms".to_string(), JsonValue::Number(threads_n_ms)));
        ts_entries.push((
            "speedup_1_to_n".to_string(),
            JsonValue::Number(scaling_speedup),
        ));

        let payload = JsonValue::Object(vec![
            (
                "command".to_string(),
                JsonValue::String("bench".to_string()),
            ),
            ("input".to_string(), JsonValue::String(input.to_string())),
            ("mode".to_string(), JsonValue::String(mode)),
            ("threads".to_string(), JsonValue::Int(active_threads as i64)),
            ("runs".to_string(), JsonValue::Int(runs as i64)),
            ("load_ms".to_string(), JsonValue::Number(load_ms)),
            (
                "cold_compute_ms".to_string(),
                JsonValue::Number(cold_compute_ms),
            ),
            (
                "cold_total_ms".to_string(),
                JsonValue::Number(cold_total_ms),
            ),
            (
                "warm_runs_ms".to_string(),
                JsonValue::from_f64_slice(&warm_runs_ms),
            ),
            ("median_ms".to_string(), JsonValue::Number(median_ms)),
            ("scale_ms_median".to_string(), JsonValue::Number(median_ms)),
            ("min_ms".to_string(), JsonValue::Number(min_ms)),
            ("max_ms".to_string(), JsonValue::Number(max_ms)),
            ("mean_ms".to_string(), JsonValue::Number(mean_ms)),
            ("threads_scaling".to_string(), JsonValue::Object(ts_entries)),
            ("estimates".to_string(), last_estimates),
        ]);
        write_and_print_json(opts.output_path.as_deref(), &payload)
    })
}

fn cmd_demo(opts: &CliOpts) -> Result<()> {
    with_num_threads(opts.threads, || {
        let total_start = Instant::now();
        let preset_name = opts.preset.as_deref().unwrap_or("parity");
        let dgp = preset_config(Some(preset_name))?;
        let sim = simulate_benchmark_panel(&dgp)?;
        let k = opts.k.unwrap_or(dgp.n_factors);
        let n = sim.panel.n_assets();
        let t = sim.panel.n_periods();
        let l = sim.panel.n_characteristics().unwrap_or(0);

        let t_pca = Instant::now();
        let mut pca_cfg = PcaConfig::new(k);
        pca_cfg.max_factors_ic = Some(8.min(n.min(t) - 1));
        let pca = asymptotic_pca(&sim.panel, &pca_cfg)?;
        let pca_ms = t_pca.elapsed().as_secs_f64() * 1_000.0;

        let t_ipca = Instant::now();
        let ipca_r = fit_ipca(&sim.panel, &IpcaConfig::restricted(k))?;
        let ipca_u = fit_ipca(&sim.panel, &IpcaConfig::unrestricted(k))?;
        let ipca_ms = t_ipca.elapsed().as_secs_f64() * 1_000.0;

        let t_gx = Instant::now();
        let gx = giglio_xiu_three_pass(
            &sim.panel.returns,
            &sim.candidate_factors,
            None,
            &ThreePassConfig::new(k),
        )?;
        let gx_ms = t_gx.elapsed().as_secs_f64() * 1_000.0;

        let t_hlz = Instant::now();
        let zoo_cfg = match preset_name {
            "benchmark" => FactorZooDgpConfig::full_benchmark(),
            _ => FactorZooDgpConfig::parity_preset(),
        };
        let zoo = simulate_factor_zoo(&zoo_cfg)?;
        let hyps: Vec<FactorHypothesis> = zoo
            .factor_names
            .iter()
            .zip(zoo.t_stats_ols.iter())
            .map(|(name, &tv)| FactorHypothesis::new(name.clone(), tv))
            .collect();
        let hlz = evaluate_factor_zoo(&hyps, &MultipleTestingConfig::default())?;
        let rw = romano_wolf_stepdown_fwer(
            &zoo.factor_returns,
            Some(&zoo.factor_names),
            0.05,
            256,
            2026,
            true,
        )?;
        let hc = hlz_haircut_sharpe(1.1, (zoo_cfg.n_periods as f64) / 12.0, zoo_cfg.n_factors, 1)?;
        let hlz_ms = t_hlz.elapsed().as_secs_f64() * 1_000.0;

        let t_sh = Instant::now();
        let k1 = (k / 2).max(1);
        let k2 = k - k1;
        let f_src = sim.true_factors.as_slice();
        let f1 = Matrix::from_vec(k1, t, f_src[..k1 * t].to_vec())?;
        let f2 = Matrix::from_vec(k2, t, f_src[k1 * t..].to_vec())?;
        let sh_cfg = SharpeTestConfig::default();
        let span = barillas_shanken_spanning_test(&f1, &f2, &sh_cfg)?;
        let sh_ms = t_sh.elapsed().as_secs_f64() * 1_000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1_000.0;

        if opts.json {
            let payload = JsonValue::Object(vec![
                ("command".to_string(), JsonValue::String("demo".to_string())),
                (
                    "preset".to_string(),
                    JsonValue::String(preset_name.to_string()),
                ),
                (
                    "threads".to_string(),
                    JsonValue::Int(current_num_threads() as i64),
                ),
                ("total_ms".to_string(), JsonValue::Number(total_ms)),
                ("pca".to_string(), pca_result_to_json(&pca, n, t, k, false)),
                (
                    "ipca_restricted".to_string(),
                    ipca_result_to_json(&ipca_r, false),
                ),
                (
                    "ipca_unrestricted".to_string(),
                    ipca_result_to_json(&ipca_u, false),
                ),
                (
                    "three_pass".to_string(),
                    three_pass_result_to_json(&gx, false),
                ),
                ("hlz".to_string(), hlz_result_to_json(&hlz, false)),
                (
                    "romano_wolf_n_rejected".to_string(),
                    JsonValue::Int(rw.n_rejected as i64),
                ),
                (
                    "haircut_sharpe_bhy".to_string(),
                    JsonValue::Number(hc.haircut_bhy),
                ),
                (
                    "barillas_shanken".to_string(),
                    JsonValue::Object(vec![
                        (
                            "sh2_benchmark".to_string(),
                            JsonValue::Number(span.sh2_benchmark),
                        ),
                        (
                            "sh2_combined".to_string(),
                            JsonValue::Number(span.sh2_combined),
                        ),
                        ("delta_sh2".to_string(), JsonValue::Number(span.delta_sh2)),
                        ("grs_f_stat".to_string(), JsonValue::Number(span.grs_f_stat)),
                        ("p_value".to_string(), JsonValue::Number(span.p_value)),
                    ]),
                ),
            ]);
            return write_and_print_json(opts.output_path.as_deref(), &payload);
        }

        println!("factor-cli {VERSION} — Empirical Asset Pricing Demo ({preset_name})");
        println!(
            "Panel: N={n} assets, T={t} periods, L={l} chars, K={k} factors | threads={}",
            current_num_threads()
        );
        println!(
            "1. Connor-Korajczyk PCA ({pca_ms:.2} ms): total_R2={:.4}, top_eig={:.6e}, dual={}",
            pca.total_r2,
            pca.eigenvalues[0],
            dual_form_str(pca.dual_form)
        );
        if let Some(ic) = &pca.information_criteria {
            println!(
                "   IC selection: ICp1={}, ICp2={}, ICp3={}, ER={}, GR={}",
                ic.k_opt_ic1, ic.k_opt_ic2, ic.k_opt_ic3, ic.k_opt_er, ic.k_opt_gr
            );
        }
        println!(
            "2. Kelly-Pruitt-Su IPCA ({ipca_ms:.2} ms): restricted total_R2={:.4} (pred={:.4}, iters={}), unrestricted total_R2={:.4} (iters={})",
            ipca_r.total_r2,
            ipca_r.predictive_r2,
            ipca_r.iterations,
            ipca_u.total_r2,
            ipca_u.iterations
        );
        println!(
            "3. Giglio-Xiu 3-Pass ({gx_ms:.2} ms): R2_CS={:.4}, candidates={}",
            gx.cross_sectional_r2,
            gx.diagnostics.len()
        );
        for d in &gx.diagnostics {
            let p_check = student_t_two_sided_pvalue(d.t_stat_hac, (t - 1) as f64)?;
            println!(
                "   {:<10} lambda={:+.6}  SE_hac={:.6}  t_hac={:+.3}  p_t={:.4e}  R2_g={:.4}  weak={}",
                d.name, d.risk_premium, d.std_error_hac, d.t_stat_hac, p_check, d.r_squared, d.is_weak_warning
            );
        }
        println!(
            "4. Harvey-Liu-Zhu Factor Zoo ({hlz_ms:.2} ms, M={}): raw={}, Bonf={}, Holm={}, BH={}, BHY={}, RW_FWER={}",
            hlz.m_effective,
            hlz.n_rejected_raw,
            hlz.n_rejected_bonferroni,
            hlz.n_rejected_holm,
            hlz.n_rejected_bh,
            hlz.n_rejected_bhy,
            rw.n_rejected
        );
        println!(
            "   t-hurdles: Bonf={:.4}, BHY(1)={:.4}, emp_BHY={:.4} | SR 1.10 -> BHY haircut {:.4} ({:.1}%)",
            hlz.hurdles.bonferroni_t_hurdle,
            hlz.hurdles.bhy_first_t_hurdle,
            hlz.hurdles.empirical_bhy_t_hurdle,
            hc.haircut_bhy,
            100.0 * hc.percent_haircut_bhy
        );
        println!(
            "5. Barillas-Shanken / GRS ({sh_ms:.2} ms): Sh2(bench)={:.4}, Sh2(comb)={:.4}, delta={:.4}, F({},{})={:.4} (p={:.4e})",
            span.sh2_benchmark,
            span.sh2_combined,
            span.delta_sh2,
            span.df1,
            span.df2,
            span.grs_f_stat,
            span.p_value
        );
        println!("Total elapsed: {total_ms:.2} ms");
        Ok(())
    })
}

fn cmd_info() {
    let full = BenchmarkDgpConfig::full_benchmark();
    let parity = BenchmarkDgpConfig::parity_preset();
    let payload = JsonValue::Object(vec![
        (
            "crate".to_string(),
            JsonValue::String("factor-cli".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        ("external_dependencies".to_string(), JsonValue::Int(0)),
        (
            "available_threads".to_string(),
            JsonValue::Int(current_num_threads() as i64),
        ),
        (
            "estimators".to_string(),
            JsonValue::Array(vec![
                JsonValue::String("connor_korajczyk_pca".to_string()),
                JsonValue::String("kelly_pruitt_su_ipca".to_string()),
                JsonValue::String("giglio_xiu_three_pass".to_string()),
                JsonValue::String("harvey_liu_zhu_multiple_testing".to_string()),
                JsonValue::String("barillas_shanken_squared_sharpe".to_string()),
            ]),
        ),
        (
            "benchmark_preset".to_string(),
            JsonValue::Object(vec![
                ("N".to_string(), JsonValue::Int(full.n_assets as i64)),
                ("T".to_string(), JsonValue::Int(full.n_periods as i64)),
                (
                    "L".to_string(),
                    JsonValue::Int(full.n_characteristics as i64),
                ),
                ("K".to_string(), JsonValue::Int(full.n_factors as i64)),
            ]),
        ),
        (
            "parity_preset".to_string(),
            JsonValue::Object(vec![
                ("N".to_string(), JsonValue::Int(parity.n_assets as i64)),
                ("T".to_string(), JsonValue::Int(parity.n_periods as i64)),
                (
                    "L".to_string(),
                    JsonValue::Int(parity.n_characteristics as i64),
                ),
                ("K".to_string(), JsonValue::Int(parity.n_factors as i64)),
            ]),
        ),
    ]);
    println!("{}", payload.to_pretty_string(2));
}

fn cmd_pca(opts: &CliOpts) -> Result<()> {
    with_num_threads(opts.threads, || {
        let panel = if let Some(path) = opts.returns_path.as_deref().or(opts.input_path.as_deref())
        {
            let tbl = read_csv_file(Path::new(path), CsvConfig::default())?;
            if opts.skip_cols.is_none() {
                if let Some((a_col, p_col, r_col, c_cols)) = detect_long_panel_columns(&tbl.headers)
                {
                    build_long_panel(&tbl, a_col, p_col, r_col, &c_cols)?
                } else {
                    let skip = auto_detect_skip_cols(&tbl);
                    load_wide_panel(&tbl, skip)?
                }
            } else {
                let skip = opts.skip_cols.unwrap_or(0);
                load_wide_panel(&tbl, skip)?
            }
        } else {
            simulate_benchmark_panel(&preset_config(opts.preset.as_deref())?)?.panel
        };

        let min_dim = panel.n_assets().min(panel.n_periods());
        let k = resolve_k(min_dim, opts.k)?;
        let mut cfg = PcaConfig::new(k);
        cfg.solver = parse_solver(opts.solver.as_deref())?;
        cfg.demean = parse_demean(opts.demean.as_deref())?;
        cfg.eigen_config = EigenConfig::default();
        cfg.max_factors_ic = opts.k_max.or_else(|| {
            if min_dim >= 2 {
                Some(8.min(min_dim - 1))
            } else {
                None
            }
        });
        let res = asymptotic_pca(&panel, &cfg)?;

        if opts.json || opts.full || opts.output_path.is_some() {
            let payload =
                pca_result_to_json(&res, panel.n_assets(), panel.n_periods(), k, opts.full);
            write_and_print_json(opts.output_path.as_deref(), &payload)
        } else {
            println!(
                "Connor-Korajczyk PCA (N={}, T={}, K={})",
                panel.n_assets(),
                panel.n_periods(),
                k
            );
            println!(
                "Total R^2: {:.6}  |  Residual Var: {:.6e}",
                res.total_r2, res.sigma_sq_hat
            );
            for (i, (&mu, &evr)) in res
                .eigenvalues
                .iter()
                .zip(res.explained_variance_ratio.iter())
                .enumerate()
            {
                println!(
                    "  Factor {:>2}: eigenvalue = {:.8e}  (EVR = {:6.2}%)",
                    i + 1,
                    mu,
                    100.0 * evr
                );
            }
            if let Some(ic) = &res.information_criteria {
                println!(
                    "Factor count selection: ICp1={}, ICp2={}, ICp3={}, ER={}, GR={}",
                    ic.k_opt_ic1, ic.k_opt_ic2, ic.k_opt_ic3, ic.k_opt_er, ic.k_opt_gr
                );
            }
            Ok(())
        }
    })
}

fn cmd_ipca(opts: &CliOpts) -> Result<()> {
    with_num_threads(opts.threads, || {
        let panel = if let Some(path) = opts.input_path.as_deref() {
            let tbl = read_csv_file(Path::new(path), CsvConfig::default())?;
            if let Some((a_col, p_col, r_col, c_cols)) = detect_long_panel_columns(&tbl.headers) {
                build_long_panel(&tbl, a_col, p_col, r_col, &c_cols)?
            } else {
                return Err(FactorError::invalid_parameter(
                    "--input",
                    path,
                    "IPCA requires a long panel CSV with asset_id, period, ret, and characteristic columns",
                ));
            }
        } else {
            simulate_benchmark_panel(&preset_config(opts.preset.as_deref())?)?.panel
        };

        let l = panel.n_characteristics().unwrap_or(0);
        let k = resolve_k(panel.n_assets().min(panel.n_periods()).min(l), opts.k)?;
        let cfg = if opts.include_alpha {
            IpcaConfig::unrestricted(k)
        } else {
            IpcaConfig::restricted(k)
        };
        let res = fit_ipca(&panel, &cfg)?;

        if opts.json || opts.full || opts.output_path.is_some() {
            let payload = ipca_result_to_json(&res, opts.full);
            write_and_print_json(opts.output_path.as_deref(), &payload)
        } else {
            println!(
                "Kelly-Pruitt-Su IPCA (N={}, T={}, L={}, K={}, alpha={})",
                panel.n_assets(),
                panel.n_periods(),
                l,
                k,
                opts.include_alpha
            );
            println!(
                "Converged: {} in {} iters (final diff = {:.3e})",
                res.converged, res.iterations, res.final_diff
            );
            println!(
                "Panel R^2:   total = {:6.2}%, predictive = {:6.2}%",
                100.0 * res.total_r2,
                100.0 * res.predictive_r2
            );
            println!(
                "Managed R^2: total = {:6.2}%, predictive = {:6.2}%",
                100.0 * res.managed_total_r2,
                100.0 * res.managed_predictive_r2
            );
            Ok(())
        }
    })
}

fn cmd_three_pass(opts: &CliOpts) -> Result<()> {
    with_num_threads(opts.threads, || {
        let (returns, candidates, cand_names) = match (&opts.returns_path, &opts.factors_path) {
            (Some(rp), Some(fp)) => {
                let r_tbl = read_csv_file(Path::new(rp), CsvConfig::default())?;
                let r_skip = opts
                    .skip_cols
                    .unwrap_or_else(|| auto_detect_skip_cols(&r_tbl));
                let (f_mat, f_names) = load_factors_with_names(fp, opts.skip_cols)?;
                (r_tbl.to_numeric_matrix(r_skip)?, f_mat, f_names)
            }
            _ => {
                let sim = simulate_benchmark_panel(&preset_config(opts.preset.as_deref())?)?;
                (sim.panel.returns, sim.candidate_factors, None)
            }
        };

        let k = resolve_k(
            returns
                .nrows()
                .min(returns.ncols())
                .saturating_sub(2)
                .max(1),
            opts.k,
        )?;
        let mut cfg = ThreePassConfig::new(k);
        cfg.include_zero_beta = opts.zero_beta;
        cfg.pca_solver = parse_solver(opts.solver.as_deref())?;
        let res = giglio_xiu_three_pass(&returns, &candidates, cand_names.as_deref(), &cfg)?;

        if opts.json || opts.full || opts.output_path.is_some() {
            let payload = three_pass_result_to_json(&res, opts.full);
            write_and_print_json(opts.output_path.as_deref(), &payload)
        } else {
            println!(
                "Giglio-Xiu 3-Pass (N={}, T={}, K={}, R^2_CS={:.4})",
                returns.nrows(),
                returns.ncols(),
                k,
                res.cross_sectional_r2
            );
            for d in &res.diagnostics {
                println!(
                    "  {:<10} lambda={:+.6}  SE_hac={:.6}  t={:+.3}  R^2_g={:.4}  weak={}",
                    d.name,
                    d.risk_premium,
                    d.std_error_hac,
                    d.t_stat_hac,
                    d.r_squared,
                    d.is_weak_warning
                );
            }
            Ok(())
        }
    })
}

fn cmd_hlz(opts: &CliOpts) -> Result<()> {
    with_num_threads(opts.threads, || {
        let hypotheses: Vec<FactorHypothesis> = if let Some(path) = &opts.input_path {
            let tbl = read_csv_file(Path::new(path), CsvConfig::default())?;
            load_hlz_from_table(&tbl)?
        } else {
            let zoo_cfg = match opts.preset.as_deref().unwrap_or("parity") {
                "benchmark" => FactorZooDgpConfig::full_benchmark(),
                "parity" => FactorZooDgpConfig::parity_preset(),
                other => {
                    return Err(FactorError::invalid_parameter(
                        "preset",
                        other,
                        "must be 'parity' or 'benchmark'",
                    ));
                }
            };
            let sim_zoo = simulate_factor_zoo(&zoo_cfg)?;
            sim_zoo
                .factor_names
                .into_iter()
                .zip(sim_zoo.t_stats_ols)
                .map(|(name, t)| FactorHypothesis::new(name, t))
                .collect()
        };

        let cfg = MultipleTestingConfig {
            alpha: opts.alpha.unwrap_or(0.05),
            ..MultipleTestingConfig::default()
        };
        let res = evaluate_factor_zoo(&hypotheses, &cfg)?;

        if opts.json || opts.full || opts.output_path.is_some() {
            let payload = hlz_result_to_json(&res, opts.full);
            write_and_print_json(opts.output_path.as_deref(), &payload)
        } else {
            println!(
                "Harvey-Liu-Zhu Multiple Testing (M={}, alpha={}, c(M)={:.6})",
                res.m_effective, cfg.alpha, res.c_m
            );
            println!(
                "Rejections: raw={}, Bonf={}, Holm={}, BH={}, BHY={}",
                res.n_rejected_raw,
                res.n_rejected_bonferroni,
                res.n_rejected_holm,
                res.n_rejected_bh,
                res.n_rejected_bhy
            );
            println!(
                "t-Hurdles:  Bonf={:.4}, BHY(1)={:.4}, BHY(empirical)={:.4}",
                res.hurdles.bonferroni_t_hurdle,
                res.hurdles.bhy_first_t_hurdle,
                res.hurdles.empirical_bhy_t_hurdle
            );
            Ok(())
        }
    })
}

fn cmd_sharpe(opts: &CliOpts) -> Result<()> {
    with_num_threads(opts.threads, || {
        let (bench, test_f) = match (&opts.benchmark_path, &opts.factors_path) {
            (Some(bp), Some(fp)) => {
                let b_mat = load_factors_matrix(bp, opts.skip_cols)?;
                let f_mat = load_factors_matrix(fp, opts.skip_cols)?;
                (b_mat, f_mat)
            }
            _ => {
                let sim = simulate_benchmark_panel(&preset_config(opts.preset.as_deref())?)?;
                let t = sim.true_factors.ncols();
                let k = sim.true_factors.nrows();
                let k1 = (k / 2).max(1);
                let k2 = k - k1;
                let src = sim.true_factors.as_slice();
                let f1 = Matrix::from_vec(k1, t, src[..k1 * t].to_vec())?;
                let f2 = Matrix::from_vec(k2, t, src[k1 * t..].to_vec())?;
                (f1, f2)
            }
        };

        let cfg = SharpeTestConfig::default();
        let res = barillas_shanken_spanning_test(&bench, &test_f, &cfg)?;

        if opts.json || opts.full || opts.output_path.is_some() {
            let mut entries = vec![
                (
                    "estimator".to_string(),
                    JsonValue::String("barillas_shanken_spanning_test".to_string()),
                ),
                ("k1".to_string(), JsonValue::Int(res.k1 as i64)),
                ("k2".to_string(), JsonValue::Int(res.k2 as i64)),
                ("t_obs".to_string(), JsonValue::Int(res.t_obs as i64)),
                (
                    "sh2_benchmark".to_string(),
                    JsonValue::Number(res.sh2_benchmark),
                ),
                (
                    "sh2_combined".to_string(),
                    JsonValue::Number(res.sh2_combined),
                ),
                ("delta_sh2".to_string(), JsonValue::Number(res.delta_sh2)),
                ("grs_f_stat".to_string(), JsonValue::Number(res.grs_f_stat)),
                ("p_value".to_string(), JsonValue::Number(res.p_value)),
                (
                    "wald_chi2_stat".to_string(),
                    JsonValue::Number(res.wald_chi2_stat),
                ),
                (
                    "wald_chi2_pvalue".to_string(),
                    JsonValue::Number(res.wald_chi2_pvalue),
                ),
            ];
            if opts.full {
                entries.push(("df1".to_string(), JsonValue::Int(res.df1 as i64)));
                entries.push(("df2".to_string(), JsonValue::Int(res.df2 as i64)));
                entries.push(("alphas".to_string(), JsonValue::from_f64_slice(&res.alphas)));
                entries.push((
                    "alpha_se_ols".to_string(),
                    JsonValue::from_f64_slice(&res.alpha_se_ols),
                ));
                entries.push((
                    "alpha_t_ols".to_string(),
                    JsonValue::from_f64_slice(&res.alpha_t_ols),
                ));
                entries.push(("betas".to_string(), matrix_to_json(&res.betas)));
            }
            let payload = JsonValue::Object(entries);
            write_and_print_json(opts.output_path.as_deref(), &payload)
        } else {
            println!(
                "Barillas-Shanken / GRS Spanning Test (K1={}, K2={}, T={})",
                res.k1, res.k2, res.t_obs
            );
            println!(
                "Sh^2(bench) = {:.6}  |  Sh^2(comb) = {:.6}  |  Delta Sh^2 = {:.6}",
                res.sh2_benchmark, res.sh2_combined, res.delta_sh2
            );
            println!(
                "GRS F({}, {}) = {:.4}  (p = {:.4e})  |  Wald chi2 = {:.4} (p = {:.4e})",
                res.df1,
                res.df2,
                res.grs_f_stat,
                res.p_value,
                res.wald_chi2_stat,
                res.wald_chi2_pvalue
            );
            Ok(())
        }
    })
}

fn run(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_help();
        return Ok(());
    };

    match cmd {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("factor-cli {VERSION}");
            Ok(())
        }
        "info" => {
            cmd_info();
            Ok(())
        }
        "estimate" => cmd_estimate(&parse_opts(&args[1..])?),
        "parity" => cmd_parity(&parse_opts(&args[1..])?),
        "bench" => cmd_bench(&parse_opts(&args[1..])?),
        "demo" => cmd_demo(&parse_opts(&args[1..])?),
        "pca" => cmd_pca(&parse_opts(&args[1..])?),
        "ipca" => cmd_ipca(&parse_opts(&args[1..])?),
        "three-pass" => cmd_three_pass(&parse_opts(&args[1..])?),
        "hlz" => cmd_hlz(&parse_opts(&args[1..])?),
        "sharpe" => cmd_sharpe(&parse_opts(&args[1..])?),
        other => Err(FactorError::invalid_parameter(
            "command",
            other,
            "unknown subcommand (run `factor-cli --help` for usage)",
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
