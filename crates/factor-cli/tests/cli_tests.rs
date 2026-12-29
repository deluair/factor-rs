use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use factor_core::{
    simulate_benchmark_panel, simulate_factor_zoo, BenchmarkDgpConfig, FactorZooDgpConfig,
};

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "factor_cli_test_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_factor-cli")
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(cli_bin())
        .args(args)
        .output()
        .expect("spawn factor-cli")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn write_wide_returns_csv(path: &Path, n: usize, t: usize, seed: u64) {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: n,
        n_periods: t,
        n_characteristics: 4,
        n_factors: 3,
        seed,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");

    let mut csv = String::from("asset_id");
    for p in 0..t {
        csv.push_str(&format!(",T{:03}", p + 1));
    }
    csv.push('\n');
    for i in 0..n {
        csv.push_str(&format!("ASSET_{:03}", i + 1));
        for p in 0..t {
            csv.push_str(&format!(
                ",{:.12e}",
                sim.panel.returns.get(i, p).expect("r")
            ));
        }
        csv.push('\n');
    }
    fs::write(path, csv).expect("write wide returns");
}

fn write_factors_csv(path: &Path, d: usize, t: usize, seed: u64) {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: 20,
        n_periods: t,
        n_characteristics: 4,
        n_factors: 3,
        seed,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let rows = d.min(sim.candidate_factors.nrows());
    let mut csv = String::from("factor");
    for p in 0..t {
        csv.push_str(&format!(",T{:03}", p + 1));
    }
    csv.push('\n');
    for j in 0..rows {
        csv.push_str(&format!("FAC_{}", j + 1));
        for p in 0..t {
            csv.push_str(&format!(
                ",{:.12e}",
                sim.candidate_factors.get(j, p).expect("f")
            ));
        }
        csv.push('\n');
    }
    fs::write(path, csv).expect("write factors");
}

fn write_long_panel_csv(path: &Path, n: usize, t: usize, l: usize, seed: u64) {
    let sim = simulate_benchmark_panel(&BenchmarkDgpConfig {
        n_assets: n,
        n_periods: t,
        n_characteristics: l,
        n_factors: 2,
        seed,
        ..BenchmarkDgpConfig::parity_preset()
    })
    .expect("sim");
    let chars = sim.panel.characteristics.as_ref().expect("chars");
    let mut csv = String::from("asset_id,period,ret");
    for c in 0..l {
        csv.push_str(&format!(",CHAR_{:02}", c + 1));
    }
    csv.push('\n');
    for (p, z_t) in chars.iter().enumerate() {
        for i in 0..n {
            csv.push_str(&format!(
                "A{:03},2020-{:02}-01,{:.12e}",
                i + 1,
                (p % 12) + 1,
                sim.panel.returns.get(i, p).expect("r")
            ));
            for c in 0..l {
                csv.push_str(&format!(",{:.12e}", z_t.get(i, c).expect("z")));
            }
            csv.push('\n');
        }
    }
    fs::write(path, csv).expect("write long panel");
}

fn write_zoo_csv(path: &Path, m: usize) {
    let zoo = simulate_factor_zoo(&FactorZooDgpConfig {
        n_factors: m,
        n_periods: 90,
        ..FactorZooDgpConfig::parity_preset()
    })
    .expect("zoo");
    let mut csv = String::from("name,t_stat\n");
    for (name, &t) in zoo.factor_names.iter().zip(zoo.t_stats_ols.iter()) {
        csv.push_str(&format!("{name},{t:.12e}\n"));
    }
    fs::write(path, csv).expect("write zoo");
}

#[test]
fn cli_help_version_and_info_succeed() {
    for flag in &["--help", "help"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success(), "help failed: {}", stderr_str(&out));
        let s = stdout_str(&out);
        assert!(s.contains("USAGE:"));
        assert!(s.contains("estimate"));
        assert!(s.contains("parity"));
        assert!(s.contains("bench"));
        assert!(s.contains("demo"));
    }

    for flag in &["--version", "version"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success());
        assert!(stdout_str(&out).contains("factor-cli "));
    }

    let info = run_cli(&["info"]);
    assert!(info.status.success());
    let s = stdout_str(&info);
    assert!(s.contains("\"crate\": \"factor-cli\""));
    assert!(s.contains("\"external_dependencies\": 0"));
    assert!(s.contains("connor_korajczyk_pca"));
}

#[test]
fn cli_demo_text_and_json_modes() {
    let tmp = TempDir::new("demo");
    let out_path = tmp.file("demo.json");

    let text_out = run_cli(&["demo", "--preset", "parity", "--threads", "2"]);
    assert!(text_out.status.success(), "{}", stderr_str(&text_out));
    let txt = stdout_str(&text_out);
    assert!(txt.contains("1. Connor-Korajczyk PCA"));
    assert!(txt.contains("2. Kelly-Pruitt-Su IPCA"));
    assert!(txt.contains("3. Giglio-Xiu 3-Pass"));
    assert!(txt.contains("4. Harvey-Liu-Zhu Factor Zoo"));
    assert!(txt.contains("5. Barillas-Shanken / GRS"));

    let out_str = out_path.to_str().expect("utf8");
    let json_out = run_cli(&[
        "demo",
        "--preset",
        "parity",
        "--json",
        "--threads",
        "1",
        "--output",
        out_str,
    ]);
    assert!(json_out.status.success(), "{}", stderr_str(&json_out));
    let js = stdout_str(&json_out);
    assert!(js.contains("\"command\": \"demo\""));
    assert!(js.contains("\"pca\""));
    assert!(js.contains("\"ipca_restricted\""));
    assert!(js.contains("\"three_pass\""));
    assert!(js.contains("\"hlz\""));
    assert!(js.contains("\"barillas_shanken\""));
    let written = fs::read_to_string(&out_path).expect("read demo.json");
    assert_eq!(written.trim(), js.trim());
}

#[test]
fn cli_estimate_wide_panel_long_panel_and_zoo() {
    let tmp = TempDir::new("estimate");
    let wide_csv = tmp.file("wide.csv");
    let fac_csv = tmp.file("factors.csv");
    let long_csv = tmp.file("long.csv");
    let zoo_csv = tmp.file("zoo.csv");
    let out_wide = tmp.file("est_wide.json");

    write_wide_returns_csv(&wide_csv, 18, 24, 11);
    write_factors_csv(&fac_csv, 3, 24, 11);
    write_long_panel_csv(&long_csv, 14, 18, 4, 22);
    write_zoo_csv(&zoo_csv, 35);

    // 1. Wide panel + candidate factors -> PCA + premia + Sharpe + HLZ + 3-Pass.
    let res_wide = run_cli(&[
        "estimate",
        "--input",
        wide_csv.to_str().expect("p"),
        "--factors",
        fac_csv.to_str().expect("f"),
        "-k",
        "3",
        "--threads",
        "2",
        "--output",
        out_wide.to_str().expect("o"),
    ]);
    assert!(res_wide.status.success(), "{}", stderr_str(&res_wide));
    let s_wide = stdout_str(&res_wide);
    assert!(s_wide.contains("\"command\": \"estimate\""));
    assert!(s_wide.contains("\"mode\": \"wide_panel\""));
    assert!(s_wide.contains("\"elapsed_ms\""));
    assert!(s_wide.contains("\"three_pass\""));
    assert!(s_wide.contains("\"sharpe\""));
    assert!(out_wide.exists());

    // 2. Long panel -> PCA + IPCA restricted & unrestricted.
    let res_long = run_cli(&[
        "estimate",
        "--input",
        long_csv.to_str().expect("l"),
        "-k",
        "2",
    ]);
    assert!(res_long.status.success(), "{}", stderr_str(&res_long));
    let s_long = stdout_str(&res_long);
    assert!(s_long.contains("\"mode\": \"long_panel\""));
    assert!(s_long.contains("\"ipca_restricted\""));
    assert!(s_long.contains("\"ipca_unrestricted\""));

    // 3. Factor zoo t-stat CSV -> HLZ multiple testing.
    let res_zoo = run_cli(&[
        "estimate",
        "--input",
        zoo_csv.to_str().expect("z"),
        "--alpha",
        "0.05",
    ]);
    assert!(res_zoo.status.success(), "{}", stderr_str(&res_zoo));
    let s_zoo = stdout_str(&res_zoo);
    assert!(s_zoo.contains("\"mode\": \"factor_zoo\""));
    assert!(s_zoo.contains("\"n_rejected_bhy\""));
    assert!(s_zoo.contains("\"hurdles\""));
}

#[test]
fn cli_parity_wide_and_long_panels() {
    let tmp = TempDir::new("parity");
    let wide_csv = tmp.file("wide.csv");
    let long_csv = tmp.file("long.csv");
    let out_json = tmp.file("parity.json");

    write_wide_returns_csv(&wide_csv, 16, 22, 33);
    write_long_panel_csv(&long_csv, 12, 16, 4, 44);

    let out_w = run_cli(&[
        "parity",
        "--input",
        wide_csv.to_str().expect("w"),
        "-k",
        "3",
        "--output",
        out_json.to_str().expect("o"),
    ]);
    assert!(out_w.status.success(), "{}", stderr_str(&out_w));
    let sw = stdout_str(&out_w);
    assert!(sw.contains("\"command\": \"parity\""));
    assert!(sw.contains("\"jacobi_vs_lanczos_max_eig_diff\""));
    assert!(sw.contains("\"loadings\""));
    assert!(sw.contains("\"factors\""));
    assert!(out_json.exists());

    let out_l = run_cli(&[
        "parity",
        "--input",
        long_csv.to_str().expect("l"),
        "-k",
        "2",
    ]);
    assert!(out_l.status.success(), "{}", stderr_str(&out_l));
    let sl = stdout_str(&out_l);
    assert!(sl.contains("\"gamma_beta\""));
    assert!(sl.contains("\"gamma_alpha\""));
}

#[test]
fn cli_bench_cold_and_warm_timings() {
    let tmp = TempDir::new("bench");
    let wide_csv = tmp.file("wide.csv");
    let bench_json = tmp.file("bench.json");
    write_wide_returns_csv(&wide_csv, 20, 25, 55);

    let out = run_cli(&[
        "bench",
        "--input",
        wide_csv.to_str().expect("w"),
        "-k",
        "3",
        "--runs",
        "3",
        "--threads",
        "1",
        "--output",
        bench_json.to_str().expect("o"),
    ]);
    assert!(out.status.success(), "{}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.contains("\"command\": \"bench\""));
    assert!(s.contains("\"runs\": 3"));
    assert!(s.contains("\"load_ms\""));
    assert!(s.contains("\"cold_compute_ms\""));
    assert!(s.contains("\"cold_total_ms\""));
    assert!(s.contains("\"warm_runs_ms\""));
    assert!(s.contains("\"median_ms\""));
    assert!(s.contains("\"scale_ms_median\""));
    assert!(s.contains("\"threads_scaling\""));
    assert!(s.contains("\"estimates\""));
}

#[test]
fn cli_individual_estimator_subcommands() {
    let tmp = TempDir::new("subcmds");
    let wide_csv = tmp.file("wide.csv");
    let long_csv = tmp.file("long.csv");
    let zoo_csv = tmp.file("zoo.csv");
    write_wide_returns_csv(&wide_csv, 15, 20, 66);
    write_long_panel_csv(&long_csv, 12, 16, 4, 77);
    write_zoo_csv(&zoo_csv, 25);

    let r_pca = run_cli(&[
        "pca",
        "--input",
        wide_csv.to_str().expect("w"),
        "-k",
        "3",
        "--demean",
        "ts",
        "--solver",
        "jacobi",
        "--json",
    ]);
    assert!(r_pca.status.success(), "{}", stderr_str(&r_pca));
    assert!(stdout_str(&r_pca).contains("\"eigenvalues\""));

    let r_ipca = run_cli(&[
        "ipca",
        "--input",
        long_csv.to_str().expect("l"),
        "-k",
        "2",
        "--include-alpha",
        "--json",
    ]);
    assert!(r_ipca.status.success(), "{}", stderr_str(&r_ipca));
    assert!(stdout_str(&r_ipca).contains("\"total_r2\""));

    let r_gx = run_cli(&[
        "three-pass",
        "--preset",
        "parity",
        "-k",
        "4",
        "--zero-beta",
        "--json",
    ]);
    assert!(r_gx.status.success(), "{}", stderr_str(&r_gx));
    assert!(stdout_str(&r_gx).contains("\"risk_premia\""));

    let r_hlz = run_cli(&[
        "hlz",
        "--input",
        zoo_csv.to_str().expect("z"),
        "--alpha",
        "0.05",
        "--json",
    ]);
    assert!(r_hlz.status.success(), "{}", stderr_str(&r_hlz));
    assert!(stdout_str(&r_hlz).contains("\"c_m\""));

    let r_sh = run_cli(&["sharpe", "--preset", "parity", "--json"]);
    assert!(r_sh.status.success(), "{}", stderr_str(&r_sh));
    assert!(stdout_str(&r_sh).contains("\"grs_f_stat\""));

    // Verify --full flag emits complete matrices/tables for foreign language wrappers.
    let r_pca_full = run_cli(&[
        "pca",
        "--input",
        wide_csv.to_str().expect("w"),
        "-k",
        "3",
        "--json",
        "--full",
    ]);
    assert!(r_pca_full.status.success(), "{}", stderr_str(&r_pca_full));
    let s_pca_full = stdout_str(&r_pca_full);
    assert!(s_pca_full.contains("\"loadings\""));
    assert!(s_pca_full.contains("\"factors\""));

    let r_ipca_full = run_cli(&[
        "ipca",
        "--input",
        long_csv.to_str().expect("l"),
        "-k",
        "2",
        "--include-alpha",
        "--json",
        "--full",
    ]);
    assert!(r_ipca_full.status.success(), "{}", stderr_str(&r_ipca_full));
    let s_ipca_full = stdout_str(&r_ipca_full);
    assert!(s_ipca_full.contains("\"gamma_beta\""));
    assert!(s_ipca_full.contains("\"gamma_alpha\""));
    assert!(s_ipca_full.contains("\"factors\""));

    let r_gx_full = run_cli(&[
        "three-pass",
        "--preset",
        "parity",
        "-k",
        "4",
        "--json",
        "--full",
    ]);
    assert!(r_gx_full.status.success(), "{}", stderr_str(&r_gx_full));
    let s_gx_full = stdout_str(&r_gx_full);
    assert!(s_gx_full.contains("\"cov_hac\""));
    assert!(s_gx_full.contains("\"eta\""));

    let r_hlz_full = run_cli(&[
        "hlz",
        "--input",
        zoo_csv.to_str().expect("z"),
        "--alpha",
        "0.05",
        "--json",
        "--full",
    ]);
    assert!(r_hlz_full.status.success(), "{}", stderr_str(&r_hlz_full));
    assert!(stdout_str(&r_hlz_full).contains("\"tests\""));

    let r_sh_full = run_cli(&["sharpe", "--preset", "parity", "--json", "--full"]);
    assert!(r_sh_full.status.success(), "{}", stderr_str(&r_sh_full));
    let s_sh_full = stdout_str(&r_sh_full);
    assert!(s_sh_full.contains("\"alphas\""));
    assert!(s_sh_full.contains("\"betas\""));
    assert!(s_sh_full.contains("\"df1\""));
}

#[test]
fn cli_invalid_arguments_and_bad_inputs_exit_nonzero() {
    let tmp = TempDir::new("errors");
    let wide_csv = tmp.file("wide.csv");
    let nan_csv = tmp.file("nan.csv");
    let empty_csv = tmp.file("empty.csv");
    write_wide_returns_csv(&wide_csv, 6, 8, 88);
    fs::write(&nan_csv, "id,t1,t2\nA,0.1,NaN\nB,0.2,0.3\n").expect("write nan");
    fs::write(&empty_csv, "").expect("write empty");

    let wide_s = wide_csv.to_str().expect("w");
    let nan_s = nan_csv.to_str().expect("n");
    let empty_s = empty_csv.to_str().expect("e");

    let invalid_cases: Vec<Vec<&str>> = vec![
        vec!["unknown-subcommand"],
        vec!["estimate"],
        vec!["parity"],
        vec!["bench"],
        vec!["demo", "--bogus-flag"],
        vec!["demo", "-k"],
        vec!["demo", "-k", "0"],
        vec!["demo", "--preset", "nonexistent"],
        vec!["pca", "--solver", "invalid_solver"],
        vec!["pca", "--demean", "invalid_demean"],
        vec!["bench", "--input", wide_s, "--runs", "0"],
        vec!["estimate", "--input", wide_s, "--threads", "0"],
        vec!["estimate", "--input", wide_s, "-k", "999"],
        vec!["hlz", "--alpha", "1.5"],
        vec!["hlz", "--alpha", "0.0"],
        vec!["ipca", "--input", wide_s],
        vec!["estimate", "--input", "/nonexistent/factor_cli_missing.csv"],
        vec!["estimate", "--input", nan_s],
        vec!["estimate", "--input", empty_s],
    ];

    for args in invalid_cases {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected failure for args {:?}, got stdout: {}",
            args,
            stdout_str(&out)
        );
        assert!(
            stderr_str(&out).contains("error:"),
            "expected 'error:' on stderr for args {:?}, got: {}",
            args,
            stderr_str(&out)
        );
    }
}

#[test]
fn cli_real_empirical_acm_slice_if_present() {
    let acm_path = Path::new("../../benchmarks/data/real_acm_term_premia.csv");
    if acm_path.exists() {
        let out = run_cli(&[
            "estimate",
            "--input",
            acm_path.to_str().expect("acm"),
            "-k",
            "3",
            "--k-max",
            "3",
            "--demean",
            "ts",
            "--threads",
            "2",
        ]);
        assert!(out.status.success(), "{}", stderr_str(&out));
        let s = stdout_str(&out);
        assert!(s.contains("\"mode\": \"wide_panel\""));
        assert!(s.contains("\"eigenvalues\""));
    }
}
