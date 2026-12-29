*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the pure-Rust `factor-cli` engine.
*!
*! Requires ONLY built-in Stata + Mata (zero SSC packages, zero Python/R).
*! Marshals in-memory Stata variables (or CSV files via `using`) to temporary
*! CSVs with full IEEE-754 double precision, executes `factor-cli --json --full`
*! via `shell`, parses the returned JSON directly in compiled Mata, and stores
*! scalars, macros, and matrices into `e()` (estimation commands: pca, ipca,
*! threepass, estimate) or `r()` (hypothesis tests & metadata: hlz, sharpe, info).
*!
*! Syntax:
*!   factor pca [varlist] [if] [in] [using filename], [k(#) kmax(#) demean(str)
*!              solver(str) rowsassets threads(#) bin(str)]
*!   factor ipca [depvar indepvars] [if] [in] [using filename], [id(varname)
*!              time(varname) k(#) alpha threads(#) bin(str)]
*!   factor threepass [if] [in], [returns(varlist) factors(varlist)
*!              returnsfile(str) factorsfile(str) k(#) zerobeta solver(str)
*!              rowsassets threads(#) bin(str)]
*!   factor hlz [varname] [if] [in] [using filename], [name(varname)
*!              df(varname) alpha(#) threads(#) bin(str)]
*!   factor sharpe [if] [in], [benchmark(varlist) factors(varlist)
*!              benchmarkfile(str) factorsfile(str) rowsassets threads(#) bin(str)]
*!   factor estimate using filename, [factorsfile(str) k(#) kmax(#) alpha(#)
*!              demean(str) solver(str) zerobeta threads(#) bin(str)]
*!   factor info [, bin(str)]

program define factor
    version 16.0

    gettoken subcmd rest : 0, parse(" ,")
    local subcmd = lower(trim(`"`subcmd'"'))

    if `"`subcmd'"' == "" | `"`subcmd'"' == "help" {
        display as text "factor — Empirical Asset Pricing in Pure Base Rust (factor-cli wrapper)"
        display as text "Subcommands: pca | ipca | threepass | hlz | sharpe | estimate | info"
        exit 0
    }
    else if `"`subcmd'"' == "pca" {
        _factor_pca `rest'
    }
    else if `"`subcmd'"' == "ipca" {
        _factor_ipca `rest'
    }
    else if `"`subcmd'"' == "threepass" | `"`subcmd'"' == "three-pass" | `"`subcmd'"' == "three_pass" {
        _factor_threepass `rest'
    }
    else if `"`subcmd'"' == "hlz" {
        _factor_hlz `rest'
    }
    else if `"`subcmd'"' == "sharpe" {
        _factor_sharpe `rest'
    }
    else if `"`subcmd'"' == "estimate" {
        _factor_estimate `rest'
    }
    else if `"`subcmd'"' == "info" {
        _factor_info `rest'
    }
    else {
        display as error `"factor: unknown subcommand '`subcmd'' (expected pca, ipca, threepass, hlz, sharpe, estimate, or info)"'
        exit 198
    }
end

* ===========================================================================
* Internal: Binary discovery & cross-platform `shell` execution
* ===========================================================================

program define _factor_find_bin, rclass
    version 16.0
    syntax [, BIN(string)]

    local exe "factor-cli"
    if "`c(os)'" == "Windows" {
        local exe "factor-cli.exe"
    }

    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc != 0 {
            display as error `"factor: specified binary not found: `bin'"'
            exit 601
        }
        return local bin `"`bin'"'
        exit 0
    }

    if `"$FACTOR_CLI_BIN"' != "" {
        capture confirm file `"$FACTOR_CLI_BIN"'
        if _rc == 0 {
            return local bin `"$FACTOR_CLI_BIN"'
            exit 0
        }
    }

    local env_bin : environment FACTOR_CLI_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local bin `"`env_bin'"'
            exit 0
        }
    }

    local cargo_dir : environment CARGO_TARGET_DIR
    if `"`cargo_dir'"' != "" {
        foreach prof in release debug {
            local cand `"`cargo_dir'/`prof'/`exe'"'
            capture confirm file `"`cand'"'
            if _rc == 0 {
                return local bin `"`cand'"'
                exit 0
            }
        }
    }

    foreach cand in "target/release/`exe'" "target/debug/`exe'" "../../target/release/`exe'" "../../target/debug/`exe'" {
        capture confirm file `"`cand'"'
        if _rc == 0 {
            return local bin `"`cand'"'
            exit 0
        }
    }

    // Fall back to executable on system PATH.
    return local bin `"`exe'"'
end

program define _factor_shell_exec
    version 16.0
    args bin cli_args out_json err_txt

    if "`c(os)'" == "Windows" {
        quietly shell "`bin'" `cli_args' --output "`out_json'" >NUL 2>"`err_txt'"
    }
    else {
        quietly shell "`bin'" `cli_args' --output "`out_json'" >/dev/null 2>"`err_txt'"
    }

    capture confirm file "`out_json'"
    if _rc != 0 {
        display as error "factor: factor-cli failed to produce JSON output."
        capture confirm file "`err_txt'"
        if _rc == 0 {
            mata: _factor_rs_print_err_file(st_local("err_txt"))
        }
        exit 198
    }
    mata: st_local("_json_nonempty", strofreal(_factor_rs_file_nonempty(st_local("out_json"))))
    if "`_json_nonempty'" != "1" {
        display as error "factor: factor-cli produced an empty JSON file."
        capture confirm file "`err_txt'"
        if _rc == 0 {
            mata: _factor_rs_print_err_file(st_local("err_txt"))
        }
        exit 198
    }
end

* ===========================================================================
* 1. Connor-Korajczyk (1986) Asymptotic PCA  (eclass)
* ===========================================================================

program define _factor_pca, eclass
    version 16.0
    syntax [varlist(numeric default=none)] [if] [in] [using/] ///
        [, K(integer 5) KMax(integer 0) DEmean(string) SOLver(string) ///
           ROWSAssets THReads(integer 0) BIN(string)]

    if `"`using'"' == "" & `"`varlist'"' == "" {
        display as error "factor pca: specify either a varlist or `using filename.csv'"
        exit 198
    }
    if `k' < 1 {
        display as error "factor pca: k() must be a positive integer"
        exit 198
    }

    _factor_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(bin)'"'

    tempfile in_csv out_json err_txt
    if `"`using'"' != "" {
        local csv_arg `"`using'"'
    }
    else {
        marksample touse, novarlist
        local transpose = ("`rowsassets'" == "")
        mata: _factor_rs_write_wide_csv(st_local("varlist"), st_local("touse"), st_local("in_csv"), "asset_id", "ASSET", `transpose', 1)
        local csv_arg `"`in_csv'"'
    }

    local cli_args `"pca --input "`csv_arg'" -k `k' --json --full"'
    if `kmax' > 0 {
        local cli_args `"`cli_args' --k-max `kmax'"'
    }
    if `"`demean'"' != "" {
        local cli_args `"`cli_args' --demean `demean'"'
    }
    if `"`solver'"' != "" {
        local cli_args `"`cli_args' --solver `solver'"'
    }
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _factor_shell_exec `"`cli_bin'"' `"`cli_args'"' "`out_json'" "`err_txt'"

    tempname m_eig m_evr m_cvr m_load m_fac m_ar2
    mata: _factor_rs_parse_pca(st_local("out_json"), "`m_eig'", "`m_evr'", "`m_cvr'", "`m_load'", "`m_fac'", "`m_ar2'")

    ereturn clear
    ereturn scalar N             = `_pca_n_assets'
    ereturn scalar T             = `_pca_n_periods'
    ereturn scalar K             = `_pca_k'
    ereturn scalar total_r2      = `_pca_total_r2'
    ereturn scalar sigma_sq_hat  = `_pca_sigma_sq_hat'
    if "`_pca_has_ic'" == "1" {
        ereturn scalar k_max     = `_pca_k_max'
        ereturn scalar k_opt_ic1 = `_pca_k_opt_ic1'
        ereturn scalar k_opt_ic2 = `_pca_k_opt_ic2'
        ereturn scalar k_opt_ic3 = `_pca_k_opt_ic3'
        ereturn scalar k_opt_er  = `_pca_k_opt_er'
        ereturn scalar k_opt_gr  = `_pca_k_opt_gr'
    }
    ereturn matrix eigenvalues               = `m_eig'
    ereturn matrix explained_variance_ratio  = `m_evr'
    ereturn matrix cumulative_variance_ratio = `m_cvr'
    if "`_pca_has_load'" == "1" {
        ereturn matrix loadings = `m_load'
    }
    if "`_pca_has_fac'" == "1" {
        ereturn matrix factors  = `m_fac'
    }
    if "`_pca_has_ar2'" == "1" {
        ereturn matrix asset_r2 = `m_ar2'
    }
    ereturn local dual_form `"`_pca_dual_form'"'
    ereturn local cli_bin   `"`cli_bin'"'
    ereturn local subcmd    "pca"
    ereturn local cmd       "factor"

    display as text ""
    display as text "Connor-Korajczyk (1986) Asymptotic PCA  (factor-cli pure Rust)"
    display as text "  N = " as result %6.0f e(N) as text "   T = " as result %6.0f e(T) ///
        as text "   K = " as result %3.0f e(K) as text "   dual = " as result "`e(dual_form)'"
    display as text "  Total R^2 = " as result %8.4f e(total_r2) ///
        as text "   Residual Var = " as result %11.4e e(sigma_sq_hat)
    if "`_pca_has_ic'" == "1" {
        display as text "  IC selection: ICp1=" as result e(k_opt_ic1) ///
            as text ", ICp2=" as result e(k_opt_ic2) ///
            as text ", ICp3=" as result e(k_opt_ic3) ///
            as text ", ER=" as result e(k_opt_er) ///
            as text ", GR=" as result e(k_opt_gr)
    }
end

* ===========================================================================
* 2. Kelly-Pruitt-Su (2019) Instrumented PCA  (eclass)
* ===========================================================================

program define _factor_ipca, eclass
    version 16.0
    syntax [varlist(numeric default=none)] [if] [in] [using/] ///
        [, ID(varname) TIme(varname) K(integer 5) ALpha ///
           THReads(integer 0) BIN(string)]

    if `"`using'"' == "" & `"`varlist'"' == "" {
        display as error "factor ipca: specify `depvar indepvars, id(var) time(var)' or `using panel.csv'"
        exit 198
    }
    if `k' < 1 {
        display as error "factor ipca: k() must be a positive integer"
        exit 198
    }

    _factor_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(bin)'"'

    tempfile in_csv out_json err_txt
    if `"`using'"' != "" {
        local csv_arg `"`using'"'
    }
    else {
        if "`id'" == "" | "`time'" == "" {
            display as error "factor ipca: id(varname) and time(varname) are required with in-memory data"
            exit 198
        }
        gettoken depvar chars : varlist
        if `"`chars'"' == "" {
            display as error "factor ipca: specify at least one characteristic variable after `depvar'"
            exit 198
        }
        marksample touse, novarlist
        markout `touse' `id' `time', strok
        mata: _factor_rs_write_long_csv(st_local("id"), st_local("time"), st_local("depvar"), st_local("chars"), st_local("touse"), st_local("in_csv"))
        local csv_arg `"`in_csv'"'
    }

    local cli_args `"ipca --input "`csv_arg'" -k `k' --json --full"'
    if "`alpha'" != "" {
        local cli_args `"`cli_args' --include-alpha"'
    }
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _factor_shell_exec `"`cli_bin'"' `"`cli_args'"' "`out_json'" "`err_txt'"

    tempname m_fmeans m_gb m_ga m_fcov m_fac
    mata: _factor_rs_parse_ipca(st_local("out_json"), "`m_fmeans'", "`m_gb'", "`m_ga'", "`m_fcov'", "`m_fac'")

    ereturn clear
    ereturn scalar K                     = `k'
    ereturn scalar converged             = `_ipca_converged'
    ereturn scalar iterations            = `_ipca_iterations'
    ereturn scalar final_diff            = `_ipca_final_diff'
    ereturn scalar total_r2              = `_ipca_total_r2'
    ereturn scalar predictive_r2         = `_ipca_predictive_r2'
    ereturn scalar managed_total_r2      = `_ipca_managed_total_r2'
    ereturn scalar managed_predictive_r2 = `_ipca_managed_pred_r2'
    ereturn scalar initial_objective     = `_ipca_init_obj'
    ereturn scalar final_objective       = `_ipca_final_obj'
    ereturn scalar include_alpha         = ("`alpha'" != "")
    ereturn matrix factor_means          = `m_fmeans'
    if "`_ipca_has_gb'" == "1" {
        ereturn matrix gamma_beta = `m_gb'
    }
    if "`_ipca_has_ga'" == "1" {
        ereturn matrix gamma_alpha = `m_ga'
    }
    if "`_ipca_has_fcov'" == "1" {
        ereturn matrix factor_cov = `m_fcov'
    }
    if "`_ipca_has_fac'" == "1" {
        ereturn matrix factors = `m_fac'
    }
    ereturn local cli_bin `"`cli_bin'"'
    ereturn local subcmd  "ipca"
    ereturn local cmd     "factor"

    display as text ""
    display as text "Kelly-Pruitt-Su (2019) IPCA  (factor-cli pure Rust)"
    display as text "  K = " as result %3.0f e(K) ///
        as text "   Converged = " as result e(converged) ///
        as text " in " as result e(iterations) as text " iters" ///
        as text "   (alpha = " as result e(include_alpha) as text ")"
    display as text "  Panel R^2:   total = " as result %7.4f e(total_r2) ///
        as text "   predictive = " as result %7.4f e(predictive_r2)
    display as text "  Managed R^2: total = " as result %7.4f e(managed_total_r2) ///
        as text "   predictive = " as result %7.4f e(managed_predictive_r2)
end

* ===========================================================================
* 3. Giglio-Xiu (2021) 3-Pass Risk Premia  (eclass, posts e(b) & e(V) HAC)
* ===========================================================================

program define _factor_threepass, eclass
    version 16.0
    syntax [if] [in] [, RETurns(varlist numeric) FACtors(varlist numeric) ///
        RETURNSFile(string) FACTORSFile(string) K(integer 5) ZEROBeta ///
        SOLver(string) ROWSAssets THReads(integer 0) BIN(string)]

    if `"`returnsfile'"' == "" & `"`returns'"' == "" {
        display as error "factor threepass: specify returns(varlist) or returnsfile(path)"
        exit 198
    }
    if `"`factorsfile'"' == "" & `"`factors'"' == "" {
        display as error "factor threepass: specify factors(varlist) or factorsfile(path)"
        exit 198
    }

    _factor_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(bin)'"'

    tempfile ret_csv fac_csv out_json err_txt
    local transpose = ("`rowsassets'" == "")
    if `"`returnsfile'"' == "" | `"`factorsfile'"' == "" {
        marksample touse, novarlist
        if `"`returnsfile'"' == "" {
            markout `touse' `returns'
        }
        if `"`factorsfile'"' == "" {
            markout `touse' `factors'
        }
    }

    if `"`returnsfile'"' != "" {
        local ret_arg `"`returnsfile'"'
    }
    else {
        mata: _factor_rs_write_wide_csv(st_local("returns"), st_local("touse"), st_local("ret_csv"), "asset_id", "ASSET", `transpose', 0)
        local ret_arg `"`ret_csv'"'
    }

    if `"`factorsfile'"' != "" {
        local fac_arg `"`factorsfile'"'
    }
    else {
        mata: _factor_rs_write_wide_csv(st_local("factors"), st_local("touse"), st_local("fac_csv"), "factor_name", "FACTOR", `transpose', 0)
        local fac_arg `"`fac_csv'"'
    }

    local cli_args `"three-pass --returns "`ret_arg'" --factors "`fac_arg'" -k `k' --json --full"'
    if "`zerobeta'" != "" {
        local cli_args `"`cli_args' --zero-beta"'
    }
    if `"`solver'"' != "" {
        local cli_args `"`cli_args' --solver `solver'"'
    }
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _factor_shell_exec `"`cli_bin'"' `"`cli_args'"' "`out_json'" "`err_txt'"

    tempname m_b m_vhac m_viid m_lat m_diag m_eta
    mata: _factor_rs_parse_threepass(st_local("out_json"), "`m_b'", "`m_vhac'", "`m_viid'", "`m_lat'", "`m_diag'", "`m_eta'")

    ereturn clear
    if "`_gx_has_vhac'" == "1" {
        ereturn post `m_b' `m_vhac'
    }
    else {
        ereturn post `m_b'
    }
    ereturn scalar K                  = `_gx_n_factors'
    ereturn scalar n_candidates       = `_gx_n_cand'
    ereturn scalar cross_sectional_r2 = `_gx_cs_r2'
    ereturn scalar pca_total_r2       = `_gx_pca_r2'
    if "`_gx_has_zb'" == "1" {
        ereturn scalar zero_beta_rate = `_gx_zero_beta'
    }
    ereturn matrix latent_risk_premia = `m_lat'
    ereturn matrix diagnostics        = `m_diag'
    if "`_gx_has_viid'" == "1" {
        ereturn matrix V_iid = `m_viid'
    }
    if "`_gx_has_eta'" == "1" {
        ereturn matrix eta = `m_eta'
    }
    ereturn local factor_names `"`_gx_names'"'
    ereturn local vce          "hac"
    ereturn local cli_bin      `"`cli_bin'"'
    ereturn local subcmd       "threepass"
    ereturn local cmd          "factor"

    display as text ""
    display as text "Giglio-Xiu (2021) 3-Pass Omitted-Factor-Robust Risk Premia  (HAC VCE)"
    display as text "  K = " as result %3.0f e(K) ///
        as text "   Cross-Sectional R^2 = " as result %7.4f e(cross_sectional_r2) ///
        as text "   PCA R^2 = " as result %7.4f e(pca_total_r2)
    ereturn display
end

* ===========================================================================
* 4. Harvey-Liu-Zhu (2016) Factor-Zoo Multiple Testing  (rclass)
* ===========================================================================

program define _factor_hlz, rclass
    version 16.0
    syntax [varname(numeric default=none)] [if] [in] [using/] ///
        [, Name(varname) DF(varname numeric) ALpha(real 0.05) ///
           THReads(integer 0) BIN(string)]

    if `"`using'"' == "" & `"`varlist'"' == "" {
        display as error "factor hlz: specify a t-statistic variable or `using zoo.csv'"
        exit 198
    }

    _factor_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(bin)'"'

    tempfile in_csv out_json err_txt
    if `"`using'"' != "" {
        local csv_arg `"`using'"'
    }
    else {
        marksample touse
        if "`df'" != "" {
            markout `touse' `df'
        }
        mata: _factor_rs_write_hlz_csv(st_local("varlist"), st_local("name"), st_local("df"), st_local("touse"), st_local("in_csv"))
        local csv_arg `"`in_csv'"'
    }

    local cli_args `"hlz --input "`csv_arg'" --alpha `alpha' --json --full"'
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _factor_shell_exec `"`cli_bin'"' `"`cli_args'"' "`out_json'" "`err_txt'"

    tempname m_tests
    mata: _factor_rs_parse_hlz(st_local("out_json"), "`m_tests'")

    return scalar m_effective           = `_hlz_m_eff'
    return scalar alpha                 = `_hlz_alpha'
    return scalar c_m                   = `_hlz_c_m'
    return scalar n_rejected_raw        = `_hlz_rej_raw'
    return scalar n_rejected_bonferroni = `_hlz_rej_bonf'
    return scalar n_rejected_holm       = `_hlz_rej_holm'
    return scalar n_rejected_bh         = `_hlz_rej_bh'
    return scalar n_rejected_bhy        = `_hlz_rej_bhy'
    return scalar t_hurdle_single       = `_hlz_h_single'
    return scalar p_cutoff_bonferroni   = `_hlz_h_bonf_p'
    return scalar t_hurdle_bonferroni   = `_hlz_h_bonf'
    return scalar t_hurdle_holm_min     = `_hlz_h_holm'
    return scalar t_hurdle_bh_first     = `_hlz_h_bh'
    return scalar t_hurdle_bhy_first    = `_hlz_h_bhy_first'
    return scalar t_hurdle_bhy_median   = `_hlz_h_bhy_med'
    return scalar t_hurdle_bhy_last     = `_hlz_h_bhy_last'
    return scalar t_hurdle_bhy_emp      = `_hlz_h_bhy_emp'
    if "`_hlz_has_tests'" == "1" {
        return matrix tests = `m_tests'
    }
    return local cli_bin `"`cli_bin'"'
    return local subcmd  "hlz"

    display as text ""
    display as text "Harvey-Liu-Zhu (2016) Multiple Testing  (factor-cli pure Rust)"
    display as text "  M = " as result %6.0f return(m_effective) ///
        as text "   alpha = " as result %6.3f return(alpha) ///
        as text "   c(M) = " as result %8.4f return(c_m)
    display as text "  Rejections: raw=" as result return(n_rejected_raw) ///
        as text ", Bonf=" as result return(n_rejected_bonferroni) ///
        as text ", Holm=" as result return(n_rejected_holm) ///
        as text ", BH=" as result return(n_rejected_bh) ///
        as text ", BHY=" as result return(n_rejected_bhy)
    display as text "  t-Hurdles:  Bonf=" as result %6.3f return(t_hurdle_bonferroni) ///
        as text ", BHY(1)=" as result %6.3f return(t_hurdle_bhy_first) ///
        as text ", BHY(emp)=" as result %6.3f return(t_hurdle_bhy_emp)
end

* ===========================================================================
* 5. Barillas-Shanken (2017) Squared Sharpe & GRS Spanning Test  (rclass)
* ===========================================================================

program define _factor_sharpe, rclass
    version 16.0
    syntax [if] [in] [, BENCHmark(varlist numeric) FACtors(varlist numeric) ///
        BENCHMARKFile(string) FACTORSFile(string) ROWSAssets ///
        THReads(integer 0) BIN(string)]

    if `"`benchmarkfile'"' == "" & `"`benchmark'"' == "" {
        display as error "factor sharpe: specify benchmark(varlist) or benchmarkfile(path)"
        exit 198
    }
    if `"`factorsfile'"' == "" & `"`factors'"' == "" {
        display as error "factor sharpe: specify factors(varlist) or factorsfile(path)"
        exit 198
    }

    _factor_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(bin)'"'

    tempfile bench_csv fac_csv out_json err_txt
    local transpose = ("`rowsassets'" == "")
    if `"`benchmarkfile'"' == "" | `"`factorsfile'"' == "" {
        marksample touse, novarlist
        if `"`benchmarkfile'"' == "" {
            markout `touse' `benchmark'
        }
        if `"`factorsfile'"' == "" {
            markout `touse' `factors'
        }
    }

    if `"`benchmarkfile'"' != "" {
        local bench_arg `"`benchmarkfile'"'
    }
    else {
        mata: _factor_rs_write_wide_csv(st_local("benchmark"), st_local("touse"), st_local("bench_csv"), "factor_name", "BENCH", `transpose', 0)
        local bench_arg `"`bench_csv'"'
    }

    if `"`factorsfile'"' != "" {
        local fac_arg `"`factorsfile'"'
    }
    else {
        mata: _factor_rs_write_wide_csv(st_local("factors"), st_local("touse"), st_local("fac_csv"), "factor_name", "TEST", `transpose', 0)
        local fac_arg `"`fac_csv'"'
    }

    local cli_args `"sharpe --benchmark "`bench_arg'" --factors "`fac_arg'" --json --full"'
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _factor_shell_exec `"`cli_bin'"' `"`cli_args'"' "`out_json'" "`err_txt'"

    tempname m_alpha m_se m_t m_beta
    mata: _factor_rs_parse_sharpe(st_local("out_json"), "`m_alpha'", "`m_se'", "`m_t'", "`m_beta'")

    return scalar k1               = `_sh_k1'
    return scalar k2               = `_sh_k2'
    return scalar T                = `_sh_t_obs'
    return scalar df1              = `_sh_df1'
    return scalar df2              = `_sh_df2'
    return scalar sh2_benchmark    = `_sh_sh2_bench'
    return scalar sh2_combined     = `_sh_sh2_comb'
    return scalar delta_sh2        = `_sh_delta_sh2'
    return scalar grs_f_stat       = `_sh_grs_f'
    return scalar p_value          = `_sh_p_val'
    return scalar wald_chi2_stat   = `_sh_wald_chi2'
    return scalar wald_chi2_pvalue = `_sh_wald_p'
    if "`_sh_has_full'" == "1" {
        return matrix alphas       = `m_alpha'
        return matrix alpha_se_ols = `m_se'
        return matrix alpha_t_ols  = `m_t'
        return matrix betas        = `m_beta'
    }
    return local cli_bin `"`cli_bin'"'
    return local subcmd  "sharpe"

    display as text ""
    display as text "Barillas-Shanken (2017) Squared Sharpe & GRS Spanning Test"
    display as text "  K1 = " as result %3.0f return(k1) ///
        as text "   K2 = " as result %3.0f return(k2) ///
        as text "   T = " as result %6.0f return(T)
    display as text "  Sh^2(bench) = " as result %9.5f return(sh2_benchmark) ///
        as text "   Sh^2(comb) = " as result %9.5f return(sh2_combined) ///
        as text "   Delta Sh^2 = " as result %9.5f return(delta_sh2)
    display as text "  GRS F(" as result return(df1) as text "," as result return(df2) ///
        as text ") = " as result %8.4f return(grs_f_stat) ///
        as text " (p = " as result %9.3e return(p_value) as text ")" ///
        as text "   Wald chi2 = " as result %8.4f return(wald_chi2_stat) ///
        as text " (p = " as result %9.3e return(wald_chi2_pvalue) as text ")"
end

* ===========================================================================
* 6. Full Pipeline `estimate` (eclass) & `info` (rclass)
* ===========================================================================

program define _factor_estimate, eclass
    version 16.0
    syntax using/ [, FACTORSFile(string) K(integer 0) KMax(integer 0) ///
        ALpha(real 0.05) DEmean(string) SOLver(string) ZEROBeta ///
        THReads(integer 0) BIN(string)]

    _factor_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(bin)'"'

    tempfile out_json err_txt
    local cli_args `"estimate --input "`using'" --alpha `alpha'"'
    if `"`factorsfile'"' != "" {
        local cli_args `"`cli_args' --factors "`factorsfile'""'
    }
    if `k' > 0 {
        local cli_args `"`cli_args' -k `k'"'
    }
    if `kmax' > 0 {
        local cli_args `"`cli_args' --k-max `kmax'"'
    }
    if `"`demean'"' != "" {
        local cli_args `"`cli_args' --demean `demean'"'
    }
    if `"`solver'"' != "" {
        local cli_args `"`cli_args' --solver `solver'"'
    }
    if "`zerobeta'" != "" {
        local cli_args `"`cli_args' --zero-beta"'
    }
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }

    _factor_shell_exec `"`cli_bin'"' `"`cli_args'"' "`out_json'" "`err_txt'"

    mata: _factor_rs_parse_estimate(st_local("out_json"))

    ereturn clear
    ereturn scalar elapsed_ms = `_est_elapsed_ms'
    ereturn scalar threads    = `_est_threads'
    if "`_est_has_pca'" == "1" {
        ereturn scalar pca_total_r2 = `_est_pca_r2'
    }
    if "`_est_has_ipca'" == "1" {
        ereturn scalar ipca_restricted_r2   = `_est_ipca_res_r2'
        ereturn scalar ipca_unrestricted_r2 = `_est_ipca_unres_r2'
    }
    if "`_est_has_gx'" == "1" {
        ereturn scalar three_pass_cs_r2 = `_est_gx_r2'
    }
    if "`_est_has_hlz'" == "1" {
        ereturn scalar hlz_n_rejected_bhy = `_est_hlz_bhy'
    }
    if "`_est_has_sh'" == "1" {
        ereturn scalar grs_f_stat = `_est_grs_f'
        ereturn scalar grs_p_value = `_est_grs_p'
    }
    ereturn local mode    `"`_est_mode'"'
    ereturn local cli_bin `"`cli_bin'"'
    ereturn local subcmd  "estimate"
    ereturn local cmd     "factor"

    display as text ""
    display as text "factor-cli estimate (`e(mode)') completed in " ///
        as result %7.2f e(elapsed_ms) as text " ms (" as result e(threads) as text " threads)"
end

program define _factor_info, rclass
    version 16.0
    syntax [, BIN(string)]

    _factor_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(bin)'"'

    tempfile out_json err_txt
    quietly shell "`cli_bin'" info >"`out_json'" 2>"`err_txt'"

    capture confirm file "`out_json'"
    if _rc != 0 {
        display as error `"factor info: failed to execute `cli_bin'"'
        exit 198
    }
    mata: st_local("_json_nonempty", strofreal(_factor_rs_file_nonempty(st_local("out_json"))))
    if "`_json_nonempty'" != "1" {
        display as error `"factor info: empty output from `cli_bin'"'
        exit 198
    }

    mata: _factor_rs_parse_info(st_local("out_json"))
    return scalar external_dependencies = `_info_deps'
    return scalar available_threads     = `_info_threads'
    return local version                `"`_info_version'"'
    return local cli_bin                `"`cli_bin'"'

    display as text "factor-cli " as result "`_info_version'" ///
        as text " (" as result "`cli_bin'" as text ") | deps=" ///
        as result return(external_dependencies) ///
        as text " | threads=" as result return(available_threads)
end

* ===========================================================================
* Compiled Mata Helpers: IEEE-754 CSV Export + Zero-Dep RFC-8259 JSON Parser
* ===========================================================================

mata:
mata set matastrict on

real scalar _factor_rs_file_nonempty(string scalar path)
{
    string colvector lines
    lines = cat(path)
    return(rows(lines) > 0)
}

void _factor_rs_print_err_file(string scalar path)
{
    string colvector lines
    real scalar i
    lines = cat(path)
    for (i = 1; i <= rows(lines); i++) {
        errprintf("%s\n", lines[i])
    }
}

string scalar _factor_rs_fmt_f64(real scalar x)
{
    if (x == 0) return("0.0")
    return(strtrim(strofreal(x, "%25.16e")))
}

string scalar _factor_rs_csv_escape(string scalar cell)
{
    string scalar q
    q = char(34)
    if (strpos(cell, ",") > 0 | strpos(cell, q) > 0 |
        strpos(cell, char(10)) > 0 | strpos(cell, char(13)) > 0) {
        return(q + subinstr(cell, q, q + q, .) + q)
    }
    return(cell)
}

string colvector _factor_rs_read_key_col(string scalar varname, string scalar touse_var)
{
    real colvector num_v
    string colvector out
    real scalar i, n
    if (st_isstrvar(varname)) {
        return(st_sdata(., varname, touse_var))
    }
    num_v = st_data(., varname, touse_var)
    n = rows(num_v)
    out = J(n, 1, "")
    for (i = 1; i <= n; i++) {
        out[i] = strtrim(strofreal(num_v[i], "%18.0g"))
    }
    return(out)
}

void _factor_rs_write_wide_csv(
    string scalar varlist_str,
    string scalar touse_var,
    string scalar out_path,
    string scalar id_header,
    string scalar row_prefix,
    real scalar transpose_flag,
    real scalar allow_missing
)
{
    string rowvector vnames
    real matrix X, M
    real scalar nr, nc, i, j, fh
    string scalar hdr, line, rname, cell

    vnames = tokens(varlist_str)
    X = st_data(., vnames, touse_var)
    if (rows(X) == 0 | cols(X) == 0) {
        _error(2000, "no observations selected for factor-cli export")
    }

    if (transpose_flag) {
        M = X'
    }
    else {
        M = X
    }
    nr = rows(M)
    nc = cols(M)

    (void) _unlink(out_path)
    fh = fopen(out_path, "w")
    hdr = id_header
    for (j = 1; j <= nc; j++) {
        if (transpose_flag) {
            hdr = hdr + ",T" + sprintf("%04.0f", j)
        }
        else {
            hdr = hdr + "," + _factor_rs_csv_escape(vnames[j])
        }
    }
    fput(fh, hdr)

    for (i = 1; i <= nr; i++) {
        if (transpose_flag) {
            rname = _factor_rs_csv_escape(vnames[i])
        }
        else {
            rname = row_prefix + "_" + sprintf("%04.0f", i)
        }
        line = rname
        for (j = 1; j <= nc; j++) {
            if (missing(M[i, j])) {
                if (!allow_missing) {
                    fclose(fh)
                    _error(416, "missing values not permitted in this matrix")
                }
                cell = ""
            }
            else {
                cell = _factor_rs_fmt_f64(M[i, j])
            }
            line = line + "," + cell
        }
        fput(fh, line)
    }
    fclose(fh)
}

void _factor_rs_write_long_csv(
    string scalar id_var,
    string scalar time_var,
    string scalar ret_var,
    string scalar chars_str,
    string scalar touse_var,
    string scalar out_path
)
{
    string colvector ids, times
    string rowvector cnames
    real colvector rets
    real matrix Z
    real scalar n, l, i, j, fh, n_written
    string scalar hdr, line, cname

    ids = _factor_rs_read_key_col(id_var, touse_var)
    times = _factor_rs_read_key_col(time_var, touse_var)
    rets = st_data(., ret_var, touse_var)
    cnames = tokens(chars_str)
    Z = st_data(., cnames, touse_var)
    n = rows(rets)
    l = cols(Z)
    if (n == 0 | l == 0) {
        _error(2000, "no observations selected for factor ipca export")
    }

    (void) _unlink(out_path)
    fh = fopen(out_path, "w")
    hdr = "asset_id,period,ret"
    for (j = 1; j <= l; j++) {
        cname = cnames[j]
        if (strlower(cname) == "asset_id" | strlower(cname) == "period" | strlower(cname) == "ret") {
            cname = "char_" + cname
        }
        hdr = hdr + "," + _factor_rs_csv_escape(cname)
    }
    fput(fh, hdr)

    n_written = 0
    for (i = 1; i <= n; i++) {
        if (missing(rets[i])) continue
        line = _factor_rs_csv_escape(ids[i]) + "," + _factor_rs_csv_escape(times[i]) + "," + _factor_rs_fmt_f64(rets[i])
        for (j = 1; j <= l; j++) {
            if (missing(Z[i, j])) {
                fclose(fh)
                _error(416, "missing characteristic value for observed return in factor ipca")
            }
            line = line + "," + _factor_rs_fmt_f64(Z[i, j])
        }
        fput(fh, line)
        n_written = n_written + 1
    }
    fclose(fh)
    if (n_written == 0) {
        _error(2000, "no non-missing return observations for factor ipca")
    }
}

void _factor_rs_write_hlz_csv(
    string scalar tstat_var,
    string scalar name_var,
    string scalar df_var,
    string scalar touse_var,
    string scalar out_path
)
{
    real colvector tstats, dfs
    string colvector names
    real scalar n, i, fh, has_df
    string scalar line

    tstats = st_data(., tstat_var, touse_var)
    n = rows(tstats)
    if (n == 0) {
        _error(2000, "no observations selected for factor hlz")
    }
    if (name_var != "") {
        names = _factor_rs_read_key_col(name_var, touse_var)
    }
    else {
        names = J(n, 1, "")
        for (i = 1; i <= n; i++) {
            names[i] = "FACTOR_" + sprintf("%04.0f", i)
        }
    }
    has_df = (df_var != "")
    if (has_df) {
        dfs = st_data(., df_var, touse_var)
    }

    (void) _unlink(out_path)
    fh = fopen(out_path, "w")
    if (has_df) {
        fput(fh, "factor_name,t_stat,df")
    }
    else {
        fput(fh, "factor_name,t_stat")
    }
    for (i = 1; i <= n; i++) {
        line = _factor_rs_csv_escape(names[i]) + "," + _factor_rs_fmt_f64(tstats[i])
        if (has_df) {
            line = line + "," + _factor_rs_fmt_f64(dfs[i])
        }
        fput(fh, line)
    }
    fclose(fh)
}

// ---------------------------------------------------------------------------
// Minimal RFC-8259 JSON scanner (zero external dependencies)
// ---------------------------------------------------------------------------

string scalar _factor_rs_read_json(string scalar path)
{
    string colvector lines
    lines = cat(path)
    if (rows(lines) == 0) return("")
    return(invtokens(lines', " "))
}

real scalar _factor_rs_skip_ws(string scalar s, real scalar pos)
{
    real scalar n
    string scalar ch
    n = strlen(s)
    while (pos <= n) {
        ch = substr(s, pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            pos = pos + 1
        }
        else {
            break
        }
    }
    return(pos)
}

real scalar _factor_rs_skip_str(string scalar s, real scalar pos)
{
    real scalar n
    string scalar ch, bs, dq
    n = strlen(s)
    bs = char(92)
    dq = char(34)
    pos = pos + 1 // skip opening quote
    while (pos <= n) {
        ch = substr(s, pos, 1)
        if (ch == bs) {
            pos = pos + 2
        }
        else if (ch == dq) {
            return(pos + 1)
        }
        else {
            pos = pos + 1
        }
    }
    return(n + 1)
}

real scalar _factor_rs_skip_val(string scalar s, real scalar pos)
{
    real scalar n, depth
    string scalar ch, dq
    n = strlen(s)
    dq = char(34)
    pos = _factor_rs_skip_ws(s, pos)
    if (pos > n) return(pos)
    ch = substr(s, pos, 1)

    if (ch == dq) {
        return(_factor_rs_skip_str(s, pos))
    }
    if (ch == "{" | ch == "[") {
        depth = 0
        while (pos <= n) {
            ch = substr(s, pos, 1)
            if (ch == dq) {
                pos = _factor_rs_skip_str(s, pos)
                continue
            }
            if (ch == "{" | ch == "[") {
                depth = depth + 1
            }
            else if (ch == "}" | ch == "]") {
                depth = depth - 1
                if (depth == 0) return(pos + 1)
            }
            pos = pos + 1
        }
        return(n + 1)
    }
    // Primitive: number, true, false, null
    while (pos <= n) {
        ch = substr(s, pos, 1)
        if (ch == "," | ch == "}" | ch == "]" | ch == " " |
            ch == char(9) | ch == char(10) | ch == char(13)) {
            break
        }
        pos = pos + 1
    }
    return(pos)
}

string scalar _factor_rs_unquote(string scalar raw)
{
    string scalar s, out, ch, nxt, bs, dq
    real scalar i, n
    bs = char(92)
    dq = char(34)
    s = strtrim(raw)
    n = strlen(s)
    if (n >= 2 & substr(s, 1, 1) == dq & substr(s, n, 1) == dq) {
        s = substr(s, 2, n - 2)
    }
    out = ""
    i = 1
    n = strlen(s)
    while (i <= n) {
        ch = substr(s, i, 1)
        if (ch == bs & i < n) {
            nxt = substr(s, i + 1, 1)
            if (nxt == "n") out = out + char(10)
            else if (nxt == "r") out = out + char(13)
            else if (nxt == "t") out = out + char(9)
            else out = out + nxt
            i = i + 2
        }
        else {
            out = out + ch
            i = i + 1
        }
    }
    return(out)
}

string scalar _factor_rs_get_field(string scalar obj, string scalar key)
{
    real scalar pos, n, k_start, k_end, v_start, v_end
    string scalar ch, k_raw, dq

    n = strlen(obj)
    dq = char(34)
    pos = _factor_rs_skip_ws(obj, 1)
    if (pos > n | substr(obj, pos, 1) != "{") return("")
    pos = pos + 1

    while (pos <= n) {
        pos = _factor_rs_skip_ws(obj, pos)
        if (pos > n) break
        ch = substr(obj, pos, 1)
        if (ch == "}") break
        if (ch == ",") {
            pos = pos + 1
            continue
        }
        if (ch != dq) break

        k_start = pos
        k_end = _factor_rs_skip_str(obj, pos)
        k_raw = _factor_rs_unquote(substr(obj, k_start, k_end - k_start))
        pos = _factor_rs_skip_ws(obj, k_end)
        if (pos > n | substr(obj, pos, 1) != ":") break
        pos = _factor_rs_skip_ws(obj, pos + 1)

        v_start = pos
        v_end = _factor_rs_skip_val(obj, pos)
        if (k_raw == key) {
            return(strtrim(substr(obj, v_start, v_end - v_start)))
        }
        pos = v_end
    }
    return("")
}

real scalar _factor_rs_parse_num(string scalar raw)
{
    string scalar s
    s = strtrim(raw)
    if (s == "" | s == "null") return(.)
    if (s == "true") return(1)
    if (s == "false") return(0)
    return(strtoreal(s))
}

string colvector _factor_rs_split_array(string scalar arr)
{
    real scalar pos, n, v_start, v_end, count, cap
    string scalar ch
    string colvector items

    n = strlen(arr)
    pos = _factor_rs_skip_ws(arr, 1)
    if (pos > n | substr(arr, pos, 1) != "[") return(J(0, 1, ""))
    pos = pos + 1

    cap = 16
    items = J(cap, 1, "")
    count = 0

    while (pos <= n) {
        pos = _factor_rs_skip_ws(arr, pos)
        if (pos > n) break
        ch = substr(arr, pos, 1)
        if (ch == "]") break
        if (ch == ",") {
            pos = pos + 1
            continue
        }
        v_start = pos
        v_end = _factor_rs_skip_val(arr, pos)
        count = count + 1
        if (count > cap) {
            cap = cap * 2
            items = items \ J(cap - rows(items), 1, "")
        }
        items[count] = strtrim(substr(arr, v_start, v_end - v_start))
        pos = v_end
    }
    if (count == 0) return(J(0, 1, ""))
    return(items[1..count])
}

real rowvector _factor_rs_parse_vec(string scalar raw)
{
    string colvector elems
    real rowvector out
    real scalar i
    elems = _factor_rs_split_array(raw)
    if (rows(elems) == 0) return(J(1, 0, .))
    out = J(1, rows(elems), .)
    for (i = 1; i <= rows(elems); i++) {
        out[i] = _factor_rs_parse_num(elems[i])
    }
    return(out)
}

real matrix _factor_rs_parse_mat(string scalar raw)
{
    string colvector r_elems
    real rowvector row1, rvec
    real matrix M
    real scalar nr, nc, i
    r_elems = _factor_rs_split_array(raw)
    nr = rows(r_elems)
    if (nr == 0) return(J(0, 0, .))
    row1 = _factor_rs_parse_vec(r_elems[1])
    nc = cols(row1)
    M = J(nr, nc, .)
    M[1, .] = row1
    for (i = 2; i <= nr; i++) {
        rvec = _factor_rs_parse_vec(r_elems[i])
        M[i, .] = rvec
    }
    return(M)
}

string scalar _factor_rs_num_to_local(real scalar x)
{
    if (missing(x)) return(".")
    return(_factor_rs_fmt_f64(x))
}

string colvector _factor_rs_unique_stripes(string colvector raw_names)
{
    real scalar n, i, j, k, dup
    string colvector out
    string scalar base, cand

    n = rows(raw_names)
    out = J(n, 1, "")
    for (i = 1; i <= n; i++) {
        base = strtoname(strtrim(raw_names[i]))
        if (base == "" | base == "_") base = "F" + sprintf("%g", i)
        cand = base
        k = 2
        while (1) {
            dup = 0
            for (j = 1; j < i; j++) {
                if (out[j] == cand) {
                    dup = 1
                    break
                }
            }
            if (!dup) break
            cand = base + "_" + sprintf("%g", k)
            k = k + 1
        }
        out[i] = cand
    }
    return(out)
}

// ---------------------------------------------------------------------------
// Per-estimator JSON -> Stata e()/r() loaders
// ---------------------------------------------------------------------------

void _factor_rs_parse_pca(
    string scalar path,
    string scalar m_eig,
    string scalar m_evr,
    string scalar m_cvr,
    string scalar m_load,
    string scalar m_fac,
    string scalar m_ar2
)
{
    string scalar js, ic, raw
    js = _factor_rs_read_json(path)

    st_local("_pca_n_assets",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_assets"))))
    st_local("_pca_n_periods",   _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_periods"))))
    st_local("_pca_k",           _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "k"))))
    st_local("_pca_total_r2",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "total_r2"))))
    st_local("_pca_sigma_sq_hat",_factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "sigma_sq_hat"))))
    st_local("_pca_dual_form",   _factor_rs_unquote(_factor_rs_get_field(js, "dual_form")))

    st_matrix(m_eig, _factor_rs_parse_vec(_factor_rs_get_field(js, "eigenvalues")))
    st_matrix(m_evr, _factor_rs_parse_vec(_factor_rs_get_field(js, "explained_variance_ratio")))
    st_matrix(m_cvr, _factor_rs_parse_vec(_factor_rs_get_field(js, "cumulative_variance_ratio")))

    ic = _factor_rs_get_field(js, "information_criteria")
    if (ic != "" & ic != "null") {
        st_local("_pca_has_ic",    "1")
        st_local("_pca_k_max",     _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(ic, "k_max"))))
        st_local("_pca_k_opt_ic1", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(ic, "k_opt_ic1"))))
        st_local("_pca_k_opt_ic2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(ic, "k_opt_ic2"))))
        st_local("_pca_k_opt_ic3", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(ic, "k_opt_ic3"))))
        st_local("_pca_k_opt_er",  _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(ic, "k_opt_er"))))
        st_local("_pca_k_opt_gr",  _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(ic, "k_opt_gr"))))
    }
    else {
        st_local("_pca_has_ic", "0")
    }

    raw = _factor_rs_get_field(js, "loadings")
    if (raw != "" & raw != "null") {
        st_matrix(m_load, _factor_rs_parse_mat(raw))
        st_local("_pca_has_load", "1")
    }
    else st_local("_pca_has_load", "0")

    raw = _factor_rs_get_field(js, "factors")
    if (raw != "" & raw != "null") {
        st_matrix(m_fac, _factor_rs_parse_mat(raw))
        st_local("_pca_has_fac", "1")
    }
    else st_local("_pca_has_fac", "0")

    raw = _factor_rs_get_field(js, "asset_r2")
    if (raw != "" & raw != "null") {
        st_matrix(m_ar2, _factor_rs_parse_vec(raw))
        st_local("_pca_has_ar2", "1")
    }
    else st_local("_pca_has_ar2", "0")
}

void _factor_rs_parse_ipca(
    string scalar path,
    string scalar m_fmeans,
    string scalar m_gb,
    string scalar m_ga,
    string scalar m_fcov,
    string scalar m_fac
)
{
    string scalar js, raw
    js = _factor_rs_read_json(path)

    st_local("_ipca_converged",        _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "converged"))))
    st_local("_ipca_iterations",       _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "iterations"))))
    st_local("_ipca_final_diff",       _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "final_diff"))))
    st_local("_ipca_total_r2",         _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "total_r2"))))
    st_local("_ipca_predictive_r2",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "predictive_r2"))))
    st_local("_ipca_managed_total_r2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "managed_total_r2"))))
    st_local("_ipca_managed_pred_r2",  _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "managed_predictive_r2"))))
    st_local("_ipca_init_obj",         _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "initial_objective"))))
    st_local("_ipca_final_obj",        _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "final_objective"))))

    st_matrix(m_fmeans, _factor_rs_parse_vec(_factor_rs_get_field(js, "factor_means")))

    raw = _factor_rs_get_field(js, "gamma_beta")
    if (raw != "" & raw != "null") {
        st_matrix(m_gb, _factor_rs_parse_mat(raw))
        st_local("_ipca_has_gb", "1")
    }
    else st_local("_ipca_has_gb", "0")

    raw = _factor_rs_get_field(js, "gamma_alpha")
    if (raw != "" & raw != "null") {
        st_matrix(m_ga, _factor_rs_parse_vec(raw))
        st_local("_ipca_has_ga", "1")
    }
    else st_local("_ipca_has_ga", "0")

    raw = _factor_rs_get_field(js, "factor_cov")
    if (raw != "" & raw != "null") {
        st_matrix(m_fcov, _factor_rs_parse_mat(raw))
        st_local("_ipca_has_fcov", "1")
    }
    else st_local("_ipca_has_fcov", "0")

    raw = _factor_rs_get_field(js, "factors")
    if (raw != "" & raw != "null") {
        st_matrix(m_fac, _factor_rs_parse_mat(raw))
        st_local("_ipca_has_fac", "1")
    }
    else st_local("_ipca_has_fac", "0")
}

void _factor_rs_parse_threepass(
    string scalar path,
    string scalar m_b,
    string scalar m_vhac,
    string scalar m_viid,
    string scalar m_lat,
    string scalar m_diag,
    string scalar m_eta
)
{
    string scalar js, zb, raw, eta_raw
    string colvector diags, raw_names, names_vec
    string matrix cstripe, rstripe
    real matrix D, Vhac, Viid, Eta
    real rowvector bvec, eta_row
    real scalar nd, i, has_eta

    js = _factor_rs_read_json(path)
    st_local("_gx_n_factors", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_factors"))))
    st_local("_gx_cs_r2",     _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "cross_sectional_r2"))))
    st_local("_gx_pca_r2",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "pca_total_r2"))))

    zb = _factor_rs_get_field(js, "zero_beta_rate")
    if (zb != "" & zb != "null") {
        st_local("_gx_has_zb", "1")
        st_local("_gx_zero_beta", _factor_rs_num_to_local(_factor_rs_parse_num(zb)))
    }
    else st_local("_gx_has_zb", "0")

    st_matrix(m_lat, _factor_rs_parse_vec(_factor_rs_get_field(js, "latent_risk_premia")))
    bvec = _factor_rs_parse_vec(_factor_rs_get_field(js, "risk_premia"))

    diags = _factor_rs_split_array(_factor_rs_get_field(js, "diagnostics"))
    nd = rows(diags)
    st_local("_gx_n_cand", strofreal(nd))

    raw_names = J(nd, 1, "")
    D = J(nd, 12, .)
    has_eta = 0
    Eta = J(0, 0, .)

    for (i = 1; i <= nd; i++) {
        raw_names[i] = _factor_rs_unquote(_factor_rs_get_field(diags[i], "name"))
        D[i, 1]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "risk_premium"))
        D[i, 2]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "std_error_iid"))
        D[i, 3]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "std_error_hac"))
        D[i, 4]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "t_stat_iid"))
        D[i, 5]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "t_stat_hac"))
        D[i, 6]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "p_value_iid"))
        D[i, 7]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "p_value_hac"))
        D[i, 8]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "r_squared"))
        D[i, 9]  = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "weak_f_stat"))
        D[i, 10] = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "weak_f_pvalue"))
        D[i, 11] = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "is_weak_warning"))
        D[i, 12] = _factor_rs_parse_num(_factor_rs_get_field(diags[i], "measurement_error_var"))

        eta_raw = _factor_rs_get_field(diags[i], "eta")
        if (eta_raw != "" & eta_raw != "null") {
            eta_row = _factor_rs_parse_vec(eta_raw)
            if (has_eta == 0) {
                Eta = J(nd, cols(eta_row), .)
                has_eta = 1
            }
            Eta[i, .] = eta_row
        }
    }

    names_vec = _factor_rs_unique_stripes(raw_names)
    cstripe = J(nd, 1, ""), names_vec
    st_matrix(m_b, bvec)
    st_matrixcolstripe(m_b, cstripe)
    st_local("_gx_names", invtokens(names_vec'))

    rstripe = J(12, 1, ""), (
        "risk_premium" \ "se_iid" \ "se_hac" \ "t_iid" \ "t_hac" \
        "p_iid" \ "p_hac" \ "r_squared" \ "weak_f" \ "weak_f_p" \
        "is_weak" \ "meas_err_var"
    )
    st_matrix(m_diag, D)
    st_matrixrowstripe(m_diag, cstripe)
    st_matrixcolstripe(m_diag, rstripe)

    raw = _factor_rs_get_field(js, "cov_hac")
    if (raw != "" & raw != "null") {
        Vhac = _factor_rs_parse_mat(raw)
        Vhac = 0.5 * (Vhac + Vhac')
        st_matrix(m_vhac, Vhac)
        st_matrixrowstripe(m_vhac, cstripe)
        st_matrixcolstripe(m_vhac, cstripe)
        st_local("_gx_has_vhac", "1")
    }
    else st_local("_gx_has_vhac", "0")

    raw = _factor_rs_get_field(js, "cov_iid")
    if (raw != "" & raw != "null") {
        Viid = _factor_rs_parse_mat(raw)
        Viid = 0.5 * (Viid + Viid')
        st_matrix(m_viid, Viid)
        st_matrixrowstripe(m_viid, cstripe)
        st_matrixcolstripe(m_viid, cstripe)
        st_local("_gx_has_viid", "1")
    }
    else st_local("_gx_has_viid", "0")

    if (has_eta) {
        st_matrix(m_eta, Eta)
        st_matrixrowstripe(m_eta, cstripe)
        st_local("_gx_has_eta", "1")
    }
    else st_local("_gx_has_eta", "0")
}

void _factor_rs_parse_hlz(string scalar path, string scalar m_tests)
{
    string scalar js, h, tests_raw
    string colvector rows_arr, raw_names, names_vec
    string matrix rstripe, cstripe
    real matrix T
    real scalar nt, i

    js = _factor_rs_read_json(path)
    st_local("_hlz_m_eff",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "m_effective"))))
    st_local("_hlz_alpha",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "alpha"))))
    st_local("_hlz_c_m",      _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "c_m"))))
    st_local("_hlz_rej_raw",  _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_rejected_raw"))))
    st_local("_hlz_rej_bonf", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_rejected_bonferroni"))))
    st_local("_hlz_rej_holm", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_rejected_holm"))))
    st_local("_hlz_rej_bh",   _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_rejected_bh"))))
    st_local("_hlz_rej_bhy",  _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "n_rejected_bhy"))))

    h = _factor_rs_get_field(js, "hurdles")
    st_local("_hlz_h_single",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "single_test_t_hurdle"))))
    st_local("_hlz_h_bonf_p",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "bonferroni_p_cutoff"))))
    st_local("_hlz_h_bonf",      _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "bonferroni_t_hurdle"))))
    st_local("_hlz_h_holm",      _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "holm_min_t_hurdle"))))
    st_local("_hlz_h_bh",        _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "bh_first_t_hurdle"))))
    st_local("_hlz_h_bhy_first", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "bhy_first_t_hurdle"))))
    st_local("_hlz_h_bhy_med",   _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "bhy_median_t_hurdle"))))
    st_local("_hlz_h_bhy_last",  _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "bhy_last_t_hurdle"))))
    st_local("_hlz_h_bhy_emp",   _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(h, "empirical_bhy_t_hurdle"))))

    tests_raw = _factor_rs_get_field(js, "tests")
    if (tests_raw != "" & tests_raw != "null") {
        rows_arr = _factor_rs_split_array(tests_raw)
        nt = rows(rows_arr)
        if (nt > 0) {
            T = J(nt, 11, .)
            raw_names = J(nt, 1, "")
            for (i = 1; i <= nt; i++) {
                raw_names[i] = _factor_rs_unquote(_factor_rs_get_field(rows_arr[i], "name"))
                T[i, 1]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "rank"))
                T[i, 2]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "t_stat"))
                T[i, 3]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "raw_p_value"))
                T[i, 4]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "p_bonferroni"))
                T[i, 5]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "p_holm"))
                T[i, 6]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "p_bh"))
                T[i, 7]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "p_bhy"))
                T[i, 8]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "reject_bonferroni"))
                T[i, 9]  = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "reject_holm"))
                T[i, 10] = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "reject_bh"))
                T[i, 11] = _factor_rs_parse_num(_factor_rs_get_field(rows_arr[i], "reject_bhy"))
            }
            names_vec = _factor_rs_unique_stripes(raw_names)
            rstripe = J(nt, 1, ""), names_vec
            cstripe = J(11, 1, ""), (
                "rank" \ "t_stat" \ "p_raw" \ "p_bonf" \ "p_holm" \ "p_bh" \
                "p_bhy" \ "rej_bonf" \ "rej_holm" \ "rej_bh" \ "rej_bhy"
            )
            st_matrix(m_tests, T)
            st_matrixrowstripe(m_tests, rstripe)
            st_matrixcolstripe(m_tests, cstripe)
            st_local("_hlz_has_tests", "1")
        }
        else st_local("_hlz_has_tests", "0")
    }
    else st_local("_hlz_has_tests", "0")
}

void _factor_rs_parse_sharpe(
    string scalar path,
    string scalar m_alpha,
    string scalar m_se,
    string scalar m_t,
    string scalar m_beta
)
{
    string scalar js, raw
    real scalar k1, k2, t_obs, df1, df2

    js = _factor_rs_read_json(path)
    k1    = _factor_rs_parse_num(_factor_rs_get_field(js, "k1"))
    k2    = _factor_rs_parse_num(_factor_rs_get_field(js, "k2"))
    t_obs = _factor_rs_parse_num(_factor_rs_get_field(js, "t_obs"))
    df1   = _factor_rs_parse_num(_factor_rs_get_field(js, "df1"))
    df2   = _factor_rs_parse_num(_factor_rs_get_field(js, "df2"))
    if (missing(df1)) df1 = k2
    if (missing(df2)) df2 = t_obs - k1 - k2

    st_local("_sh_k1",        _factor_rs_num_to_local(k1))
    st_local("_sh_k2",        _factor_rs_num_to_local(k2))
    st_local("_sh_t_obs",     _factor_rs_num_to_local(t_obs))
    st_local("_sh_df1",       _factor_rs_num_to_local(df1))
    st_local("_sh_df2",       _factor_rs_num_to_local(df2))
    st_local("_sh_sh2_bench", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "sh2_benchmark"))))
    st_local("_sh_sh2_comb",  _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "sh2_combined"))))
    st_local("_sh_delta_sh2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "delta_sh2"))))
    st_local("_sh_grs_f",     _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "grs_f_stat"))))
    st_local("_sh_p_val",     _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "p_value"))))
    st_local("_sh_wald_chi2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "wald_chi2_stat"))))
    st_local("_sh_wald_p",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "wald_chi2_pvalue"))))

    raw = _factor_rs_get_field(js, "alphas")
    if (raw != "" & raw != "null") {
        st_matrix(m_alpha, _factor_rs_parse_vec(raw))
        st_matrix(m_se,    _factor_rs_parse_vec(_factor_rs_get_field(js, "alpha_se_ols")))
        st_matrix(m_t,     _factor_rs_parse_vec(_factor_rs_get_field(js, "alpha_t_ols")))
        st_matrix(m_beta,  _factor_rs_parse_mat(_factor_rs_get_field(js, "betas")))
        st_local("_sh_has_full", "1")
    }
    else st_local("_sh_has_full", "0")
}

void _factor_rs_parse_estimate(string scalar path)
{
    string scalar js, est, sub, span
    js = _factor_rs_read_json(path)
    st_local("_est_mode",       _factor_rs_unquote(_factor_rs_get_field(js, "mode")))
    st_local("_est_elapsed_ms", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "elapsed_ms"))))
    st_local("_est_threads",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "threads"))))

    est = _factor_rs_get_field(js, "estimates")

    sub = _factor_rs_get_field(est, "pca")
    if (sub != "" & sub != "null") {
        st_local("_est_has_pca", "1")
        st_local("_est_pca_r2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(sub, "total_r2"))))
    }
    else st_local("_est_has_pca", "0")

    sub = _factor_rs_get_field(est, "ipca_restricted")
    if (sub != "" & sub != "null") {
        st_local("_est_has_ipca", "1")
        st_local("_est_ipca_res_r2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(sub, "total_r2"))))
        sub = _factor_rs_get_field(est, "ipca_unrestricted")
        st_local("_est_ipca_unres_r2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(sub, "total_r2"))))
    }
    else st_local("_est_has_ipca", "0")

    sub = _factor_rs_get_field(est, "three_pass")
    if (sub != "" & sub != "null") {
        st_local("_est_has_gx", "1")
        st_local("_est_gx_r2", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(sub, "cross_sectional_r2"))))
    }
    else st_local("_est_has_gx", "0")

    sub = _factor_rs_get_field(est, "hlz")
    if (sub == "" | sub == "null") sub = _factor_rs_get_field(est, "hlz_asset_means")
    if (sub != "" & sub != "null") {
        st_local("_est_has_hlz", "1")
        st_local("_est_hlz_bhy", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(sub, "n_rejected_bhy"))))
    }
    else st_local("_est_has_hlz", "0")

    sub = _factor_rs_get_field(est, "sharpe")
    if (sub != "" & sub != "null") {
        span = _factor_rs_get_field(sub, "spanning_test")
        if (span != "" & span != "null") {
            st_local("_est_has_sh", "1")
            st_local("_est_grs_f", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(span, "grs_f_stat"))))
            st_local("_est_grs_p", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(span, "p_value"))))
        }
        else st_local("_est_has_sh", "0")
    }
    else st_local("_est_has_sh", "0")
}

void _factor_rs_parse_info(string scalar path)
{
    string scalar js
    js = _factor_rs_read_json(path)
    st_local("_info_version", _factor_rs_unquote(_factor_rs_get_field(js, "version")))
    st_local("_info_deps",    _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "external_dependencies"))))
    st_local("_info_threads", _factor_rs_num_to_local(_factor_rs_parse_num(_factor_rs_get_field(js, "available_threads"))))
}

end
