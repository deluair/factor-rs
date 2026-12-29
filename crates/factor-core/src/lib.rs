//! # `factor-core` — Empirical Asset Pricing in Pure Base Rust
//!
//! Zero-dependency (`std` only) empirical asset pricing library implementing:
//!
//! 1. **Connor & Korajczyk (1986, JFE)** Asymptotic PCA via Cyclic Jacobi and
//!    Thick-Restart Symmetric Lanczos, plus **Bai & Ng (2002)** and
//!    **Ahn & Horenstein (2013)** factor-count criteria ([`pca`]).
//! 2. **Kelly, Pruitt & Su (2019, JFE)** Instrumented PCA (IPCA) via
//!    managed-portfolio Alternating Least Squares and wild residual bootstrap
//!    inference ([`ipca`]).
//! 3. **Giglio & Xiu (2021, JPE)** 3-Pass omitted-factor-robust risk premia
//!    estimator with i.i.d. and Newey-West HAC influence-function variance and
//!    weak-factor diagnostics ([`giglio_xiu`]).
//! 4. **Harvey, Liu & Zhu (2016, RFS)** Factor-zoo multiple testing
//!    (Bonferroni, Holm, BH, BHY), implied $t$-hurdles, and haircut Sharpe
//!    ratios ([`multiple_testing`]).
//! 5. **Barillas & Shanken (2017, RFS)** Squared Sharpe alpha spanning test,
//!    **Gibbons, Ross & Shanken (1989)** exact $F$-test, and
//!    **Barillas-Kan-Robotti-Shanken (2020)** non-nested model comparisons
//!    ([`sharpe`]).
//!
//! ## Safety and Numerical Guarantees
//!
//! - `#![forbid(unsafe_code)]`
//! - Zero external crates in `[dependencies]`
//! - Zero `unwrap()` / `expect()` calls in library code; all fallible routines
//!   return [`error::Result<T>`].
//! - Full mathematical derivations and parity contracts live in `docs/MATH_SPEC.md`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod error;
pub mod giglio_xiu;
pub mod io;
pub mod ipca;
pub mod linalg;
pub mod multiple_testing;
pub mod panel;
pub mod pca;
pub mod rng;
pub mod sharpe;
pub mod stats;

pub use error::{FactorError, Result};
pub use giglio_xiu::{
    giglio_xiu_three_pass, three_pass_sensitivity_grid, CandidateFactorDiagnostics,
    ThreePassConfig, ThreePassGridPoint, ThreePassResult,
};
pub use ipca::{
    bootstrap_ipca_inference, build_managed_portfolios, fit_ipca, fit_ipca_managed,
    test_ipca_alpha, test_ipca_characteristic, CharacteristicTransform, IpcaAlphaTestResult,
    IpcaBootstrapConfig, IpcaBootstrapInference, IpcaCharacteristicTestResult, IpcaConfig,
    IpcaResult, ManagedPortfolios, WildBootstrapDist,
};
pub use linalg::{
    available_parallelism_count, bfgs_minimize, cholesky_inverse, cholesky_log_det,
    current_num_threads, matrix_inverse, ridge_solve, set_num_threads, with_num_threads,
    BfgsConfig, BfgsResult, CsrMatrix, EigenConfig, EigenDecomposition, EigenSolverMethod, Matrix,
};
pub use multiple_testing::{
    adjust_p_values, compute_t_hurdles, evaluate_factor_zoo, harmonic_number, hlz_haircut_sharpe,
    romano_wolf_stepdown_fwer, AdjustedFactorTest, FactorHypothesis, HaircutSharpeResult,
    HurdleThresholds, MultipleTestingConfig, MultipleTestingMethod, MultipleTestingResult,
    RomanoWolfStepdownResult, TestDistribution,
};
pub use panel::{
    simulate_benchmark_panel, simulate_factor_zoo, BenchmarkDgpConfig, EquityPanel,
    FactorZooDgpConfig, SimulatedFactorZoo, SimulatedPanel,
};
pub use pca::{
    asymptotic_pca, connor_korajczyk_pairwise_gram, pca_factor_premia_inference,
    select_factor_count, DemeanMode, InformationCriteria, PcaConfig, PcaDualForm,
    PcaFactorPremiaSummary, PcaNormalization, PcaResult,
};
pub use rng::{Rng, SplitMix64};
pub use sharpe::{
    barillas_shanken_hac_spanning_test, barillas_shanken_non_nested_test,
    barillas_shanken_spanning_test, squared_sharpe, HacSpanningTestResult,
    NonNestedComparisonResult, SharpeTestConfig, SpanningTestResult, SquaredSharpeEstimate,
};
pub use stats::{HacConfig, HacKernel};
