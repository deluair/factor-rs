//! Error types and `Result` alias for `factor-core`.
//!
//! All library entrypoints return [`Result<T>`] and never panic via `unwrap()`
//! or `expect()`.

use std::fmt;

/// Convenience result alias using [`FactorError`].
pub type Result<T> = std::result::Result<T, FactorError>;

/// Unified error type returned by every numerical, statistical, and I/O
/// routine in `factor-core`.
#[derive(Debug, Clone, PartialEq)]
pub enum FactorError {
    /// Incompatible matrix, vector, or panel dimensions.
    DimensionMismatch {
        /// Routine or operation where the mismatch occurred.
        context: String,
        /// Human-readable description of expected shape.
        expected: String,
        /// Human-readable description of actual shape.
        actual: String,
    },
    /// Invalid configuration or mathematical parameter value.
    InvalidParameter {
        /// Name of the offending parameter.
        name: String,
        /// String representation of the supplied value.
        value: String,
        /// Explanation of the valid domain.
        reason: String,
    },
    /// Sample size or degrees of freedom too small for the requested estimator.
    InsufficientObservations {
        /// Minimum required number of observations.
        required: usize,
        /// Actual number of observations supplied.
        actual: usize,
        /// Estimator or statistical test context.
        context: String,
    },
    /// Matrix is singular or numerically rank-deficient during factorization.
    SingularMatrix {
        /// Routine where singularity was detected.
        context: String,
        /// Magnitude of the near-zero pivot or singular value.
        pivot: f64,
    },
    /// Symmetric matrix failed positive-definiteness check (e.g., Cholesky).
    NotPositiveDefinite {
        /// Routine where non-positive-definiteness occurred.
        context: String,
        /// Non-positive diagonal pivot encountered.
        pivot: f64,
    },
    /// Input or intermediate tensor contained `NaN` or `±Inf`.
    NonFiniteValue {
        /// Routine or data field where the non-finite value was detected.
        context: String,
        /// Row index (or 0 for 1D slices).
        row: usize,
        /// Column or flat element index.
        col: usize,
        /// The offending non-finite `f64` value.
        value: f64,
    },
    /// Iterative algorithm failed to satisfy its convergence tolerance within `max_iter`.
    ConvergenceFailure {
        /// Name of the iterative algorithm (e.g., `"IPCA ALS"`, `"Cyclic Jacobi"`).
        algorithm: String,
        /// Maximum iterations permitted.
        max_iter: usize,
        /// Final residual or step norm achieved.
        residual: f64,
        /// Target convergence tolerance.
        tolerance: f64,
    },
    /// General numerical instability (e.g., zero variance, division by zero).
    NumericalInstability {
        /// Routine where instability occurred.
        context: String,
        /// Diagnostic description.
        detail: String,
    },
    /// Filesystem or stream I/O failure.
    IoError(String),
    /// CSV or JSON parsing failure.
    ParseError {
        /// 1-indexed line number where parsing failed (0 if unknown).
        line: usize,
        /// 1-indexed column or field number (0 if unknown).
        column: usize,
        /// Diagnostic error detail.
        detail: String,
    },
}

impl FactorError {
    /// Construct a [`FactorError::DimensionMismatch`].
    pub fn dimension_mismatch(
        context: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
    ) -> Self {
        Self::DimensionMismatch {
            context: context.into(),
            expected: expected.into(),
            actual: actual.into(),
        }
    }

    /// Construct a [`FactorError::InvalidParameter`].
    pub fn invalid_parameter(
        name: impl Into<String>,
        value: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self::InvalidParameter {
            name: name.into(),
            value: value.into(),
            reason: reason.into(),
        }
    }

    /// Construct a [`FactorError::InsufficientObservations`].
    pub fn insufficient_observations(
        required: usize,
        actual: usize,
        context: impl Into<String>,
    ) -> Self {
        Self::InsufficientObservations {
            required,
            actual,
            context: context.into(),
        }
    }

    /// Construct a [`FactorError::SingularMatrix`].
    pub fn singular_matrix(context: impl Into<String>, pivot: f64) -> Self {
        Self::SingularMatrix {
            context: context.into(),
            pivot,
        }
    }

    /// Construct a [`FactorError::NotPositiveDefinite`].
    pub fn not_positive_definite(context: impl Into<String>, pivot: f64) -> Self {
        Self::NotPositiveDefinite {
            context: context.into(),
            pivot,
        }
    }

    /// Construct a [`FactorError::NonFiniteValue`].
    pub fn non_finite(context: impl Into<String>, row: usize, col: usize, value: f64) -> Self {
        Self::NonFiniteValue {
            context: context.into(),
            row,
            col,
            value,
        }
    }

    /// Construct a [`FactorError::NumericalInstability`].
    pub fn numerical_instability(context: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::NumericalInstability {
            context: context.into(),
            detail: detail.into(),
        }
    }

    /// Construct a [`FactorError::ParseError`].
    pub fn parse_error(line: usize, column: usize, detail: impl Into<String>) -> Self {
        Self::ParseError {
            line,
            column,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for FactorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidParameter {
                name,
                value,
                reason,
            } => write!(f, "invalid parameter '{name}' = {value}: {reason}"),
            Self::InsufficientObservations {
                required,
                actual,
                context,
            } => write!(
                f,
                "insufficient observations in {context}: required at least {required}, got {actual}"
            ),
            Self::SingularMatrix { context, pivot } => {
                write!(f, "singular matrix in {context} (pivot = {pivot:.3e})")
            }
            Self::NotPositiveDefinite { context, pivot } => write!(
                f,
                "matrix is not positive definite in {context} (pivot = {pivot:.3e})"
            ),
            Self::NonFiniteValue {
                context,
                row,
                col,
                value,
            } => write!(
                f,
                "non-finite value ({value}) in {context} at ({row}, {col})"
            ),
            Self::ConvergenceFailure {
                algorithm,
                max_iter,
                residual,
                tolerance,
            } => write!(
                f,
                "{algorithm} failed to converge within {max_iter} iterations (residual = {residual:.3e}, tol = {tolerance:.3e})"
            ),
            Self::NumericalInstability { context, detail } => {
                write!(f, "numerical instability in {context}: {detail}")
            }
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
            Self::ParseError {
                line,
                column,
                detail,
            } => write!(f, "parse error at line {line}, col {column}: {detail}"),
        }
    }
}

impl std::error::Error for FactorError {}

impl From<std::io::Error> for FactorError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
