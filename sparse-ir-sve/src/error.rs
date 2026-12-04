//! Error type of the public API
//!
//! The public functions of this crate that return a `Result` use [`Error`]
//! as the error type. Each variant carries the values that caused it, so
//! that its message locates the problem. The `sparse-ir` crates convert it
//! into their own error type variant by variant.

/// Which array of an operation has the wrong shape, in
/// [`Error::ShapeMismatch`]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayRole {
    /// An array that the operation reads, e.g. the coefficients of an
    /// evaluation or a given sampling matrix
    Input,
    /// The array that the operation writes to, e.g. `out` of `evaluate_nd_to`
    Output,
}

impl std::fmt::Display for ArrayRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ArrayRole::Input => "input",
            ArrayRole::Output => "output",
        })
    }
}

/// Error returned by the fallible public functions of this crate
///
/// More variants may be added without a major version bump.
///
/// Errors compare equal when all their fields do. An error that holds a NaN
/// value is therefore not equal to itself; match on the variant instead.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A parameter is outside its valid range.
    #[error("invalid {name} = {value}: {reason}")]
    InvalidParameter {
        /// Name of the parameter, as in the documentation of the function
        name: &'static str,
        /// The rejected value, formatted for the message
        value: String,
        /// The condition that the value violates, e.g. "must be in (0, 1)"
        reason: String,
    },
    /// A point lies outside the domain of a function, e.g. x outside the
    /// knots of a polynomial. NaN lies outside every domain.
    #[error("{name} = {value:?} is outside the domain [{:?}, {:?}]", .domain.0, .domain.1)]
    OutOfDomain {
        /// Name of the argument, as in the documentation of the function
        name: &'static str,
        /// The rejected point
        value: f64,
        /// The closed interval `(lower, upper)` of valid points
        domain: (f64, f64),
    },
    /// An input that must not be empty is empty.
    #[error("{name} must not be empty")]
    EmptyInput {
        /// Name of the input, as in the documentation of the function
        name: &'static str,
    },
    /// An input contains NaN or an infinity.
    #[error("{name} has the non-finite entry {value} at index {index:?}")]
    NonFiniteInput {
        /// Name of the input, as in the documentation of the function
        name: &'static str,
        /// Index of the first non-finite entry (`[row, column]` for a matrix)
        index: Vec<usize>,
        /// That entry, converted to `f64`
        value: f64,
    },
    /// An array has the wrong shape. For a slice, the shapes have one entry,
    /// its length.
    #[error("{which} has the shape {actual:?}, expected {expected:?}")]
    ShapeMismatch {
        /// Which array: an input, or the output
        which: ArrayRole,
        /// The shape the operation needs
        expected: Vec<usize>,
        /// The shape of the array
        actual: Vec<usize>,
    },
    /// The operation is not defined for this input, e.g. the even/odd SVE of
    /// a kernel that is not centrosymmetric.
    #[error("not supported: {what}")]
    NotSupported {
        /// What is not supported, and why
        what: String,
    },
    /// A matrix decomposition failed, e.g. the SVD iteration did not converge.
    #[error("decomposition failed: {reason}")]
    DecompositionFailed {
        /// What failed, with the values involved
        reason: String,
    },
}

/// Category of an [`Error`]: what the caller can do about it
///
/// More categories may be added without a major version bump.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument is invalid: a parameter outside its range, a point
    /// outside the domain, an empty input or a non-finite entry
    InvalidArgument,
    /// The operation is not defined for this input
    NotSupported,
    /// A failure that invalid input does not explain, e.g. an SVD iteration
    /// that did not converge
    Internal,
}

impl Error {
    /// Category of the error
    pub fn kind(&self) -> ErrorKind {
        match self {
            Error::InvalidParameter { .. }
            | Error::OutOfDomain { .. }
            | Error::EmptyInput { .. }
            | Error::NonFiniteInput { .. }
            | Error::ShapeMismatch { .. } => ErrorKind::InvalidArgument,
            Error::NotSupported { .. } => ErrorKind::NotSupported,
            Error::DecompositionFailed { .. } => ErrorKind::Internal,
        }
    }
}

/// Result type of the fallible public functions of this crate
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every variant has its category
    #[test]
    fn test_kind_of_each_variant() {
        let cases = [
            (
                Error::InvalidParameter {
                    name: "epsilon",
                    value: "2.0".to_string(),
                    reason: "must be in (0, 1)".to_string(),
                },
                ErrorKind::InvalidArgument,
            ),
            (
                Error::OutOfDomain {
                    name: "x",
                    value: 2.0,
                    domain: (-1.0, 1.0),
                },
                ErrorKind::InvalidArgument,
            ),
            (Error::EmptyInput { name: "s" }, ErrorKind::InvalidArgument),
            (
                Error::NonFiniteInput {
                    name: "matrix",
                    index: vec![0, 1],
                    value: f64::NAN,
                },
                ErrorKind::InvalidArgument,
            ),
            (
                Error::NotSupported {
                    what: "parity".to_string(),
                },
                ErrorKind::NotSupported,
            ),
            (
                Error::DecompositionFailed {
                    reason: "SVD".to_string(),
                },
                ErrorKind::Internal,
            ),
        ];
        for (error, kind) in cases {
            assert_eq!(error.kind(), kind, "{error}");
        }
    }
}
