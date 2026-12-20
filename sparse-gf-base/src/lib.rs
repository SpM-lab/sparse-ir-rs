//! # sparse-gf-base
//!
//! Shared foundation of the `sparse-gf` crates: the column-major dense
//! containers [`Mat`], [`Mat3`] and [`mat!`], the [`checks`] parameter checks,
//! the base [`Error`] and [`ErrorKind`], the [`fpu_check`] guard and the
//! [`parallel`] execution helpers on a caller-supplied [`threadteam::Exec`].

pub mod checks;
pub mod error;
pub mod fpu_check;
pub mod matrix;
pub mod parallel;

pub use error::{ArrayRole, Error, ErrorKind, Result};
pub use matrix::{Mat, Mat3};
pub use threadteam;
