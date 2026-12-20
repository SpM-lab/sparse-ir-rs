//! Items the other `sparse-gf` crates build on, outside the semver
//! guarantees of this crate
//!
//! These are the machinery of the SVE (its strategies, the discretized
//! kernel matrices, the truncated SVD), the FPU guard and the thread pool.
//! Any release may change or remove them; a program that only computes
//! SVEs does not need them. `sparse-gf-ir-basis` and `sparse-gf` re-export
//! some of them under their own paths (`sparse_gf::tsvd`,
//! `sparse_gf::sve::compute_sve_dense`, ...), where they follow the semver
//! of those crates; the crates of the workspace require each other at the
//! same exact version, so such a change reaches them in a release of their
//! own.

/// The strategies [`compute_sve`](crate::compute_sve) decomposes a kernel
/// with, and the dense reference path
pub mod sve {
    pub use crate::sve::compute::compute_sve_dense;
    pub use crate::sve::strategy::{
        CentrosymmSVE, KernelBlock, NonCentrosymmSVE, SVEStrategy, SamplingSVE,
    };
    pub use crate::sve::utils::{half_domain_segments, mirror_segments_to_full_domain};
}

/// Kernel matrices on the Gauss points of the SVE
pub mod kernelmatrix {
    pub use crate::kernelmatrix::*;
}

/// Truncated SVD in `f64` and double-double, by nalgebra
pub mod tsvd {
    pub use crate::tsvd::*;
}

/// FPU state checking for Intel Fortran compatibility
pub mod fpu_check {
    pub use crate::fpu_check::*;
}

/// Parallel execution on a caller-supplied `threadteam::Exec`
pub mod parallel {
    pub use crate::parallel::*;
}

pub use crate::checks::*;
