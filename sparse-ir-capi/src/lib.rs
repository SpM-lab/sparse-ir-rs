//! C API for SparseIR Rust implementation
//!
//! This crate provides a C-compatible interface to the SparseIR library,
//! enabling usage from languages like Julia, Python, Fortran, and C++.

#[macro_use]
mod macros;

mod basis;
/// cbindgen:ignore
#[cfg(feature = "bundled-libm")]
mod bundled_libm;
mod cpu;
mod dlr;
mod ffi;
mod funcs;
mod gemm;
mod kernel;
mod minipole;
mod sampling;
mod status;
mod sve;
mod threadpool;
mod types;
mod utils;

pub use basis::*;
pub use cpu::*;
pub use dlr::*;
pub use funcs::*;
pub use gemm::*;
pub use kernel::*;
pub use minipole::*;
pub use sampling::*;
pub use sve::*;
pub use threadpool::*;
pub use types::*;
pub use utils::*;

/// `catch_unwind` of the body of a C API call.
///
/// The default entry points of `sparse-ir` (the SVE, basis construction,
/// Matsubara evaluations, and the SVDs/eigendecompositions of the fitters and
/// MiniPole via tenferro 0.13's `CpuEngine::serial()`) all run sequentially on
/// the calling thread (`threadteam::Exec::serial()`) without starting any
/// thread pool, avoiding fork-after-pool deadlocks with Python
/// `multiprocessing` and oversubscription inside OpenMP regions (#344).
#[doc(hidden)] // public only for the expansion of `impl_opaque_type_common`
pub fn ffi_call<R>(f: impl FnOnce() -> R + std::panic::UnwindSafe) -> std::thread::Result<R> {
    std::panic::catch_unwind(f)
}

/// Complex number type for C API (compatible with C's double complex)
///
/// This type is compatible with C99's `double complex` and C++'s `std::complex<double>`.
/// Layout: `{double re; double im;}` with standard alignment.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

/// Error codes for C API (compatible with libsparseir)
pub type StatusCode = libc::c_int;

// Status codes matching libsparseir
pub const SPIR_COMPUTATION_SUCCESS: StatusCode = 0;
pub const SPIR_GET_IMPL_FAILED: StatusCode = -1;
pub const SPIR_INVALID_DIMENSION: StatusCode = -2;
pub const SPIR_INPUT_DIMENSION_MISMATCH: StatusCode = -3;
pub const SPIR_OUTPUT_DIMENSION_MISMATCH: StatusCode = -4;
pub const SPIR_NOT_SUPPORTED: StatusCode = -5;
pub const SPIR_INVALID_ARGUMENT: StatusCode = -6;
pub const SPIR_INTERNAL_ERROR: StatusCode = -7;

// Order type constants (matching libsparseir)
pub const SPIR_ORDER_ROW_MAJOR: libc::c_int = 0;
pub const SPIR_ORDER_COLUMN_MAJOR: libc::c_int = 1;

// Statistics type constants (matching libsparseir)
pub const SPIR_STATISTICS_BOSONIC: libc::c_int = 0;
pub const SPIR_STATISTICS_FERMIONIC: libc::c_int = 1;

// Twork type constants (matching libsparseir)
pub const SPIR_TWORK_FLOAT64: libc::c_int = 0;
pub const SPIR_TWORK_FLOAT64X2: libc::c_int = 1;
pub const SPIR_TWORK_AUTO: libc::c_int = -1;

// SVD strategy constants (matching libsparseir)
// Note: Currently not used in Rust implementation, but included for API compatibility

#[cfg(test)]
mod tests {
    /// A C API call using a default `sparse-ir` entry point (`compute_sve`)
    /// runs strictly on the calling thread without dispatching to any thread
    /// pool.
    #[test]
    fn ffi_call_is_sequential() {
        use sparse_ir::{
            AbstractKernel, CustomNumeric, LogisticKernel, LogisticSVEHints, ReducedKernel,
            SVEKernel, SymmetryType, TworkType, compute_sve,
        };
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Clone)]
        struct TrackingKernel {
            inner: LogisticKernel,
            caller: std::thread::ThreadId,
            calls: Arc<AtomicUsize>,
            off_caller: Arc<AtomicBool>,
        }

        impl TrackingKernel {
            fn record_thread(&self) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                if std::thread::current().id() != self.caller {
                    self.off_caller.store(true, Ordering::Relaxed);
                }
            }
        }

        impl AbstractKernel for TrackingKernel {
            fn compute<T: CustomNumeric + Copy + std::fmt::Debug>(&self, x: T, y: T) -> T {
                self.record_thread();
                self.inner.compute(x, y)
            }
        }

        impl ReducedKernel for TrackingKernel {
            fn compute_reduced<T: CustomNumeric + Copy + std::fmt::Debug>(
                &self,
                x: T,
                y: T,
                symmetry: SymmetryType,
            ) -> T {
                self.record_thread();
                self.inner.compute_reduced(x, y, symmetry)
            }
        }

        impl SVEKernel for TrackingKernel {
            type SVEHintsType<T>
                = LogisticSVEHints<T>
            where
                T: Copy + std::fmt::Debug + Send + Sync + CustomNumeric + 'static;

            fn xmax(&self) -> f64 {
                self.inner.xmax()
            }

            fn ymax(&self) -> f64 {
                self.inner.ymax()
            }

            fn sve_hints<T>(&self, epsilon: f64) -> Self::SVEHintsType<T>
            where
                T: Copy + std::fmt::Debug + Send + Sync + CustomNumeric + 'static,
            {
                self.inner.sve_hints::<T>(epsilon)
            }
        }

        let caller = std::thread::current().id();
        let calls = Arc::new(AtomicUsize::new(0));
        let off_caller = Arc::new(AtomicBool::new(false));
        let kernel = TrackingKernel {
            inner: LogisticKernel::new(10.0).unwrap(),
            caller,
            calls: Arc::clone(&calls),
            off_caller: Arc::clone(&off_caller),
        };

        let sve = super::ffi_call(|| compute_sve(kernel, Some(1e-10), None, None, TworkType::Auto))
            .unwrap()
            .unwrap();

        assert!(!sve.s().is_empty());
        assert!(calls.load(Ordering::Relaxed) > 0);
        assert!(
            !off_caller.load(Ordering::Relaxed),
            "default compute_sve inside ffi_call ran outside the calling thread"
        );
    }
}
