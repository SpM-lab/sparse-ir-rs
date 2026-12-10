//! Basis API
//!
//! Functions for creating and manipulating finite temperature basis objects.

use std::sync::Arc;

use sparse_ir::basis::FiniteTempBasis;
use sparse_ir::threadteam::Exec;

use crate::ffi::{Out, new_handle, obj, status_call, write_slice};
use crate::status::status_from;
use crate::threadpool::spir_threadpool;
use crate::types::{
    BasisType, DlrOf, KernelType, spir_basis, spir_funcs, spir_kernel, spir_sve_result,
};
use crate::{
    SPIR_INVALID_ARGUMENT, SPIR_NOT_SUPPORTED, SPIR_STATISTICS_BOSONIC, SPIR_STATISTICS_FERMIONIC,
    StatusCode,
};

/// `SPIR_INVALID_ARGUMENT` unless `value` is positive and finite
fn check_positive_finite(value: f64) -> Result<(), StatusCode> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(SPIR_INVALID_ARGUMENT)
    }
}

/// `SPIR_INVALID_ARGUMENT` unless `statistics` is bosonic or fermionic
fn check_statistics(statistics: libc::c_int) -> Result<(), StatusCode> {
    if statistics == SPIR_STATISTICS_BOSONIC || statistics == SPIR_STATISTICS_FERMIONIC {
        Ok(())
    } else {
        Err(SPIR_INVALID_ARGUMENT)
    }
}

/// Tolerance of the consistency check between a kernel parameter `lambda`
/// and `beta * omega_max`.
///
/// Both values are `f64` roundings of an `O(lambda)` quantity, so the
/// tolerance must grow with the magnitude: a fixed `1e-10` is below one ULP
/// of a value above about `8.6e5` and rejects values that agree to roundoff.
/// The tolerance is a relative `1e-10` with an absolute floor of `1e-10` for
/// small `lambda`.
fn lambda_tolerance(lambda: f64, expected_lambda: f64) -> f64 {
    let scale = lambda.abs().max(expected_lambda.abs()).max(1.0);
    1e-10 * scale
}

/// Whether a kernel parameter `lambda` agrees with `beta * omega_max` within
/// [`lambda_tolerance`]. Non-finite values never agree.
fn lambda_matches(lambda: f64, expected_lambda: f64) -> bool {
    if !lambda.is_finite() || !expected_lambda.is_finite() {
        return false;
    }
    (lambda - expected_lambda).abs() <= lambda_tolerance(lambda, expected_lambda)
}

/// Manual release function (replaces macro-generated one)
///
/// # Safety
/// `basis` must be NULL or an owned `spir_basis` handle not yet released and
/// not used after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_release(basis: *mut spir_basis) {
    if !basis.is_null() {
        // SAFETY: a non-null `basis` is a handle boxed by this library and
        // released at most once by the caller; dropping it frees the inner
        // BasisType.
        drop(unsafe { Box::from_raw(basis) });
    }
}

/// Manual clone function (replaces macro-generated one)
///
/// # Safety
/// `src` must be NULL or a live `spir_basis` handle. The returned handle must
/// be freed with `spir_basis_release()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_clone(src: *const spir_basis) -> *mut spir_basis {
    let result = crate::ffi_call(|| {
        // SAFETY: `src` is null or, by the C contract, an aligned live basis
        // handle.
        let src = unsafe { obj(src) }.ok()?;
        Some(Box::into_raw(Box::new(src.clone())))
    });
    result.ok().flatten().unwrap_or(std::ptr::null_mut())
}

/// Check if the basis pointer is non-null.
///
/// Note: This only performs a null check. It cannot detect dangling
/// pointers; dereferencing an arbitrary non-null pointer would be
/// undefined behaviour that `catch_unwind` cannot reliably catch.
///
/// # Returns
/// 1 if the pointer is non-null, 0 otherwise
///
/// # Safety
/// Only inspects `obj` for null; does not dereference it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_is_assigned(obj: *const spir_basis) -> i32 {
    if obj.is_null() { 0 } else { 1 }
}

/// Shared implementation of `spir_basis_new` and `spir_basis_new_threadpool`.
#[allow(clippy::too_many_arguments)]
fn basis_new_with_exec(
    statistics: libc::c_int,
    beta: f64,
    omega_max: f64,
    epsilon: f64,
    k: *const spir_kernel,
    sve: *const spir_sve_result,
    max_size: libc::c_int,
    exec: Exec<'_>,
) -> Result<spir_basis, StatusCode> {
    // SAFETY: `k` and `sve` are each null or, by the C contract,
    // aligned live handles.
    let (kernel, sve) = unsafe {
        let kernel = obj(k)?;
        let sve = if sve.is_null() { None } else { Some(obj(sve)?) };
        (kernel, sve)
    };

    check_positive_finite(beta)?;
    check_positive_finite(omega_max)?;
    check_positive_finite(epsilon)?;
    check_statistics(statistics)?;

    // Check that kernel's lambda matches beta * omega_max. The tolerance
    // is scale-aware: above Lambda ~ 1e6 one ULP already exceeds 1e-10.
    let expected_lambda = beta * omega_max;
    if !lambda_matches(kernel.lambda(), expected_lambda) {
        return Err(SPIR_INVALID_ARGUMENT);
    }

    let max_size_opt = (max_size >= 0).then_some(max_size as usize);

    // Dispatch based on kernel type and statistics
    match (kernel.inner(), statistics) {
        (KernelType::Logistic(logistic), SPIR_STATISTICS_FERMIONIC) => {
            let basis = match sve {
                Some(sve) => FiniteTempBasis::from_sve_result(
                    **logistic,
                    beta,
                    sve.inner().as_ref().clone(),
                    Some(epsilon),
                    max_size_opt,
                ),
                None => FiniteTempBasis::new_with_exec(
                    **logistic,
                    beta,
                    Some(epsilon),
                    max_size_opt,
                    exec,
                ),
            }
            .map_err(|e| status_from(&e))?;
            Ok(spir_basis::new_logistic_fermionic(basis))
        }
        (KernelType::Logistic(logistic), SPIR_STATISTICS_BOSONIC) => {
            let basis = match sve {
                Some(sve) => FiniteTempBasis::from_sve_result(
                    **logistic,
                    beta,
                    sve.inner().as_ref().clone(),
                    Some(epsilon),
                    max_size_opt,
                ),
                None => FiniteTempBasis::new_with_exec(
                    **logistic,
                    beta,
                    Some(epsilon),
                    max_size_opt,
                    exec,
                ),
            }
            .map_err(|e| status_from(&e))?;
            Ok(spir_basis::new_logistic_bosonic(basis))
        }
        (KernelType::RegularizedBose(_), SPIR_STATISTICS_FERMIONIC) => {
            // RegularizedBoseKernel is meaningful only for bosonic statistics;
            // reject the combination at the boundary (the fermionic
            // regularizer would panic downstream when building a DLR).
            Err(SPIR_NOT_SUPPORTED)
        }
        (KernelType::RegularizedBose(reg_bose), SPIR_STATISTICS_BOSONIC) => {
            let basis = match sve {
                Some(sve) => FiniteTempBasis::from_sve_result(
                    **reg_bose,
                    beta,
                    sve.inner().as_ref().clone(),
                    Some(epsilon),
                    max_size_opt,
                ),
                None => FiniteTempBasis::new_with_exec(
                    **reg_bose,
                    beta,
                    Some(epsilon),
                    max_size_opt,
                    exec,
                ),
            }
            .map_err(|e| status_from(&e))?;
            Ok(spir_basis::new_regularized_bose_bosonic(basis))
        }
        _ => Err(SPIR_INVALID_ARGUMENT),
    }
}

/// Create a finite temperature basis (libsparseir compatible)
///
/// # Arguments
/// * `statistics` - 0 for Bosonic, 1 for Fermionic
/// * `beta` - Inverse temperature (must be > 0)
/// * `omega_max` - Frequency cutoff (must be > 0)
/// * `epsilon` - Accuracy target (must be > 0)
/// * `k` - Kernel object (required; its Λ must equal beta * omega_max)
/// * `sve` - Pre-computed SVE result (can be NULL, will compute if needed)
/// * `max_size` - Maximum basis size (-1 for no limit). It truncates the basis,
///   not the SVE (also when `sve` is NULL and the SVE is computed here): the
///   default sampling points and `spir_basis_get_uhat_full` use the SVE
///   functions beyond the basis
/// * `status` - Pointer to store status code
///
/// # Returns
/// * Pointer to basis object, or NULL on failure
/// * Status code:
///   - `SPIR_COMPUTATION_SUCCESS` (0) on success
///   - `SPIR_INVALID_ARGUMENT` (-6) if `k` is NULL, `statistics` is invalid,
///     `beta`, `omega_max` or `epsilon` is not positive and finite,
///     `epsilon` is 1 or more, `max_size` is 0, the lambda of `k` differs
///     from `beta * omega_max` by more than
///     `1e-10 * max(|lambda|, |beta * omega_max|, 1)` (a relative 1e-10
///     with an absolute floor), `sve` is not an SVE on
///     [-1, 1] × [-1, 1] (e.g. from `spir_sve_result_from_matrix` with other
///     segments), or `sve` is NULL and the discretized kernel has a
///     non-finite entry (e.g. a `RegularizedBoseKernel` with a tiny lambda)
///   - `SPIR_NOT_SUPPORTED` (-5) if `k` is a `RegularizedBoseKernel` and
///     `statistics` is fermionic: that kernel supports bosonic statistics
///     only
///   - `SPIR_INTERNAL_ERROR` (-7) if the SVE cannot be computed (an SVD does
///     not converge) or an internal panic occurs
///
/// # Safety
/// The caller must ensure `status` is a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_new(
    statistics: libc::c_int,
    beta: f64,
    omega_max: f64,
    epsilon: f64,
    k: *const spir_kernel,
    sve: *const spir_sve_result,
    max_size: libc::c_int,
    status: *mut StatusCode,
) -> *mut spir_basis {
    let build = || {
        basis_new_with_exec(
            statistics,
            beta,
            omega_max,
            epsilon,
            k,
            sve,
            max_size,
            Exec::serial(),
        )
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Create a finite temperature basis using a caller-owned thread pool
///
/// Identical to `spir_basis_new`, except when `sve` is NULL the SVE computation
/// runs its parallel regions on `pool` with up to `num_threads` threads instead
/// of running sequentially on the calling thread. Every output value is computed
/// by the same operations regardless of thread count, so the resulting basis is
/// bitwise identical to `spir_basis_new`.
///
/// # Arguments
/// * `statistics` - 0 for Bosonic, 1 for Fermionic
/// * `beta` - Inverse temperature (must be > 0)
/// * `omega_max` - Frequency cutoff (must be > 0)
/// * `epsilon` - Accuracy target (must be > 0)
/// * `k` - Kernel object (required; its Λ must equal beta * omega_max)
/// * `sve` - Pre-computed SVE result (can be NULL, will compute on `pool` if needed)
/// * `max_size` - Maximum basis size (-1 for no limit)
/// * `pool` - Thread pool handle created by `spir_threadpool_new` (must not be NULL)
/// * `num_threads` - Thread budget for this call (must be in `1..=1024`; budgets
///   larger than the pool's worker count are clamped to the pool's width)
/// * `status` - Pointer to store status code
///
/// # Returns
/// * Pointer to basis object, or NULL on failure
/// * Status code:
///   - `SPIR_COMPUTATION_SUCCESS` (0) on success
///   - `SPIR_INVALID_ARGUMENT` (-6) if `k` or `pool` is NULL, `num_threads` is
///     `<= 0` or `> 1024`, or any argument validation of `spir_basis_new` fails
///   - `SPIR_NOT_SUPPORTED` (-5) if `k` is a `RegularizedBoseKernel` and
///     `statistics` is fermionic
///   - `SPIR_INTERNAL_ERROR` (-7) if the SVE cannot be computed or an internal
///     panic occurs
///
/// # Safety
/// The caller must ensure `status` is a valid pointer and `pool` remains alive
/// for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_new_threadpool(
    statistics: libc::c_int,
    beta: f64,
    omega_max: f64,
    epsilon: f64,
    k: *const spir_kernel,
    sve: *const spir_sve_result,
    max_size: libc::c_int,
    pool: *const spir_threadpool,
    num_threads: libc::c_int,
    status: *mut StatusCode,
) -> *mut spir_basis {
    let build = || {
        // SAFETY: `pool` is null or, by the C contract, an aligned live
        // threadpool handle.
        let pool = unsafe { obj(pool)? };
        let exec = pool.exec(num_threads)?;
        basis_new_with_exec(statistics, beta, omega_max, epsilon, k, sve, max_size, exec)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Create a finite temperature basis from SVE result and custom regularizer function
///
/// This function creates a basis from a pre-computed SVE result and a custom
/// regularizer function. The regularizer function is used to scale the basis
/// functions in the frequency domain.
///
/// # Arguments
/// * `statistics` - 0 for Bosonic, 1 for Fermionic
/// * `beta` - Inverse temperature (must be > 0)
/// * `omega_max` - Frequency cutoff (must be > 0)
/// * `epsilon` - Accuracy target (must be > 0)
/// * `lambda` - Kernel parameter Λ = β * ωmax (must be > 0)
/// * `ypower` - Power of y in kernel: 0 for `LogisticKernel`, 1 for `RegularizedBoseKernel`.
///              Other values return `SPIR_INVALID_ARGUMENT`.
/// * `conv_radius` - Convergence radius for Fourier transform (currently unused)
/// * `sve` - Pre-computed SVE result (must not be NULL)
/// * `regularizer_funcs` - Custom regularizer function (must not be NULL)
/// * `max_size` - Maximum basis size (-1 for no limit)
/// * `status` - Pointer to store status code
///
/// # Returns
/// * Pointer to basis object, or NULL on failure
/// * Status code:
///   - `SPIR_COMPUTATION_SUCCESS` (0) on success
///   - `SPIR_INVALID_ARGUMENT` (-6) if `sve` or `regularizer_funcs` is NULL,
///     `statistics` or `ypower` is invalid, `beta`, `omega_max`, `epsilon` or
///     `lambda` is not positive and finite, `epsilon` is 1 or more,
///     `max_size` is 0, `lambda` differs from `beta * omega_max` by more
///     than `1e-10 * max(|lambda|, |beta * omega_max|, 1)` (a relative
///     1e-10 with an absolute floor), `sve` is not an SVE on [-1, 1] × [-1, 1], or
///     `regularizer_funcs` holds τ or ω functions that are not defined at
///     `omega_max / 2`, the point at which they are evaluated for validity
///     (e.g. the u of a basis whose β is less than `omega_max / 2`)
///   - `SPIR_NOT_SUPPORTED` (-5) if `ypower` is 1 (`RegularizedBoseKernel`)
///     and `statistics` is fermionic: that kernel supports bosonic statistics
///     only
///   - `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
///
/// # Note
/// The kernel type is determined by `ypower`: 0 selects `LogisticKernel`, 1 selects
/// `RegularizedBoseKernel`. The regularizer function is evaluated for validity but
/// the custom weight is not yet fully integrated into basis construction.
///
/// # Safety
/// The caller must ensure `status` is a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_new_from_sve_and_regularizer(
    statistics: libc::c_int,
    beta: f64,
    omega_max: f64,
    epsilon: f64,
    lambda: f64,
    ypower: libc::c_int,
    _conv_radius: f64,
    sve: *const spir_sve_result,
    regularizer_funcs: *const spir_funcs,
    max_size: libc::c_int,
    status: *mut StatusCode,
) -> *mut spir_basis {
    let build = || {
        // SAFETY: `sve` and `regularizer_funcs` are each null or, by the C
        // contract, aligned live handles.
        let (sve, regularizer) = unsafe { (obj(sve)?, obj(regularizer_funcs)?) };

        check_positive_finite(beta)?;
        check_positive_finite(omega_max)?;
        check_positive_finite(epsilon)?;
        check_positive_finite(lambda)?;
        check_statistics(statistics)?;

        // Check that lambda matches beta * omega_max with the scale-aware
        // tolerance (see `lambda_tolerance`).
        let expected_lambda = beta * omega_max;
        if !lambda_matches(lambda, expected_lambda) {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // Validate ypower: 0 => LogisticKernel, 1 => RegularizedBoseKernel
        if ypower != 0 && ypower != 1 {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        let max_size_opt = (max_size >= 0).then_some(max_size as usize);
        let sve_result = sve.inner().as_ref().clone();

        // Evaluate the regularizer at a test point to check that it is
        // defined there (the custom weight is not used in the construction
        // yet). τ and ω functions whose domain does not contain the point
        // are invalid arguments; Matsubara functions are not evaluated.
        let test_omega = omega_max / 2.0;
        if let Some(Err(e)) = regularizer.eval_continuous(test_omega) {
            return Err(status_from(&e));
        }

        // Select kernel type based on ypower:
        //   ypower == 0 => LogisticKernel
        //   ypower == 1 => RegularizedBoseKernel
        if ypower == 0 {
            use sparse_ir::kernel::LogisticKernel;
            let kernel = LogisticKernel::new(lambda).map_err(|e| status_from(&e))?;

            if statistics == SPIR_STATISTICS_FERMIONIC {
                let basis = FiniteTempBasis::<LogisticKernel, sparse_ir::traits::Fermionic>::from_sve_result(
                    kernel,
                    beta,
                    sve_result,
                    Some(epsilon),
                    max_size_opt,
                )
                .map_err(|e| status_from(&e))?;
                Ok(spir_basis::new_logistic_fermionic(basis))
            } else {
                let basis =
                    FiniteTempBasis::<LogisticKernel, sparse_ir::traits::Bosonic>::from_sve_result(
                        kernel,
                        beta,
                        sve_result,
                        Some(epsilon),
                        max_size_opt,
                    )
                    .map_err(|e| status_from(&e))?;
                Ok(spir_basis::new_logistic_bosonic(basis))
            }
        } else if statistics == SPIR_STATISTICS_FERMIONIC {
            // ypower == 1: RegularizedBoseKernel is meaningful only for bosonic
            // statistics; reject the combination at the boundary (the fermionic
            // regularizer would panic downstream when building a DLR).
            Err(SPIR_NOT_SUPPORTED)
        } else {
            use sparse_ir::kernel::RegularizedBoseKernel;
            // Still supported until the kernel is removed (#273).
            #[allow(deprecated)]
            let kernel = RegularizedBoseKernel::new(lambda).map_err(|e| status_from(&e))?;

            let basis = FiniteTempBasis::<RegularizedBoseKernel, sparse_ir::traits::Bosonic>::from_sve_result(
                kernel,
                beta,
                sve_result,
                Some(epsilon),
                max_size_opt,
            )
            .map_err(|e| status_from(&e))?;
            Ok(spir_basis::new_regularized_bose_bosonic(basis))
        }
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Get the number of basis functions
///
/// # Arguments
/// * `b` - Basis object
/// * `size` - Pointer to store the size
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or size is null
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `size` must be NULL or
/// aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_size(
    b: *const spir_basis,
    size: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, size) = unsafe { (obj(b)?, Out::new(size)?) };
        size.write(basis.size() as libc::c_int);
        Ok(())
    })
}

/// Get singular values from a basis
///
/// # Arguments
/// * `b` - Basis object
/// * `svals` - Pre-allocated array to store singular values (size must be >= basis size)
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or svals is null
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `svals` must be NULL or
/// aligned and valid for writes of `spir_basis_get_size(b)` `f64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_svals(b: *const spir_basis, svals: *mut f64) -> StatusCode {
    status_call(|| {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        if svals.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let sval_vec = basis.svals();
        if !sval_vec.is_empty() {
            // SAFETY: `svals` is non-null (checked above), aligned,
            // non-overlapping with `sval_vec`, and valid for writes of
            // `sval_vec.len() == basis.size()` doubles (the C contract).
            unsafe { write_slice(svals, &sval_vec) };
        }
        Ok(())
    })
}

/// Get statistics type (Fermionic or Bosonic) of a basis
///
/// # Arguments
/// * `b` - Basis object
/// * `statistics` - Pointer to store statistics (0 = Bosonic, 1 = Fermionic)
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or statistics is null
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `statistics` must be
/// NULL or aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_stats(
    b: *const spir_basis,
    statistics: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, statistics) = unsafe { (obj(b)?, Out::new(statistics)?) };
        statistics.write(basis.statistics());
        Ok(())
    })
}

/// Get singular values (alias for spir_basis_get_svals for libsparseir compatibility)
///
/// # Safety
/// Same requirements as [`spir_basis_get_svals`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_singular_values(
    b: *const spir_basis,
    svals: *mut f64,
) -> StatusCode {
    // SAFETY: forwarded from the caller.
    unsafe { spir_basis_get_svals(b, svals) }
}

/// Get the number of default tau sampling points
///
/// # Arguments
/// * `b` - Basis object
/// * `num_points` - Pointer to store the number of points
///
/// For a DLR the default points are its τ interpolation nodes, one per pole
/// (the DLR had none up to 0.10).
///
/// The count is not bounded by `spir_basis_get_size(b)` in either direction:
/// it can be smaller (the root search came back short) or larger (a basis
/// built from a forced `Float64` SVE with a requested `epsilon < 1e-8` keeps
/// numerical null-space modes, whose first discarded singular function has
/// more roots than the basis has modes). It is the count to allocate for
/// `spir_basis_get_default_taus`; do not use the basis size as an upper bound.
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or num_points is null
/// * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
///   `b`: its SVE has so few singular functions that the last one has no
///   extrema to stand in for the roots of the missing one (e.g. an SVE from
///   `spir_sve_result_truncate` with `max_size = 2`). Nothing is written.
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `num_points` must be
/// NULL or aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_n_default_taus(
    b: *const spir_basis,
    num_points: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, num_points) = unsafe { (obj(b)?, Out::new(num_points)?) };
        let points = basis
            .default_tau_sampling_points()
            .map_err(|e| status_from(&e))?;
        num_points.write(points.len() as libc::c_int);
        Ok(())
    })
}

/// Get default tau sampling points
///
/// The points are the roots of the first discarded basis function u_L (the
/// extrema of u_{L-1} when u_L is not available), sorted and in (-β/2, β/2]; a
/// negative point τ stands for τ + β with the sign of the statistics (see
/// `spir_funcs_eval`).
///
/// # Arguments
/// * `b` - Basis object
/// * `points` - Pre-allocated array to store tau points. It must hold at
///   least as many elements as `spir_basis_get_n_default_taus` reports for
///   the same `b`; this function takes no capacity and writes exactly that
///   many elements.
///
/// Call `spir_basis_get_n_default_taus` first and allocate the count it
/// returns. That count is authoritative: it is the number of points this
/// function writes, and it is not guaranteed to equal `spir_basis_get_size(b)`.
/// The count can be smaller than the basis size (the search came back short; the
/// core then prints a warning only with `SPARSEIR_DEBUG` enabled) or larger
/// (a basis built from a forced `Float64` SVE with a requested `epsilon <
/// 1e-8` keeps numerical null-space modes, whose first discarded singular
/// function has more roots than the basis has modes). Do not size `points`
/// from `spir_basis_get_size`: the basis size is not an upper bound for the
/// count.
///
/// This function cannot detect an undersized buffer: it copies the whole
/// count into `points` without a capacity check and then returns
/// `SPIR_COMPUTATION_SUCCESS`, so a buffer holding fewer elements is
/// silently overrun. `spir_basis_get_default_taus_ext` takes an explicit
/// capacity `n_points`, rejects a negative one before writing, and reports
/// the number of points it wrote.
///
/// For a DLR the default points are its τ interpolation nodes, one per pole
/// (the DLR had none up to 0.10).
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or points is null
/// * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
///   `b`: its SVE has so few singular functions that the last one has no
///   extrema to stand in for the roots of the missing one (e.g. an SVE from
///   `spir_sve_result_truncate` with `max_size = 2`). Nothing is written.
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # See also
/// * `spir_basis_get_n_default_taus` - the count to allocate
/// * `spir_basis_get_default_taus_ext` - the capacity-checked variant
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `points` must be NULL or
/// aligned and valid for writes of `spir_basis_get_n_default_taus(b)` `f64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_default_taus(
    b: *const spir_basis,
    points: *mut f64,
) -> StatusCode {
    status_call(|| {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        if points.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let tau_points = basis
            .default_tau_sampling_points()
            .map_err(|e| status_from(&e))?;
        // SAFETY: `points` is non-null (checked above), aligned,
        // non-overlapping with the newly allocated `tau_points`, and holds the
        // `spir_basis_get_n_default_taus` count (`tau_points.len()`) by the
        // documented caller contract.
        unsafe { write_slice(points, &tau_points) };
        Ok(())
    })
}

/// Get the number of default Matsubara sampling points
///
/// # Arguments
/// * `b` - Basis object
/// * `positive_only` - If true, return only non-negative frequencies (n ≥ 0; bosonic
///   sets include n = 0)
/// * `num_points` - Pointer to store the number of points
///
/// For a DLR the default points are its Matsubara interpolation nodes, one
/// per pole (the DLR had none up to 0.10).
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or num_points is null
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `num_points` must be
/// NULL or aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_n_default_matsus(
    b: *const spir_basis,
    positive_only: bool,
    num_points: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, num_points) = unsafe { (obj(b)?, Out::new(num_points)?) };
        let points = basis
            .default_matsubara_sampling_points(positive_only)
            .map_err(|e| status_from(&e))?;
        num_points.write(points.len() as libc::c_int);
        Ok(())
    })
}

/// Get default Matsubara sampling points
///
/// # Arguments
/// * `b` - Basis object
/// * `positive_only` - If true, return only non-negative frequencies (n ≥ 0; bosonic
///   sets include n = 0)
/// * `points` - Pre-allocated array to store the reduced Matsubara frequencies n
///   (iν = iπn/β). It must hold at least as many elements as
///   `spir_basis_get_n_default_matsus` reports for the same `b` and
///   `positive_only`; this function takes no capacity and writes exactly that
///   many elements.
///
/// Call `spir_basis_get_n_default_matsus` first and allocate the count it
/// returns. Do not size `points` by `spir_basis_get_size`: the count can
/// exceed it (a bosonic basis of even size L has L + 1 points when
/// `positive_only` is false). `spir_basis_get_default_matsus_ext` takes an
/// explicit capacity and checks it before writing.
///
/// For a DLR the default points are its Matsubara interpolation nodes, one
/// per pole (the DLR had none up to 0.10).
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or points is null
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `points` must be NULL or
/// aligned and valid for writes of `spir_basis_get_n_default_matsus(b, positive_only)` `i64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_default_matsus(
    b: *const spir_basis,
    positive_only: bool,
    points: *mut i64,
) -> StatusCode {
    status_call(|| {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        if points.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let matsu_points = basis
            .default_matsubara_sampling_points(positive_only)
            .map_err(|e| status_from(&e))?;
        // SAFETY: `points` is non-null (checked above), aligned,
        // non-overlapping with the newly allocated `matsu_points`, and holds
        // the `spir_basis_get_n_default_matsus` count (`matsu_points.len()`)
        // by the documented caller contract (#347).
        unsafe { write_slice(points, &matsu_points) };
        Ok(())
    })
}

/// Gets the basis functions in imaginary time (τ) domain
///
/// # Arguments
/// * `b` - Pointer to the finite temperature basis object
/// * `status` - Pointer to store the status code
///
/// # Returns
/// Pointer to the basis functions object (`spir_funcs`), or NULL if creation fails
///
/// # Safety
/// The caller must ensure that `b` is a valid pointer, and must call
/// `spir_funcs_release()` on the returned pointer when done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_u(
    b: *const spir_basis,
    status: *mut StatusCode,
) -> *mut spir_funcs {
    let build = || {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        let beta = basis.beta();

        let funcs = match basis.inner() {
            BasisType::LogisticFermionic(basis) => {
                spir_funcs::from_u_fermionic(basis.u().clone(), beta)
            }
            BasisType::LogisticBosonic(basis) => {
                spir_funcs::from_u_bosonic(basis.u().clone(), beta)
            }
            BasisType::RegularizedBoseFermionic(basis) => {
                spir_funcs::from_u_fermionic(basis.u().clone(), beta)
            }
            BasisType::RegularizedBoseBosonic(basis) => {
                spir_funcs::from_u_bosonic(basis.u().clone(), beta)
            }
            // DLR: tau-domain functions using kernel-aware pole weights
            BasisType::DLRFermionic(dlr) => {
                spir_funcs::from_dlr_tau(DlrOf::Fermionic(Arc::clone(dlr)))
            }
            BasisType::DLRBosonic(dlr) => spir_funcs::from_dlr_tau(DlrOf::Bosonic(Arc::clone(dlr))),
        };
        Ok(funcs)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Gets the basis functions in real frequency (ω) domain
///
/// # Arguments
/// * `b` - Pointer to the finite temperature basis object
/// * `status` - Pointer to store the status code
///
/// # Returns
/// Pointer to the basis functions object (`spir_funcs`), or NULL on failure.
///
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success; the returned functions are the
///   continuous basis functions v(ω)
/// * `SPIR_INVALID_ARGUMENT` (-6) if `b` is NULL
/// * `SPIR_NOT_SUPPORTED` (-5) if `b` is a DLR basis, which has no continuous
///   real-frequency functions; NULL is returned
/// * `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
///
/// # Safety
/// The caller must ensure that `b` is a valid pointer, and must call
/// `spir_funcs_release()` on the returned pointer when done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_v(
    b: *const spir_basis,
    status: *mut StatusCode,
) -> *mut spir_funcs {
    let build = || {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        let beta = basis.beta();

        let funcs = match basis.inner() {
            BasisType::LogisticFermionic(basis) => spir_funcs::from_v(basis.v().clone(), beta),
            BasisType::LogisticBosonic(basis) => spir_funcs::from_v(basis.v().clone(), beta),
            BasisType::RegularizedBoseFermionic(basis) => {
                spir_funcs::from_v(basis.v().clone(), beta)
            }
            BasisType::RegularizedBoseBosonic(basis) => spir_funcs::from_v(basis.v().clone(), beta),
            // DLR: no continuous functions (v)
            BasisType::DLRFermionic(_) | BasisType::DLRBosonic(_) => {
                return Err(SPIR_NOT_SUPPORTED);
            }
        };
        Ok(funcs)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Gets the number of default omega (real frequency) sampling points
///
/// # Arguments
/// * `b` - Pointer to the finite temperature basis object
/// * `num_points` - Pointer to store the number of sampling points
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or num_points is null
/// * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
///   `b`: its SVE has so few singular functions that the last v has no
///   extrema to stand in for the roots of the missing one. Nothing is
///   written.
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// The caller must ensure that `b` and `num_points` are valid pointers
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_n_default_ws(
    b: *const spir_basis,
    num_points: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, num_points) = unsafe { (obj(b)?, Out::new(num_points)?) };
        let omega_points = basis
            .default_omega_sampling_points()
            .map_err(|e| status_from(&e))?;
        num_points.write(omega_points.len() as libc::c_int);
        Ok(())
    })
}

/// Gets the default omega (real frequency) sampling points
///
/// # Arguments
/// * `b` - Pointer to the finite temperature basis object
/// * `points` - Pre-allocated array to store the omega sampling points
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if b or points is null
/// * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
///   `b`: its SVE has so few singular functions that the last v has no
///   extrema to stand in for the roots of the missing one. Nothing is
///   written.
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// The caller must ensure that `points` has size >= `spir_basis_get_n_default_ws(b)`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_default_ws(
    b: *const spir_basis,
    points: *mut f64,
) -> StatusCode {
    status_call(|| {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        if points.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let omega_points = basis
            .default_omega_sampling_points()
            .map_err(|e| status_from(&e))?;
        // SAFETY: `points` is non-null (checked above), aligned,
        // non-overlapping with the newly allocated `omega_points`, and holds
        // the `spir_basis_get_n_default_ws` count (`omega_points.len()`) by
        // the documented caller contract.
        unsafe { write_slice(points, &omega_points) };
        Ok(())
    })
}

/// Gets the basis functions in Matsubara frequency domain
///
/// # Arguments
/// * `b` - Pointer to the finite temperature basis object
/// * `status` - Pointer to store the status code
///
/// # Returns
/// Pointer to the basis functions object (`spir_funcs`), or NULL if creation fails
///
/// # Safety
/// The caller must ensure that `b` is a valid pointer, and must call
/// `spir_funcs_release()` on the returned pointer when done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_uhat(
    b: *const spir_basis,
    status: *mut StatusCode,
) -> *mut spir_funcs {
    let build = || {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        let beta = basis.beta();

        let funcs = match basis.inner() {
            BasisType::LogisticFermionic(basis) => {
                spir_funcs::from_uhat_fermionic(basis.uhat().clone(), beta)
            }
            BasisType::LogisticBosonic(basis) => {
                spir_funcs::from_uhat_bosonic(basis.uhat().clone(), beta)
            }
            BasisType::RegularizedBoseFermionic(basis) => {
                spir_funcs::from_uhat_fermionic(basis.uhat().clone(), beta)
            }
            BasisType::RegularizedBoseBosonic(basis) => {
                spir_funcs::from_uhat_bosonic(basis.uhat().clone(), beta)
            }
            // DLR: Matsubara-domain functions using discrete poles
            BasisType::DLRFermionic(dlr) => {
                spir_funcs::from_dlr_matsubara(DlrOf::Fermionic(Arc::clone(dlr)))
            }
            BasisType::DLRBosonic(dlr) => {
                spir_funcs::from_dlr_matsubara(DlrOf::Bosonic(Arc::clone(dlr)))
            }
        };
        Ok(funcs)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Gets the full (untruncated) Matsubara-frequency basis functions
///
/// This function returns an object representing all basis functions
/// in the Matsubara-frequency domain, including those beyond the truncation
/// threshold. Unlike `spir_basis_get_uhat`, which returns only the truncated
/// basis functions (up to `basis.size()`), this function returns all basis
/// functions from the SVE result (up to `sve_result.s.size()`).
///
/// # Arguments
/// * `b` - Pointer to the finite temperature basis object (must be an IR basis)
/// * `status` - Pointer to store the status code
///
/// # Returns
/// Pointer to the basis functions object, or NULL if creation fails
///
/// # Note
/// The returned object must be freed using `spir_funcs_release`
/// when no longer needed
/// This function is only available for IR basis objects (not DLR)
/// uhat_full.size() >= uhat.size() is always true
/// The first uhat.size() functions in uhat_full are identical to uhat
///
/// # Safety
/// The caller must ensure that `b` is a valid pointer, and must call
/// `spir_funcs_release()` on the returned pointer when done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_uhat_full(
    b: *const spir_basis,
    status: *mut StatusCode,
) -> *mut spir_funcs {
    let build = || {
        // SAFETY: `b` is null or, by the C contract, an aligned live basis
        // handle.
        let basis = unsafe { obj(b)? };
        let beta = basis.beta();

        let funcs = match basis.inner() {
            BasisType::LogisticFermionic(basis) => {
                spir_funcs::from_uhat_full_fermionic(basis.uhat_full().clone(), beta)
            }
            BasisType::LogisticBosonic(basis) => {
                spir_funcs::from_uhat_full_bosonic(basis.uhat_full().clone(), beta)
            }
            BasisType::RegularizedBoseFermionic(basis) => {
                spir_funcs::from_uhat_full_fermionic(basis.uhat_full().clone(), beta)
            }
            BasisType::RegularizedBoseBosonic(basis) => {
                spir_funcs::from_uhat_full_bosonic(basis.uhat_full().clone(), beta)
            }
            // DLR: not supported (only IR basis has uhat_full)
            BasisType::DLRFermionic(_) | BasisType::DLRBosonic(_) => {
                return Err(SPIR_NOT_SUPPORTED);
            }
        };
        Ok(funcs)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Get default tau sampling points with custom limit (extended version)
///
/// # Arguments
/// * `b` - Basis object
/// * `n_points` - Maximum number of points requested
/// * `points` - Pre-allocated array to store tau points (size >= n_points)
/// * `n_points_returned` - Pointer to store actual number of points returned
///
/// The points and return code are the same as for
/// `spir_basis_get_default_taus` when `n_points` is at least
/// `spir_basis_get_n_default_taus(b)`. For a DLR they are its τ
/// interpolation nodes, one per pole. A smaller `n_points` is the one
/// legitimate difference: for an IR basis it selects the points of an
/// `n_points`-function basis rather than truncating the unrestricted set,
/// while for a DLR it truncates the fixed node set.
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if any pointer is null or n_points < 0
/// * `SPIR_NOT_SUPPORTED` (-5) if `n_points` is at least the number of
///   singular functions of the SVE of `b` and the default points are not
///   defined for it: the last singular function has no extrema to stand in
///   for the roots of the missing one (e.g. an SVE from
///   `spir_sve_result_truncate` with `max_size = 2`). Nothing is written.
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Note
/// Returns min(n_points, actual_default_points) sampling points
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, `n_points_returned` must be
/// NULL or aligned and valid for a write of one `c_int`, and `points` must be
/// NULL or aligned and valid for writes of `n_points` `f64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_default_taus_ext(
    b: *const spir_basis,
    n_points: libc::c_int,
    points: *mut f64,
    n_points_returned: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, n_out) = unsafe { (obj(b)?, Out::new(n_points_returned)?) };
        if points.is_null() || n_points < 0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let tau_points = basis
            .default_tau_sampling_points_size_requested(n_points as usize)
            .map_err(|e| status_from(&e))?;

        // Return min(requested, available) points
        let n_to_return = std::cmp::min(n_points as usize, tau_points.len());
        // SAFETY: `points` is non-null (checked above), aligned,
        // non-overlapping with the newly allocated `tau_points`, and valid for
        // writes of at least `n_points >= n_to_return` doubles (the C contract).
        unsafe { write_slice(points, &tau_points[..n_to_return]) };
        n_out.write(n_to_return as libc::c_int);
        Ok(())
    })
}

/// Get the number of default Matsubara sampling points for a given basis size
/// (extended version)
///
/// # Arguments
/// * `b` - Basis object
/// * `positive_only` - If true, return only non-negative frequencies
/// * `fence` - If true, add fencing points to improve conditioning (for a
///   basis without definite parity, about 10% more frequencies)
/// * `basis_size` - Size of the basis the points are chosen for. When sampling
///   an augmented basis, pass the augmented size; it may differ from the size
///   of `b`.
/// * `n_points_total` - Pointer to store the number of sampling points
///
/// For a DLR the count is its Matsubara interpolation nodes, one per pole,
/// and matches `spir_basis_get_n_default_matsus` for the same
/// `positive_only`; `fence` and `basis_size` do not change it.
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if `b` or `n_points_total` is null, or
///   `basis_size < 0`
/// * `SPIR_INVALID_ARGUMENT` (-6) for a basis without definite parity if
///   `basis_size` exceeds the number of singular functions of its SVE (the
///   selection fits at most those)
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Note
/// The count generally differs from `basis_size`: the parity adjustment,
/// `fence` and `positive_only` all change it. Pass it as `points_capacity` to
/// `spir_basis_get_default_matsus_ext` with the same `positive_only`, `fence`
/// and `basis_size`.
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, and `n_points_total` must be
/// NULL or aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_n_default_matsus_ext(
    b: *const spir_basis,
    positive_only: bool,
    fence: bool,
    basis_size: libc::c_int,
    n_points_total: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, n_out) = unsafe { (obj(b)?, Out::new(n_points_total)?) };
        if basis_size < 0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let matsu_points = basis
            .default_matsubara_sampling_points_with_mitigate(
                positive_only,
                fence,
                basis_size as usize,
            )
            .map_err(|e| status_from(&e))?;
        n_out.write(matsu_points.len() as libc::c_int);
        Ok(())
    })
}

/// Get default Matsubara sampling points for a given basis size (extended
/// version)
///
/// # Arguments
/// * `b` - Basis object
/// * `positive_only` - If true, return only non-negative frequencies
/// * `fence` - If true, add fencing points to improve conditioning (for a
///   basis without definite parity, about 10% more frequencies)
/// * `basis_size` - Size of the basis the points are chosen for. When sampling
///   an augmented basis, pass the augmented size; it may differ from the size
///   of `b`.
/// * `points_capacity` - Number of elements `points` can hold
/// * `points` - Buffer for the Matsubara indices, or NULL to query the number
///   of points only
/// * `n_points_total` - Pointer to store the number of sampling points
///
/// For a DLR the points are its Matsubara interpolation nodes, one per pole;
/// they match `spir_basis_get_default_matsus` for the same `positive_only`,
/// and `fence` and `basis_size` do not change them. A `points_capacity`
/// smaller than their count is rejected as described below.
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success, including a count query
///   (`points` is NULL, `points_capacity` is ignored)
/// * `SPIR_INVALID_ARGUMENT` (-6) if `b` or `n_points_total` is null, or
///   `basis_size` or `points_capacity` is negative; nothing is written
/// * `SPIR_INVALID_ARGUMENT` (-6) if `points_capacity` is smaller than the
///   number of points; `points` is left untouched and `*n_points_total` is
///   set to the required number
/// * `SPIR_INVALID_ARGUMENT` (-6) for a basis without definite parity if
///   `basis_size` exceeds the number of singular functions of its SVE (the
///   selection fits at most those); nothing is written
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Note
/// The point set depends only on `positive_only`, `fence` and `basis_size`.
/// `points_capacity` never changes it, and the output is never truncated.
///
/// # Safety
/// `b` must be NULL or a live `spir_basis` handle, `n_points_total` must be
/// NULL or aligned and valid for a write of one `c_int`, and if `points` is
/// non-NULL it must be aligned and valid for writes of `points_capacity` `i64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_basis_get_default_matsus_ext(
    b: *const spir_basis,
    positive_only: bool,
    fence: bool,
    basis_size: libc::c_int,
    points_capacity: libc::c_int,
    points: *mut i64,
    n_points_total: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // basis handle and an aligned writable `c_int`.
        let (basis, n_out) = unsafe { (obj(b)?, Out::new(n_points_total)?) };
        if basis_size < 0 || points_capacity < 0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let matsu_points = basis
            .default_matsubara_sampling_points_with_mitigate(
                positive_only,
                fence,
                basis_size as usize,
            )
            .map_err(|e| status_from(&e))?;

        n_out.write(matsu_points.len() as libc::c_int);
        if points.is_null() {
            return Ok(());
        }
        if matsu_points.len() > points_capacity as usize {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        // SAFETY: `points` is non-null (checked above), aligned,
        // non-overlapping with the newly allocated `matsu_points`, and valid
        // for writes of `points_capacity >= matsu_points.len()` elements
        // (checked just above).
        unsafe { write_slice(points, &matsu_points) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::*;
    use crate::sve::*;
    use crate::{
        SPIR_COMPUTATION_SUCCESS, SPIR_INTERNAL_ERROR, spir_funcs_get_size, spir_funcs_release,
        spir_gauss_legendre_rule_piecewise_double,
    };
    use std::ptr;

    #[test]
    fn test_basis_from_sve() {
        use crate::{spir_funcs_get_size, spir_funcs_release};
        // Create kernel
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        // Compute SVE
        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, 1e-6, -1, -1, -1, &mut sve_status) };
        assert_eq!(sve_status, SPIR_COMPUTATION_SUCCESS);

        // Create basis from SVE (kernel is still required for type info)
        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                1,      // Fermionic
                10.0,   // beta
                1.0,    // omega_max
                1e-6,   // epsilon
                kernel, // kernel required (for type info)
                sve,    // SVE provided (optimization)
                -1,     // no max_size
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());

        // Get size
        let mut size = 0;
        let status = unsafe { spir_basis_get_size(basis, &mut size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(size > 0);
        debug_println!("Basis size: {}", size);

        // Get statistics
        let mut stats = -1;
        let status = unsafe { spir_basis_get_stats(basis, &mut stats) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(stats, 1); // Fermionic

        // Cleanup
        unsafe { spir_basis_release(basis) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_from_kernel() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                0,    // Bosonic
                10.0, // beta
                1.0,  // omega_max
                1e-6, // epsilon
                kernel,
                ptr::null(), // no SVE (compute from kernel)
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());

        let mut stats = -1;
        unsafe { spir_basis_get_stats(basis, &mut stats) };
        assert_eq!(stats, 0); // Bosonic

        unsafe { spir_basis_release(basis) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_tau_sampling() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                0,
                10.0,
                1.0,
                1e-6,
                kernel,
                ptr::null(),
                -1,
                &mut basis_status,
            )
        };

        // Get number of tau points
        let mut n_taus = 0;
        let status = unsafe { spir_basis_get_n_default_taus(basis, &mut n_taus) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(n_taus > 0);
        debug_println!("Number of tau points: {}", n_taus);

        // Get tau points
        let mut taus = vec![0.0; n_taus as usize];
        let status = unsafe { spir_basis_get_default_taus(basis, taus.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        debug_println!("First 5 tau points:");
        for i in 0..std::cmp::min(5, taus.len()) {
            debug_println!("  tau[{}] = {}", i, taus[i]);
        }

        unsafe { spir_basis_release(basis) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_matsubara_sampling() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                1,
                10.0,
                1.0,
                1e-6,
                kernel,
                ptr::null(),
                -1,
                &mut basis_status,
            )
        };

        // Get number of Matsubara points (positive only)
        let mut n_matsus = 0;
        let status = unsafe { spir_basis_get_n_default_matsus(basis, true, &mut n_matsus) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(n_matsus > 0);
        debug_println!("Number of Matsubara points (positive): {}", n_matsus);

        // Get Matsubara points
        let mut matsus = vec![0i64; n_matsus as usize];
        let status = unsafe { spir_basis_get_default_matsus(basis, true, matsus.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        debug_println!("First 5 Matsubara indices:");
        for i in 0..std::cmp::min(5, matsus.len()) {
            debug_println!("  n[{}] = {}", i, matsus[i]);
        }

        unsafe { spir_basis_release(basis) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_omega_sampling() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                1,
                10.0,
                1.0,
                1e-6,
                kernel,
                ptr::null(),
                -1,
                &mut basis_status,
            )
        };

        // Get number of omega points
        let mut n_ws = 0;
        let status = unsafe { spir_basis_get_n_default_ws(basis, &mut n_ws) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(n_ws > 0);
        debug_println!("Number of omega points: {}", n_ws);

        // Get omega points
        let mut ws = vec![0.0; n_ws as usize];
        let status = unsafe { spir_basis_get_default_ws(basis, ws.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        debug_println!("First 5 omega points:");
        for i in 0..std::cmp::min(5, ws.len()) {
            debug_println!("  w[{}] = {}", i, ws[i]);
        }

        // Test singular_values alias
        let mut size = 0;
        let status = unsafe { spir_basis_get_size(basis, &mut size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut svals = vec![0.0; size as usize];
        let status = unsafe { spir_basis_get_singular_values(basis, svals.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Verify it matches get_svals
        let mut svals2 = vec![0.0; size as usize];
        let status2 = unsafe { spir_basis_get_svals(basis, svals2.as_mut_ptr()) };
        assert_eq!(status2, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(svals, svals2);
        debug_println!("✓ get_singular_values matches get_svals");

        unsafe { spir_basis_release(basis) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_ext_functions() {
        use crate::kernel::*;

        // Create kernel and basis
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                1,
                10.0,
                1.0,
                1e-6,
                kernel,
                ptr::null(),
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);

        // Test get_default_taus_ext
        let requested_tau = 5; // Request only 5 points
        let mut tau_points = vec![0.0; requested_tau];
        let mut tau_returned = 0;
        let status = unsafe {
            spir_basis_get_default_taus_ext(
                basis,
                requested_tau as libc::c_int,
                tau_points.as_mut_ptr(),
                &mut tau_returned,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(tau_returned, requested_tau as libc::c_int);
        println!(
            "✓ get_default_taus_ext returned {} tau points (requested {})",
            tau_returned, requested_tau
        );
        debug_println!("  First 3: {:?}", &tau_points[..3]);

        // Test get_n_default_matsus_ext
        let matsu_basis_size = 3;
        let mut matsu_count = 0;
        let status = unsafe {
            spir_basis_get_n_default_matsus_ext(
                basis,
                true,  // positive_only
                false, // fence
                matsu_basis_size,
                &mut matsu_count,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(matsu_count > 0);
        debug_println!("✓ get_n_default_matsus_ext returned count: {}", matsu_count);

        // Test get_default_matsus_ext
        // Allocate space based on the count returned by get_n_default_matsus_ext
        let mut matsu_points = vec![0i64; matsu_count as usize];
        let mut matsu_returned = 0;
        let status = unsafe {
            spir_basis_get_default_matsus_ext(
                basis,
                true,  // positive_only
                false, // fence
                matsu_basis_size,
                matsu_count,
                matsu_points.as_mut_ptr(),
                &mut matsu_returned,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        // The returned count should match what get_n_default_matsus_ext reported
        assert_eq!(matsu_returned, matsu_count);
        println!(
            "✓ get_default_matsus_ext returned {} matsubara points",
            matsu_returned
        );
        debug_println!("  Points: {:?}", matsu_points);

        // Test error case: negative n_points
        let mut bad_returned = 0;
        let status = unsafe {
            spir_basis_get_default_taus_ext(basis, -1, ptr::null_mut(), &mut bad_returned)
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        debug_println!("✓ Negative n_points correctly rejected");

        unsafe { spir_basis_release(basis) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_get_uhat_full() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                1,    // Fermionic
                10.0, // beta
                1.0,  // omega_max
                1e-6, // epsilon
                kernel,
                ptr::null(),
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);

        // Get uhat (truncated)
        let mut uhat_status = SPIR_INTERNAL_ERROR;
        let uhat_funcs = unsafe { spir_basis_get_uhat(basis, &mut uhat_status) };
        assert_eq!(uhat_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!uhat_funcs.is_null());

        let mut uhat_size = 0;
        let status = unsafe { spir_funcs_get_size(uhat_funcs, &mut uhat_size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Get uhat_full (untruncated)
        let mut uhat_full_status = SPIR_INTERNAL_ERROR;
        let uhat_full_funcs = unsafe { spir_basis_get_uhat_full(basis, &mut uhat_full_status) };
        assert_eq!(uhat_full_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!uhat_full_funcs.is_null());

        let mut uhat_full_size = 0;
        let status = unsafe { spir_funcs_get_size(uhat_full_funcs, &mut uhat_full_size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // uhat_full should have at least as many functions as uhat
        assert_eq!(uhat_size, 10);
        assert!(uhat_full_size >= uhat_size);
        // assert!(uhat_full_size == 28); <--- expected value
        // Test error handling: DLR basis (not supported)
        {
            // Note: DLR basis creation would require different API
            // For now, we just test that IR basis works
        }

        unsafe {
            spir_funcs_release(uhat_funcs);
            spir_funcs_release(uhat_full_funcs);
            spir_basis_release(basis);
            spir_kernel_release(kernel);
        }
    }

    /// Issue #285: with `sve == NULL`, `spir_basis_new` computes the SVE
    /// itself, and `max_size` must truncate only the basis, as when the caller
    /// passes the untruncated SVE. Both paths must give the same `uhat_full`
    /// and default sampling points, and the Matsubara points of SparseIR.jl.
    #[test]
    fn test_basis_new_max_size_keeps_untruncated_sve() {
        let (beta, omega_max, epsilon, max_size) = (10.0, 1.0, 1e-10, 7);

        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(beta * omega_max, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let sve = unsafe { spir_sve_result_new(kernel, epsilon, -1, -1, -1, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut n_sve = 0;
        assert_eq!(
            unsafe { spir_sve_result_get_size(sve, &mut n_sve) },
            SPIR_COMPUTATION_SUCCESS
        );

        let new_basis = |sve: *const spir_sve_result| {
            let mut status = SPIR_INTERNAL_ERROR;
            let basis = unsafe {
                spir_basis_new(
                    SPIR_STATISTICS_FERMIONIC,
                    beta,
                    omega_max,
                    epsilon,
                    kernel,
                    sve,
                    max_size,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            basis
        };
        let computed = new_basis(ptr::null());
        let provided = new_basis(sve);

        let size = |b: *const spir_basis| {
            let mut n = 0;
            assert_eq!(
                unsafe { spir_basis_get_size(b, &mut n) },
                SPIR_COMPUTATION_SUCCESS
            );
            n
        };
        let uhat_full_size = |b: *const spir_basis| {
            let mut status = SPIR_INTERNAL_ERROR;
            // SAFETY: `b` is one of the two live handles returned by
            // `spir_basis_new` above, released only at the end of the test.
            let funcs = unsafe { spir_basis_get_uhat_full(b, &mut status) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            let mut n = 0;
            assert_eq!(
                unsafe { spir_funcs_get_size(funcs, &mut n) },
                SPIR_COMPUTATION_SUCCESS
            );
            unsafe { spir_funcs_release(funcs) };
            n
        };
        let matsus = |b: *const spir_basis, positive_only: bool| {
            let mut n = 0;
            assert_eq!(
                unsafe { spir_basis_get_n_default_matsus(b, positive_only, &mut n) },
                SPIR_COMPUTATION_SUCCESS
            );
            let mut points = vec![0i64; n as usize];
            assert_eq!(
                unsafe { spir_basis_get_default_matsus(b, positive_only, points.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            points
        };
        let taus = |b: *const spir_basis| {
            let mut n = 0;
            assert_eq!(
                unsafe { spir_basis_get_n_default_taus(b, &mut n) },
                SPIR_COMPUTATION_SUCCESS
            );
            let mut points = vec![0.0; n as usize];
            assert_eq!(
                unsafe { spir_basis_get_default_taus(b, points.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            points
        };
        let ws = |b: *const spir_basis| {
            let mut n = 0;
            assert_eq!(
                unsafe { spir_basis_get_n_default_ws(b, &mut n) },
                SPIR_COMPUTATION_SUCCESS
            );
            let mut points = vec![0.0; n as usize];
            assert_eq!(
                unsafe { spir_basis_get_default_ws(b, points.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            points
        };

        assert_eq!(size(computed), max_size);
        assert_eq!(size(provided), max_size);
        // The untruncated SVE of Λ = 10, ε = 1e-10 has 31 functions.
        assert!(n_sve > max_size + 1, "SVE size {n_sve}");
        assert_eq!(uhat_full_size(computed), n_sve);
        assert_eq!(uhat_full_size(provided), n_sve);

        // SparseIR.jl 1.1.4: default_matsubara_sampling_points of
        // FiniteTempBasis(Fermionic(), 10.0, 1.0, 1e-10; max_size=7), see
        // sparse-ir/tests/basis_max_size.rs. Before the fix, the NULL-SVE path
        // gave 6 points, [-19, -5, -1, 1, 5, 19].
        let expected_all: &[i64] = &[-15, -5, -3, -1, 1, 3, 5, 15];
        let expected_positive: &[i64] = &[1, 3, 5, 15];
        for b in [computed, provided] {
            assert_eq!(matsus(b, false), expected_all);
            assert_eq!(matsus(b, true), expected_positive);
        }

        // Both paths compute the SVE with the same arguments, so the points
        // agree to rounding; 1e-12 of the interval allows a threaded BLAS to
        // sum in a different order. Before the fix they differed by up to
        // 0.43 (tau) and 0.096 (omega).
        let close = |a: &[f64], b: &[f64], scale: f64| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-12 * scale)
        };
        let (taus_c, taus_p) = (taus(computed), taus(provided));
        assert_eq!(taus_c.len(), max_size as usize);
        assert!(close(&taus_c, &taus_p, beta), "{taus_c:?} vs {taus_p:?}");
        let (ws_c, ws_p) = (ws(computed), ws(provided));
        assert_eq!(ws_c.len(), max_size as usize);
        assert!(close(&ws_c, &ws_p, omega_max), "{ws_c:?} vs {ws_p:?}");

        unsafe { spir_basis_release(computed) };
        unsafe { spir_basis_release(provided) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_new_from_sve_and_regularizer() {
        use crate::{
            SPIR_COMPUTATION_SUCCESS, SPIR_INTERNAL_ERROR, spir_funcs_from_piecewise_legendre,
            spir_funcs_release,
        };
        let lambda = 10.0;
        let beta = 1.0;
        let omega_max = lambda / beta;
        let epsilon = 1e-8;

        // Create kernel and SVE result
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(lambda, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        let mut sve_status = SPIR_INTERNAL_ERROR;
        use crate::SPIR_TWORK_AUTO;
        let sve = unsafe {
            spir_sve_result_new(kernel, epsilon, -1, -1, SPIR_TWORK_AUTO, &mut sve_status)
        };
        assert_eq!(sve_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve.is_null());

        // Create regularizer_func as spir_funcs
        // For LogisticKernel with Fermionic statistics, regularizer_func(omega) = 1.0
        // We'll create a simple constant function
        let n_segments = 1;
        let segments = [-omega_max, omega_max]; // Full omega range
        let coeffs = [1.0]; // Constant function = 1.0
        let nfuncs = 1;
        let order = 0;

        let mut regularizer_status = SPIR_INTERNAL_ERROR;
        let regularizer_funcs = unsafe {
            spir_funcs_from_piecewise_legendre(
                segments.as_ptr(),
                n_segments,
                coeffs.as_ptr(),
                nfuncs,
                order,
                &mut regularizer_status,
            )
        };
        assert_eq!(regularizer_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!regularizer_funcs.is_null());

        // Create basis using new function
        // For LogisticKernel: ypower=0, conv_radius=1.0 (typical values)
        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new_from_sve_and_regularizer(
                1, // Fermionic
                beta,
                omega_max,
                epsilon,
                lambda,
                0,   // ypower=0
                1.0, // conv_radius=1.0
                sve,
                regularizer_funcs,
                -1, // no max_size
                &mut basis_status,
            )
        };

        if basis_status == SPIR_COMPUTATION_SUCCESS && !basis.is_null() {
            let mut basis_size = 0;
            let status = unsafe { spir_basis_get_size(basis, &mut basis_size) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(basis_size > 0);

            unsafe {
                spir_basis_release(basis);
            }
        }

        // Test error handling
        {
            let mut basis_status = SPIR_INTERNAL_ERROR;
            let basis_err = unsafe {
                spir_basis_new_from_sve_and_regularizer(
                    1,
                    beta,
                    omega_max,
                    epsilon,
                    lambda,
                    0,
                    1.0,
                    ptr::null(),
                    regularizer_funcs,
                    -1,
                    &mut basis_status,
                )
            };
            assert_ne!(basis_status, SPIR_COMPUTATION_SUCCESS);
            assert!(basis_err.is_null());
        }

        {
            let mut basis_status = SPIR_INTERNAL_ERROR;
            let basis_err = unsafe {
                spir_basis_new_from_sve_and_regularizer(
                    1,
                    beta,
                    omega_max,
                    epsilon,
                    lambda,
                    0,
                    1.0,
                    sve,
                    ptr::null(),
                    -1,
                    &mut basis_status,
                )
            };
            assert_ne!(basis_status, SPIR_COMPUTATION_SUCCESS);
            assert!(basis_err.is_null());
        }

        unsafe {
            spir_funcs_release(regularizer_funcs);
            spir_sve_result_release(sve);
            spir_kernel_release(kernel);
        }
    }

    /// max_size = 0 and epsilon > 1 were core panics (SPIR_INTERNAL_ERROR, -7),
    /// and epsilon = 1 gave a basis of size 1. All are invalid arguments now.
    #[test]
    fn test_basis_new_from_sve_and_regularizer_rejects_invalid_sizes() {
        use crate::{
            SPIR_COMPUTATION_SUCCESS, SPIR_INTERNAL_ERROR, SPIR_INVALID_ARGUMENT, SPIR_TWORK_AUTO,
            spir_funcs_from_piecewise_legendre, spir_funcs_release,
        };
        let (lambda, beta) = (10.0, 1.0);
        let omega_max = lambda / beta;
        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(lambda, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let sve =
            unsafe { spir_sve_result_new(kernel, 1e-8, -1, -1, SPIR_TWORK_AUTO, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let (segments, coeffs) = ([-omega_max, omega_max], [1.0]);
        let regularizer = unsafe {
            spir_funcs_from_piecewise_legendre(
                segments.as_ptr(),
                1,
                coeffs.as_ptr(),
                1,
                0,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        for (epsilon, max_size) in [(1e-8, 0), (1.0, -1), (2.0, -1)] {
            let mut status = SPIR_INTERNAL_ERROR;
            let basis = unsafe {
                spir_basis_new_from_sve_and_regularizer(
                    1,
                    beta,
                    omega_max,
                    epsilon,
                    lambda,
                    0,
                    1.0,
                    sve,
                    regularizer,
                    max_size,
                    &mut status,
                )
            };
            assert_eq!(
                status, SPIR_INVALID_ARGUMENT,
                "epsilon = {epsilon}, max_size = {max_size}"
            );
            assert!(basis.is_null());
        }

        unsafe { spir_funcs_release(regularizer) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_basis_rejects_fermionic_regularized_bose() {
        use crate::SPIR_NOT_SUPPORTED;
        use crate::{
            spir_funcs_from_piecewise_legendre, spir_funcs_release, spir_sve_result_release,
        };

        let lambda = 10.0;
        let beta = 1.0;
        let omega_max = lambda / beta;
        let epsilon = 1e-8;

        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_reg_bose_kernel_new(lambda, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        // spir_basis_new with RegularizedBoseKernel + fermionic statistics must
        // be rejected at the boundary instead of deferring a downstream panic.
        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                epsilon,
                kernel,
                ptr::null(),
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_NOT_SUPPORTED);
        assert!(basis.is_null());

        // Same combination via spir_basis_new_from_sve_and_regularizer (ypower = 1).
        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, epsilon, -1, -1, -1, &mut sve_status) };
        assert_eq!(sve_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve.is_null());

        let n_segments = 1;
        let segments = [-omega_max, omega_max];
        let coeffs = [1.0];
        let nfuncs = 1;
        let order = 0;

        let mut regularizer_status = SPIR_INTERNAL_ERROR;
        let regularizer_funcs = unsafe {
            spir_funcs_from_piecewise_legendre(
                segments.as_ptr(),
                n_segments,
                coeffs.as_ptr(),
                nfuncs,
                order,
                &mut regularizer_status,
            )
        };
        assert_eq!(regularizer_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!regularizer_funcs.is_null());

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new_from_sve_and_regularizer(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                epsilon,
                lambda,
                1,   // ypower = 1 => RegularizedBoseKernel
                1.0, // conv_radius (unused)
                sve,
                regularizer_funcs,
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_NOT_SUPPORTED);
        assert!(basis.is_null());

        // Bosonic statistics with the same kernel must still succeed.
        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_BOSONIC,
                beta,
                omega_max,
                epsilon,
                kernel,
                sve,
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());

        unsafe {
            spir_basis_release(basis);
            spir_funcs_release(regularizer_funcs);
            spir_sve_result_release(sve);
            spir_kernel_release(kernel);
        }
    }

    #[test]
    fn test_basis_rejects_nan_params() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        // NaN beta / omega_max / epsilon must not pass the <= 0.0 guards.
        for (beta, omega_max, epsilon) in [
            (f64::NAN, 1.0, 1e-6),
            (10.0, f64::NAN, 1e-6),
            (10.0, 1.0, f64::NAN),
        ] {
            let mut basis_status = SPIR_INTERNAL_ERROR;
            let basis = unsafe {
                spir_basis_new(
                    SPIR_STATISTICS_FERMIONIC,
                    beta,
                    omega_max,
                    epsilon,
                    kernel,
                    ptr::null(),
                    -1,
                    &mut basis_status,
                )
            };
            assert_eq!(basis_status, SPIR_INVALID_ARGUMENT);
            assert!(basis.is_null());
        }

        unsafe {
            spir_kernel_release(kernel);
        }
    }

    /// Each `SPIR_INVALID_ARGUMENT` condition documented for `spir_basis_new`
    /// and `spir_basis_new_from_sve_and_regularizer`, one argument at a time.
    #[test]
    fn test_basis_new_rejects_invalid_arguments() {
        use crate::spir_funcs_from_piecewise_legendre;

        let beta = 10.0;
        let omega_max = 1.0;
        let epsilon = 1e-6;
        let lambda = beta * omega_max;
        let fermionic = SPIR_STATISTICS_FERMIONIC;

        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(lambda, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, epsilon, -1, -1, -1, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let segments = [-omega_max, omega_max];
        let coeffs = [1.0];
        let mut status = SPIR_INTERNAL_ERROR;
        let regularizer = unsafe {
            spir_funcs_from_piecewise_legendre(
                segments.as_ptr(),
                1,
                coeffs.as_ptr(),
                1,
                0,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // spir_basis_new(statistics, beta, omega_max, epsilon, k): each case
        // changes one argument of a valid call.
        type Args = (libc::c_int, f64, f64, f64, *const spir_kernel);
        let new_basis = |(statistics, beta, omega_max, epsilon, k): Args| {
            let mut status = SPIR_INTERNAL_ERROR;
            let basis = unsafe {
                spir_basis_new(
                    statistics,
                    beta,
                    omega_max,
                    epsilon,
                    k,
                    ptr::null(),
                    -1,
                    &mut status,
                )
            };
            (basis, status)
        };
        let valid: Args = (fermionic, beta, omega_max, epsilon, kernel);
        let (basis, status) = new_basis(valid);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());
        unsafe { spir_basis_release(basis) };

        let (s, b, w, e, k) = valid;
        let inf = f64::INFINITY;
        let cases: [(&str, Args); 11] = [
            ("statistics = 2", (2, b, w, e, k)),
            ("statistics = -1", (-1, b, w, e, k)),
            ("beta = 0", (s, 0.0, w, e, k)),
            ("beta < 0", (s, -b, w, e, k)),
            ("beta = inf", (s, inf, w, e, k)),
            ("omega_max = 0", (s, b, 0.0, e, k)),
            ("omega_max = inf", (s, b, inf, e, k)),
            ("epsilon = 0", (s, b, w, 0.0, k)),
            ("epsilon = inf", (s, b, w, inf, k)),
            ("NULL kernel", (s, b, w, e, ptr::null())),
            ("kernel lambda != beta * omega_max", (s, b, 2.0 * w, e, k)),
        ];
        for (case, args) in cases {
            let (basis, status) = new_basis(args);
            assert_eq!(status, SPIR_INVALID_ARGUMENT, "spir_basis_new: {}", case);
            assert!(basis.is_null(), "spir_basis_new: {}", case);
        }

        // spir_basis_new_from_sve_and_regularizer(statistics, beta, omega_max,
        // epsilon, lambda, ypower, sve, regularizer_funcs), likewise.
        type RegArgs = (
            libc::c_int,
            f64,
            f64,
            f64,
            f64,
            libc::c_int,
            *const spir_sve_result,
            *const spir_funcs,
        );
        let new_basis =
            |(statistics, beta, omega_max, epsilon, lambda, ypower, sve, reg): RegArgs| {
                let mut status = SPIR_INTERNAL_ERROR;
                let basis = unsafe {
                    spir_basis_new_from_sve_and_regularizer(
                        statistics,
                        beta,
                        omega_max,
                        epsilon,
                        lambda,
                        ypower,
                        1.0,
                        sve,
                        reg,
                        -1,
                        &mut status,
                    )
                };
                (basis, status)
            };
        let valid: RegArgs = (
            fermionic,
            beta,
            omega_max,
            epsilon,
            lambda,
            0,
            sve,
            regularizer,
        );
        let (basis, status) = new_basis(valid);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());
        unsafe { spir_basis_release(basis) };

        let (s, b, w, e, l, y, v, r) = valid;
        let cases: [(&str, RegArgs); 11] = [
            ("statistics = 2", (2, b, w, e, l, y, v, r)),
            ("beta = 0", (s, 0.0, w, e, l, y, v, r)),
            ("omega_max < 0", (s, b, -w, e, l, y, v, r)),
            ("epsilon = 0", (s, b, w, 0.0, l, y, v, r)),
            ("lambda = 0", (s, b, w, e, 0.0, y, v, r)),
            ("lambda = inf", (s, b, w, e, inf, y, v, r)),
            ("lambda != beta * omega_max", (s, b, w, e, 2.0 * l, y, v, r)),
            ("ypower = 2", (s, b, w, e, l, 2, v, r)),
            ("ypower = -1", (s, b, w, e, l, -1, v, r)),
            ("NULL sve", (s, b, w, e, l, y, ptr::null(), r)),
            ("NULL regularizer_funcs", (s, b, w, e, l, y, v, ptr::null())),
        ];
        for (case, args) in cases {
            let (basis, status) = new_basis(args);
            assert_eq!(
                status, SPIR_INVALID_ARGUMENT,
                "spir_basis_new_from_sve_and_regularizer: {}",
                case
            );
            assert!(
                basis.is_null(),
                "spir_basis_new_from_sve_and_regularizer: {}",
                case
            );
        }

        unsafe { spir_funcs_release(regularizer) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    /// Issue #370: at large Λ one ULP already exceeds the old fixed
    /// absolute tolerance `1e-10`, so independently rounded `lambda` and
    /// `beta * omega_max` were rejected. Both constructors must accept the
    /// reproducer values, while a mismatch beyond the relative tolerance is
    /// still rejected.
    #[test]
    fn test_basis_new_accepts_large_lambda_roundoff() {
        use crate::spir_funcs_from_piecewise_legendre;

        let lambda = 1863754530984.5007_f64;
        let beta = 2.169901334290638_f64;
        let omega_max = 858912108828.1096_f64;
        let epsilon = 1e-6;
        let expected_lambda = beta * omega_max;

        // The reproducer differs by one ULP: more than the old absolute
        // threshold, within the scale-aware tolerance.
        assert!((lambda - expected_lambda).abs() > 1e-10);
        assert!(
            (lambda - expected_lambda).abs() <= 1e-10 * lambda.abs().max(expected_lambda.abs())
        );

        // A small SVE on [-1, 1] × [-1, 1] avoids computing the SVE of the
        // Λ ≈ 1.9e12 kernel (whose cost is unrelated to this check); the
        // constructors require only the domain and the lambda agreement.
        let segments = [-1.0, 1.0];
        let matrix = [1.0];
        let mut status = SPIR_INTERNAL_ERROR;
        let sve = unsafe {
            spir_sve_result_from_matrix(
                matrix.as_ptr(),
                ptr::null(),
                1,
                1,
                crate::SPIR_ORDER_ROW_MAJOR,
                segments.as_ptr(),
                1,
                segments.as_ptr(),
                1,
                1,
                epsilon,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve.is_null());

        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(lambda, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        // spir_basis_new
        let mut status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                epsilon,
                kernel,
                sve,
                -1,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());
        unsafe { spir_basis_release(basis) };

        // spir_basis_new_from_sve_and_regularizer
        let reg_segments = [-omega_max, omega_max];
        let coeffs = [1.0];
        let mut status = SPIR_INTERNAL_ERROR;
        let regularizer = unsafe {
            spir_funcs_from_piecewise_legendre(
                reg_segments.as_ptr(),
                1,
                coeffs.as_ptr(),
                1,
                0,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!regularizer.is_null());

        let mut status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new_from_sve_and_regularizer(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                epsilon,
                lambda,
                0,
                1.0,
                sve,
                regularizer,
                -1,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());
        unsafe { spir_basis_release(basis) };

        // A relative mismatch of 1e-9 is far outside the tolerance and must
        // still be rejected at the same scale.
        let mismatched_lambda = lambda * (1.0 + 1e-9);
        assert!(
            (mismatched_lambda - expected_lambda).abs()
                > 1e-10 * mismatched_lambda.abs().max(expected_lambda.abs())
        );
        let mut status = SPIR_INTERNAL_ERROR;
        let mismatched_kernel = unsafe { spir_logistic_kernel_new(mismatched_lambda, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!mismatched_kernel.is_null());

        let mut status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                epsilon,
                mismatched_kernel,
                sve,
                -1,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert!(basis.is_null());

        let mut status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new_from_sve_and_regularizer(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                epsilon,
                mismatched_lambda,
                0,
                1.0,
                sve,
                regularizer,
                -1,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert!(basis.is_null());

        unsafe { spir_kernel_release(mismatched_kernel) };
        unsafe { spir_funcs_release(regularizer) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_get_default_matsus_ext_capacity_protocol() {
        let beta = 10.0;
        let wmax = 10.0;
        let epsilon = 1e-8;

        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(beta * wmax, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, epsilon, -1, -1, -1, &mut sve_status) };
        assert_eq!(sve_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                wmax,
                epsilon,
                kernel,
                sve,
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_size = 0;
        let status = unsafe { spir_basis_get_size(basis, &mut basis_size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let positive_only = false;
        let fence = true;

        // The count query and a NULL-buffer call report the same count.
        let mut n_total = 0;
        let status = unsafe {
            spir_basis_get_n_default_matsus_ext(
                basis,
                positive_only,
                fence,
                basis_size,
                &mut n_total,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(n_total >= basis_size);

        let mut n_query = -1;
        let status = unsafe {
            spir_basis_get_default_matsus_ext(
                basis,
                positive_only,
                fence,
                basis_size,
                0,
                ptr::null_mut(),
                &mut n_query,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(n_query, n_total);

        // A buffer of exactly n_total elements receives the full point set.
        let expected = unsafe {
            (*basis)
                .default_matsubara_sampling_points_with_mitigate(
                    positive_only,
                    fence,
                    basis_size as usize,
                )
                .unwrap()
        };
        assert_eq!(expected.len(), n_total as usize);
        let mut points = vec![0i64; n_total as usize];
        let mut n_written = -1;
        let status = unsafe {
            spir_basis_get_default_matsus_ext(
                basis,
                positive_only,
                fence,
                basis_size,
                n_total,
                points.as_mut_ptr(),
                &mut n_written,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(n_written, n_total);
        assert_eq!(points, expected);

        // A larger buffer receives the same points; the rest is untouched.
        let sentinel = i64::MIN;
        let mut points = vec![sentinel; n_total as usize + 5];
        let mut n_written = -1;
        let status = unsafe {
            spir_basis_get_default_matsus_ext(
                basis,
                positive_only,
                fence,
                basis_size,
                n_total + 5,
                points.as_mut_ptr(),
                &mut n_written,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(n_written, n_total);
        assert_eq!(&points[..n_total as usize], &expected[..]);
        assert!(points[n_total as usize..].iter().all(|&p| p == sentinel));

        // A buffer one element short is rejected without being written, and
        // the required count is reported.
        let mut points = vec![sentinel; n_total as usize];
        let mut n_required = -1;
        let status = unsafe {
            spir_basis_get_default_matsus_ext(
                basis,
                positive_only,
                fence,
                basis_size,
                n_total - 1,
                points.as_mut_ptr(),
                &mut n_required,
            )
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert_eq!(n_required, n_total);
        assert!(points.iter().all(|&p| p == sentinel));

        // Invalid arguments leave n_points_total untouched.
        for (size, capacity) in [(-1, n_total), (basis_size, -1)] {
            let mut n_untouched = -7;
            let status = unsafe {
                spir_basis_get_default_matsus_ext(
                    basis,
                    positive_only,
                    fence,
                    size,
                    capacity,
                    points.as_mut_ptr(),
                    &mut n_untouched,
                )
            };
            assert_eq!(status, SPIR_INVALID_ARGUMENT);
            assert_eq!(n_untouched, -7);
        }
        let mut n_untouched = -7;
        let status = unsafe {
            spir_basis_get_n_default_matsus_ext(basis, positive_only, fence, -1, &mut n_untouched)
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert_eq!(n_untouched, -7);
        let status = unsafe {
            spir_basis_get_default_matsus_ext(
                basis,
                positive_only,
                fence,
                basis_size,
                n_total,
                points.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        let status = unsafe {
            spir_basis_get_default_matsus_ext(
                ptr::null(),
                positive_only,
                fence,
                basis_size,
                n_total,
                points.as_mut_ptr(),
                &mut n_untouched,
            )
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert_eq!(n_untouched, -7);

        unsafe {
            spir_basis_release(basis);
            spir_sve_result_release(sve);
            spir_kernel_release(kernel);
        }
    }

    /// Regression test for sparse-ir-rs#268: points for a basis size larger
    /// than the basis (the augmented-basis case) must be returned in full,
    /// independent of the buffer length.
    #[test]
    fn test_get_default_matsus_ext_basis_size_exceeds_basis() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_BOSONIC,
                10.0,
                1.0,
                1e-6,
                kernel,
                ptr::null(),
                -1,
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);

        let mut size = 0;
        let status = unsafe { spir_basis_get_size(basis, &mut size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(size, 10);

        // Point sets from the reproduction in sparse-ir-rs#268 (basis size 12).
        let cases: [(bool, &[i64]); 2] = [
            (false, &[-38, -12, -8, -6, -4, -2, 0, 2, 4, 6, 8, 12, 38]),
            (true, &[0, 2, 4, 6, 8, 12, 38]),
        ];
        for (positive_only, expected) in cases {
            let mut n_total = 0;
            let status = unsafe {
                spir_basis_get_n_default_matsus_ext(basis, positive_only, false, 12, &mut n_total)
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert_eq!(n_total as usize, expected.len());

            let mut points = vec![0i64; n_total as usize];
            let mut n_written = 0;
            let status = unsafe {
                spir_basis_get_default_matsus_ext(
                    basis,
                    positive_only,
                    false,
                    12,
                    n_total,
                    points.as_mut_ptr(),
                    &mut n_written,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert_eq!(n_written, n_total);
            assert_eq!(points, expected);
        }

        unsafe {
            spir_basis_release(basis);
            spir_kernel_release(kernel);
        }
    }

    /// The status of each invalid argument, and that a failing call leaves
    /// the caller's buffers alone
    #[test]
    fn test_basis_invalid_arguments() {
        use crate::spir_funcs_from_piecewise_legendre;

        let (beta, omega_max, epsilon) = (10.0, 1.0, 1e-6);
        let lambda = beta * omega_max;

        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(lambda, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let sve = unsafe { spir_sve_result_new(kernel, epsilon, -1, -1, -1, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let (reg_segments, reg_coeffs) = ([-omega_max, omega_max], [1.0]);
        let regularizer = unsafe {
            spir_funcs_from_piecewise_legendre(
                reg_segments.as_ptr(),
                1,
                reg_coeffs.as_ptr(),
                1,
                0,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Constructors: NULL status gives NULL; invalid parameters report SPIR_INVALID_ARGUMENT
        assert!(
            unsafe {
                spir_basis_new(
                    SPIR_STATISTICS_FERMIONIC,
                    beta,
                    omega_max,
                    epsilon,
                    kernel,
                    ptr::null(),
                    -1,
                    ptr::null_mut(),
                )
            }
            .is_null()
        );
        assert!(
            unsafe {
                spir_basis_new_from_sve_and_regularizer(
                    SPIR_STATISTICS_FERMIONIC,
                    beta,
                    omega_max,
                    epsilon,
                    lambda,
                    0,
                    1.0,
                    sve,
                    regularizer,
                    -1,
                    ptr::null_mut(),
                )
            }
            .is_null()
        );

        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_basis_new(
                    SPIR_STATISTICS_FERMIONIC,
                    f64::NAN,
                    omega_max,
                    epsilon,
                    kernel,
                    ptr::null(),
                    -1,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_basis_new(
                    SPIR_STATISTICS_FERMIONIC,
                    beta,
                    omega_max,
                    epsilon,
                    ptr::null(),
                    ptr::null(),
                    -1,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_basis_new_from_sve_and_regularizer(
                    SPIR_STATISTICS_FERMIONIC,
                    beta,
                    omega_max,
                    epsilon,
                    lambda,
                    2,
                    1.0,
                    sve,
                    regularizer,
                    -1,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        // Build a valid basis for accessor checks
        status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                epsilon,
                kernel,
                sve,
                -1,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());

        // Lifecycle helpers with NULL
        assert_eq!(unsafe { spir_basis_is_assigned(ptr::null()) }, 0);
        assert!(unsafe { spir_basis_clone(ptr::null()) }.is_null());
        unsafe { spir_basis_release(ptr::null_mut()) };

        // Scalar accessors: NULL handle or NULL output leaves sentinel untouched
        let mut n = 7;
        assert_eq!(
            unsafe { spir_basis_get_size(ptr::null(), &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_size(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_stats(ptr::null(), &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_stats(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_taus(ptr::null(), &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_taus(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_matsus(ptr::null(), true, &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_matsus(basis, true, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_ws(ptr::null(), &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_ws(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_matsus_ext(ptr::null(), false, false, 4, &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_matsus_ext(basis, false, false, 4, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_n_default_matsus_ext(basis, false, false, -1, &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(n, 7);

        // Slice accessors: NULL handle or NULL output leaves sentinel untouched
        let mut fbuf = [-1.0; 16];
        let mut ibuf = [-9_i64; 16];
        assert_eq!(
            unsafe { spir_basis_get_svals(ptr::null(), fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_svals(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_singular_values(ptr::null(), fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_singular_values(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_taus(ptr::null(), fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_taus(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_ws(ptr::null(), fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_ws(basis, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_matsus(ptr::null(), true, ibuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_matsus(basis, true, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_taus_ext(ptr::null(), 4, fbuf.as_mut_ptr(), &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_taus_ext(basis, 4, ptr::null_mut(), &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_basis_get_default_taus_ext(basis, 4, fbuf.as_mut_ptr(), ptr::null_mut())
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_basis_get_default_taus_ext(basis, -1, fbuf.as_mut_ptr(), &mut n) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(n, 7);
        assert!(fbuf.iter().all(|&x| x == -1.0));
        assert!(ibuf.iter().all(|&x| x == -9));

        // spir_basis_get_default_matsus_ext: invalid args and too-short buffer leave buffer unwritten
        let mut basis_size = 0;
        assert_eq!(
            unsafe { spir_basis_get_size(basis, &mut basis_size) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut required = 0;
        assert_eq!(
            unsafe {
                spir_basis_get_n_default_matsus_ext(basis, false, false, basis_size, &mut required)
            },
            SPIR_COMPUTATION_SUCCESS
        );
        assert!(required > 1);

        let mut short_buf = vec![-9_i64; required as usize];
        let mut out_count = 7;
        assert_eq!(
            unsafe {
                spir_basis_get_default_matsus_ext(
                    ptr::null(),
                    false,
                    false,
                    basis_size,
                    required,
                    short_buf.as_mut_ptr(),
                    &mut out_count,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_basis_get_default_matsus_ext(
                    basis,
                    false,
                    false,
                    basis_size,
                    required,
                    short_buf.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_basis_get_default_matsus_ext(
                    basis,
                    false,
                    false,
                    -1,
                    required,
                    short_buf.as_mut_ptr(),
                    &mut out_count,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_basis_get_default_matsus_ext(
                    basis,
                    false,
                    false,
                    basis_size,
                    -1,
                    short_buf.as_mut_ptr(),
                    &mut out_count,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(out_count, 7);
        assert!(short_buf.iter().all(|&x| x == -9));

        // Too-short capacity reports the required count and leaves `short_buf` untouched
        assert_eq!(
            unsafe {
                spir_basis_get_default_matsus_ext(
                    basis,
                    false,
                    false,
                    basis_size,
                    required - 1,
                    short_buf.as_mut_ptr(),
                    &mut out_count,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(out_count, required);
        assert!(short_buf.iter().all(|&x| x == -9));

        // Funcs getters: NULL status returns NULL; NULL basis returns NULL with SPIR_INVALID_ARGUMENT
        type FuncsGetter =
            unsafe extern "C" fn(*const spir_basis, *mut StatusCode) -> *mut spir_funcs;
        let getters: [FuncsGetter; 4] = [
            spir_basis_get_u,
            spir_basis_get_v,
            spir_basis_get_uhat,
            spir_basis_get_uhat_full,
        ];
        for getter in getters {
            assert!(unsafe { getter(basis, ptr::null_mut()) }.is_null());
            let mut s = SPIR_INTERNAL_ERROR;
            assert!(unsafe { getter(ptr::null(), &mut s) }.is_null());
            assert_eq!(s, SPIR_INVALID_ARGUMENT);
        }

        unsafe { spir_basis_release(basis) };
        unsafe { spir_funcs_release(regularizer) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    fn assert_f64_bits_eq(lhs: &[f64], rhs: &[f64], ctx: &str) {
        assert_eq!(lhs.len(), rhs.len(), "{ctx}: length mismatch");
        for (i, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx}[{i}]: {a:?} ({:#018x}) != {b:?} ({:#018x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    #[test]
    fn test_basis_new_threadpool_matches_serial_bitwise() {
        use crate::funcs::spir_funcs_eval;
        use crate::threadpool::{spir_threadpool_destroy, spir_threadpool_new};

        let mut status = SPIR_INTERNAL_ERROR;
        let pool = unsafe { spir_threadpool_new(4, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!pool.is_null());

        let beta = 10.0;
        let omega_max = 10.0;
        let epsilon = 1e-10;
        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(beta * omega_max, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        for stats in [SPIR_STATISTICS_FERMIONIC, SPIR_STATISTICS_BOSONIC] {
            let mut status = SPIR_INTERNAL_ERROR;
            let serial = unsafe {
                spir_basis_new(
                    stats,
                    beta,
                    omega_max,
                    epsilon,
                    kernel,
                    ptr::null(),
                    -1,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(!serial.is_null());

            let mut status = SPIR_INTERNAL_ERROR;
            let pooled = unsafe {
                spir_basis_new_threadpool(
                    stats,
                    beta,
                    omega_max,
                    epsilon,
                    kernel,
                    ptr::null(),
                    -1,
                    pool,
                    4,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(!pooled.is_null());

            let mut serial_size = 0;
            let mut pooled_size = 0;
            assert_eq!(
                unsafe { spir_basis_get_size(serial, &mut serial_size) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(
                unsafe { spir_basis_get_size(pooled, &mut pooled_size) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(serial_size, pooled_size);
            assert!(serial_size > 0);

            let mut serial_svals = vec![0.0_f64; serial_size as usize];
            let mut pooled_svals = vec![0.0_f64; pooled_size as usize];
            assert_eq!(
                unsafe { spir_basis_get_svals(serial, serial_svals.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(
                unsafe { spir_basis_get_svals(pooled, pooled_svals.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_f64_bits_eq(
                &serial_svals,
                &pooled_svals,
                &format!("basis svals stats={stats}"),
            );

            // Compare default tau sampling points bitwise.
            let mut n_taus_s = 0;
            let mut n_taus_p = 0;
            assert_eq!(
                unsafe { spir_basis_get_n_default_taus(serial, &mut n_taus_s) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(
                unsafe { spir_basis_get_n_default_taus(pooled, &mut n_taus_p) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(n_taus_s, n_taus_p);
            let mut taus_s = vec![0.0_f64; n_taus_s as usize];
            let mut taus_p = vec![0.0_f64; n_taus_p as usize];
            assert_eq!(
                unsafe { spir_basis_get_default_taus(serial, taus_s.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(
                unsafe { spir_basis_get_default_taus(pooled, taus_p.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_f64_bits_eq(&taus_s, &taus_p, &format!("basis taus stats={stats}"));

            // Compare u(tau) and v(omega) evaluations bitwise.
            let mut s1 = SPIR_INTERNAL_ERROR;
            let mut s2 = SPIR_INTERNAL_ERROR;
            let u_s = unsafe { spir_basis_get_u(serial, &mut s1) };
            let u_p = unsafe { spir_basis_get_u(pooled, &mut s2) };
            assert_eq!(s1, SPIR_COMPUTATION_SUCCESS);
            assert_eq!(s2, SPIR_COMPUTATION_SUCCESS);
            let mut eval_s = vec![0.0_f64; serial_size as usize];
            let mut eval_p = vec![0.0_f64; pooled_size as usize];
            for tau in [0.0, 0.25 * beta, 0.5 * beta, 0.9 * beta, beta] {
                assert_eq!(
                    unsafe { spir_funcs_eval(u_s, tau, eval_s.as_mut_ptr()) },
                    SPIR_COMPUTATION_SUCCESS
                );
                assert_eq!(
                    unsafe { spir_funcs_eval(u_p, tau, eval_p.as_mut_ptr()) },
                    SPIR_COMPUTATION_SUCCESS
                );
                assert_f64_bits_eq(&eval_s, &eval_p, &format!("basis u({tau}) stats={stats}"));
            }
            unsafe { spir_funcs_release(u_p) };
            unsafe { spir_funcs_release(u_s) };

            let v_s = unsafe { spir_basis_get_v(serial, &mut s1) };
            let v_p = unsafe { spir_basis_get_v(pooled, &mut s2) };
            assert_eq!(s1, SPIR_COMPUTATION_SUCCESS);
            assert_eq!(s2, SPIR_COMPUTATION_SUCCESS);
            for omega in [
                -omega_max,
                -0.3 * omega_max,
                0.0,
                0.7 * omega_max,
                omega_max,
            ] {
                assert_eq!(
                    unsafe { spir_funcs_eval(v_s, omega, eval_s.as_mut_ptr()) },
                    SPIR_COMPUTATION_SUCCESS
                );
                assert_eq!(
                    unsafe { spir_funcs_eval(v_p, omega, eval_p.as_mut_ptr()) },
                    SPIR_COMPUTATION_SUCCESS
                );
                assert_f64_bits_eq(&eval_s, &eval_p, &format!("basis v({omega}) stats={stats}"));
            }
            unsafe { spir_funcs_release(v_p) };
            unsafe { spir_funcs_release(v_s) };

            unsafe { spir_basis_release(pooled) };
            unsafe { spir_basis_release(serial) };
        }

        // Also test passing a precomputed SVE to spir_basis_new_threadpool.
        let mut status = SPIR_INTERNAL_ERROR;
        let sve = unsafe {
            spir_sve_result_new_threadpool(kernel, 1e-6, -1, -1, -1, pool, 4, &mut status)
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let basis_from_sve = unsafe {
            spir_basis_new_threadpool(
                SPIR_STATISTICS_FERMIONIC,
                beta,
                omega_max,
                1e-6,
                kernel,
                sve,
                -1,
                pool,
                4,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis_from_sve.is_null());

        unsafe { spir_basis_release(basis_from_sve) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
        unsafe { spir_threadpool_destroy(pool) };
    }

    #[test]
    fn test_basis_new_threadpool_rejects_invalid_args() {
        use crate::threadpool::{
            MAX_THREADPOOL_THREADS, spir_threadpool_destroy, spir_threadpool_new,
        };

        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let sve = unsafe { spir_sve_result_new(kernel, 1e-6, -1, -1, -1, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let pool = unsafe { spir_threadpool_new(4, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Test both with sve = NULL and with precomputed sve: pool/budget must always be validated.
        for sve_ptr in [ptr::null(), sve as *const spir_sve_result] {
            let mut status = SPIR_COMPUTATION_SUCCESS;
            assert!(
                unsafe {
                    spir_basis_new_threadpool(
                        SPIR_STATISTICS_FERMIONIC,
                        10.0,
                        1.0,
                        1e-6,
                        kernel,
                        sve_ptr,
                        -1,
                        ptr::null(),
                        4,
                        &mut status,
                    )
                }
                .is_null()
            );
            assert_eq!(status, SPIR_INVALID_ARGUMENT);

            for bad in [
                0,
                -1,
                libc::c_int::MIN,
                (MAX_THREADPOOL_THREADS as libc::c_int) + 1,
                libc::c_int::MAX,
            ] {
                let mut status = SPIR_COMPUTATION_SUCCESS;
                assert!(
                    unsafe {
                        spir_basis_new_threadpool(
                            SPIR_STATISTICS_FERMIONIC,
                            10.0,
                            1.0,
                            1e-6,
                            kernel,
                            sve_ptr,
                            -1,
                            pool,
                            bad,
                            &mut status,
                        )
                    }
                    .is_null(),
                    "expected NULL for num_threads={bad}"
                );
                assert_eq!(
                    status, SPIR_INVALID_ARGUMENT,
                    "expected SPIR_INVALID_ARGUMENT for num_threads={bad}"
                );
            }
        }

        // NULL status returns NULL without crashing.
        assert!(
            unsafe {
                spir_basis_new_threadpool(
                    SPIR_STATISTICS_FERMIONIC,
                    10.0,
                    1.0,
                    1e-6,
                    kernel,
                    ptr::null(),
                    -1,
                    pool,
                    4,
                    ptr::null_mut(),
                )
            }
            .is_null()
        );

        unsafe { spir_threadpool_destroy(pool) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }
}
