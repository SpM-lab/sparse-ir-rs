//! SVE result API
//!
//! Functions for computing and manipulating Singular Value Expansion (SVE) results.

use sparse_ir::sve::{SVEOptions, TworkType, compute_sve_with_exec};
use sparse_ir::threadteam::Exec;

use crate::ffi::{Out, new_handle, obj, status_call, write_slice};
use crate::status::status_from;
use crate::threadpool::spir_threadpool;
use crate::types::{spir_kernel, spir_sve_result};
use crate::utils::checked_len;
use crate::{SPIR_INTERNAL_ERROR, SPIR_INVALID_ARGUMENT, SPIR_INVALID_DIMENSION, StatusCode};

/// Manual release function (replaces macro-generated one)
///
/// # Safety
/// `sve` must be NULL or an owned `spir_sve_result` handle not yet released and
/// not used after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_release(sve: *mut spir_sve_result) {
    if !sve.is_null() {
        // SAFETY: a non-null `sve` is a handle boxed by this library and
        // released at most once by the caller; dropping it frees the inner
        // SVEResult.
        drop(unsafe { Box::from_raw(sve) });
    }
}

/// Manual clone function (replaces macro-generated one)
///
/// # Safety
/// `src` must be NULL or a live `spir_sve_result` handle. The returned handle
/// must be freed with `spir_sve_result_release()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_clone(
    src: *const spir_sve_result,
) -> *mut spir_sve_result {
    let result = crate::ffi_call(|| {
        // SAFETY: `src` is null or, by the C contract, an aligned live SVE
        // result handle.
        let src = unsafe { obj(src) }.ok()?;
        Some(Box::into_raw(Box::new(src.clone())))
    });
    result.ok().flatten().unwrap_or(std::ptr::null_mut())
}

/// Check if the SVE result pointer is non-null.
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
pub unsafe extern "C" fn spir_sve_result_is_assigned(obj: *const spir_sve_result) -> i32 {
    if obj.is_null() { 0 } else { 1 }
}

/// Shared implementation of `spir_sve_result_new` and `spir_sve_result_new_threadpool`.
fn sve_result_new_with_exec(
    k: *const spir_kernel,
    epsilon: f64,
    twork: libc::c_int,
    exec: Exec<'_>,
) -> Result<spir_sve_result, StatusCode> {
    // SAFETY: `k` is null or, by the C contract, an aligned live kernel
    // handle.
    let kernel = unsafe { obj(k)? };

    // Convert twork
    let twork_type = match twork {
        0 => TworkType::Float64,
        1 => TworkType::Float64X2,
        -1 => TworkType::Auto,
        _ => return Err(SPIR_INVALID_ARGUMENT),
    };

    if crate::is_debug_enabled() {
        eprintln!(
            "[SPARSEIR DEBUG] spir_sve_result_new: called with epsilon={}, twork={}, kernel_ptr={:p}",
            epsilon, twork, k
        );
        std::io::Write::flush(&mut std::io::stderr()).ok();
    }

    // cutoff = default selects 2 * machine epsilon of the working precision,
    // matching `compute_sve(kernel, Some(epsilon), None, None, twork_type)`.
    let options = SVEOptions::new().epsilon(epsilon).twork(twork_type);

    // Dispatch based on kernel type
    let computed = if let Some(logistic) = kernel.as_logistic() {
        debug_println!("spir_sve_result_new: computing SVE for LogisticKernel");
        compute_sve_with_exec(**logistic, &options, exec)
    } else if let Some(reg_bose) = kernel.as_regularized_bose() {
        debug_println!("spir_sve_result_new: computing SVE for RegularizedBoseKernel");
        compute_sve_with_exec(**reg_bose, &options, exec)
    } else {
        debug_eprintln!("spir_sve_result_new: Unknown kernel type");
        return Err(SPIR_INTERNAL_ERROR);
    };
    let sve_result = computed.map_err(|e| {
        debug_eprintln!("spir_sve_result_new: {e}");
        status_from(&e)
    })?;

    debug_println!("spir_sve_result_new: SVE computation completed, creating wrapper");
    let sve_wrapper = spir_sve_result::new(sve_result);
    debug_println!("spir_sve_result_new: wrapper created successfully");
    Ok(sve_wrapper)
}

/// Compute Singular Value Expansion (SVE) of a kernel (libsparseir compatible)
///
/// # Arguments
/// * `k` - Kernel object
/// * `epsilon` - Accuracy target for the basis
/// * `lmax` - Maximum number of Legendre polynomials (currently ignored, auto-determined)
/// * `n_gauss` - Number of Gauss points for integration (currently ignored, auto-determined)
/// * `Twork` - Working precision: 0=Float64, 1=Float64x2, -1=Auto
/// * `status` - Pointer to store status code
///
/// # Returns
/// * Pointer to SVE result, or NULL on failure
/// * Status code:
///   - `SPIR_COMPUTATION_SUCCESS` (0) on success
///   - `SPIR_INVALID_ARGUMENT` (-6) if `k` is NULL, `epsilon` is not
///     positive and finite or is 1 or more, `Twork` is invalid, or the
///     discretized kernel has a NaN or infinite entry (e.g. a
///     `RegularizedBoseKernel` whose lambda is so small that 1/lambda
///     overflows)
///   - `SPIR_INTERNAL_ERROR` (-7) if an SVD does not converge or an internal
///     panic occurs
///
/// # Safety
/// The caller must ensure `status` is a valid pointer.
///
/// # Note
/// Parameters `lmax` and `n_gauss` are accepted for libsparseir compatibility but
/// currently ignored. The Rust implementation automatically determines optimal values.
/// The singular value truncation cutoff is automatically set to 2 * machine epsilon
/// of the working precision (about 4.44e-16 for Float64 and 4.93e-32 for Float64x2),
/// as in libsparseir: singular values smaller than this cutoff times the largest
/// singular value are discarded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_new(
    k: *const spir_kernel,
    epsilon: f64,
    _lmax: libc::c_int,
    _n_gauss: libc::c_int,
    twork: libc::c_int,
    status: *mut StatusCode,
) -> *mut spir_sve_result {
    let build = || sve_result_new_with_exec(k, epsilon, twork, Exec::serial());
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Compute Singular Value Expansion (SVE) of a kernel using a caller-owned thread pool
///
/// Identical to `spir_sve_result_new`, except its parallel regions run on `pool`
/// with up to `num_threads` threads instead of running sequentially on the
/// calling thread. Every output value is computed by the same operations
/// regardless of thread count, so the result is bitwise identical to
/// `spir_sve_result_new`.
///
/// # Arguments
/// * `k` - Kernel object
/// * `epsilon` - Accuracy target for the basis
/// * `_lmax` - Maximum number of Legendre polynomials (currently ignored, auto-determined)
/// * `_n_gauss` - Number of Gauss points for integration (currently ignored, auto-determined)
/// * `twork` - Working precision: 0=Float64, 1=Float64x2, -1=Auto
/// * `pool` - Thread pool handle created by `spir_threadpool_new` (must not be NULL)
/// * `num_threads` - Thread budget for this call (must be in `1..=1024`; budgets
///   larger than the pool's worker count are clamped to the pool's width)
/// * `status` - Pointer to store status code
///
/// # Returns
/// * Pointer to SVE result, or NULL on failure
/// * Status code:
///   - `SPIR_COMPUTATION_SUCCESS` (0) on success
///   - `SPIR_INVALID_ARGUMENT` (-6) if `k` or `pool` is NULL, `num_threads` is
///     `<= 0` or `> 1024`, `epsilon` is not positive and finite or is 1 or more,
///     `twork` is invalid, or the discretized kernel has a non-finite entry
///   - `SPIR_INTERNAL_ERROR` (-7) if an SVD does not converge or an internal
///     panic occurs
///
/// # Safety
/// The caller must ensure `status` is a valid pointer and `pool` remains alive
/// for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_new_threadpool(
    k: *const spir_kernel,
    epsilon: f64,
    _lmax: libc::c_int,
    _n_gauss: libc::c_int,
    twork: libc::c_int,
    pool: *const spir_threadpool,
    num_threads: libc::c_int,
    status: *mut StatusCode,
) -> *mut spir_sve_result {
    let build = || {
        // SAFETY: `pool` is null or, by the C contract, an aligned live
        // threadpool handle.
        let pool = unsafe { obj(pool)? };
        let exec = pool.exec(num_threads)?;
        sve_result_new_with_exec(k, epsilon, twork, exec)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Get the number of singular values in an SVE result
///
/// # Arguments
/// * `sve` - SVE result object
/// * `size` - Pointer to store the size
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if sve or size is null
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `sve` must be NULL or a live `spir_sve_result` handle, and `size` must be
/// NULL or aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_get_size(
    sve: *const spir_sve_result,
    size: *mut libc::c_int,
) -> StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // SVE result handle and an aligned writable `c_int`.
        let (s, size) = unsafe { (obj(sve)?, Out::new(size)?) };
        size.write(s.size() as libc::c_int);
        Ok(())
    })
}

/// Truncate an SVE result based on epsilon and max_size
///
/// This function creates a new SVE result containing only the singular values
/// that are larger than `epsilon * s\[0\]`, where `s\[0\]` is the largest singular value.
/// The result can also be limited to a maximum size.
///
/// # Arguments
/// * `sve` - Source SVE result object
/// * `epsilon` - Relative threshold for truncation (singular values < epsilon * s\[0\] are removed)
/// * `max_size` - Maximum number of singular values to keep (-1 for no limit)
/// * `status` - Pointer to store status code
///
/// # Returns
/// * Pointer to new truncated SVE result, or NULL on failure
/// * Status code:
///   - `SPIR_COMPUTATION_SUCCESS` (0) on success
///   - `SPIR_INVALID_ARGUMENT` (-6) if `sve` is NULL, `epsilon` is not
///     finite, negative or 1 or more (0 keeps every singular value), or
///     `max_size` is 0
///   - `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// The caller must ensure `status` is a valid pointer.
/// The returned pointer must be freed with `spir_sve_result_release()`.
///
/// # Example (C)
/// ```c
/// spir_sve_result* sve = spir_sve_result_new(kernel, 1e-10, 0, 0, -1, &status);
///
/// // Truncate to keep only singular values > 1e-8 * s[0], max 50 values
/// spir_sve_result* sve_truncated = spir_sve_result_truncate(sve, 1e-8, 50, &status);
///
/// // Use truncated result...
///
/// spir_sve_result_release(sve_truncated);
/// spir_sve_result_release(sve);
/// ```
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_truncate(
    sve: *const spir_sve_result,
    epsilon: f64,
    max_size: libc::c_int,
    status: *mut StatusCode,
) -> *mut spir_sve_result {
    let build = || {
        // SAFETY: `sve` is null or, by the C contract, an aligned live SVE
        // result handle.
        let sve_ref = unsafe { obj(sve)? };

        // Convert max_size (-1 means no limit)
        let max_size_opt = if max_size < 0 {
            None
        } else {
            Some(max_size as usize)
        };

        // The truncated expansion, whose accuracy is the given epsilon
        let sve_truncated = sve_ref
            .inner()
            .truncate(Some(epsilon), max_size_opt)
            .map_err(|e| status_from(&e))?;

        Ok(spir_sve_result::new(sve_truncated))
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Get singular values from an SVE result
///
/// # Arguments
/// * `sve` - SVE result object
/// * `svals` - Pre-allocated array to store singular values (size must be >= result size)
///
/// # Returns
/// * `SPIR_COMPUTATION_SUCCESS` (0) on success
/// * `SPIR_INVALID_ARGUMENT` (-6) if sve or svals is null
/// * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
///
/// # Safety
/// `sve` must be NULL or a live `spir_sve_result` handle, and `svals` must be
/// NULL or aligned and valid for writes of `spir_sve_result_get_size(sve)` `f64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_get_svals(
    sve: *const spir_sve_result,
    svals: *mut f64,
) -> StatusCode {
    status_call(|| {
        // SAFETY: `sve` is null or, by the C contract, an aligned live SVE
        // result handle.
        let s = unsafe { obj(sve)? };
        if svals.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let sval_slice = s.svals();
        // SAFETY: `svals` is non-null (checked above), aligned, non-overlapping
        // with the SVE result's singular values, and holds at least
        // `spir_sve_result_get_size(sve) == sval_slice.len()` doubles (the C contract).
        unsafe { write_slice(svals, sval_slice) };
        Ok(())
    })
}

/// Read and validate the `nx * ny` entries of a matrix passed to the
/// `spir_sve_result_from_matrix*` functions
///
/// # Errors
/// * `SPIR_INVALID_DIMENSION` if the matrix is too large to be addressed
/// * `SPIR_INVALID_ARGUMENT` if an entry is NaN or infinite: the SVD never
///   converges on such a matrix
///
/// # Safety
/// `matrix` must be non-null, aligned, and point to `nx * ny` initialized
/// `f64`s that stay valid for `'a`.
unsafe fn validated_kernel_matrix<'a>(
    matrix: *const f64,
    nx: usize,
    ny: usize,
) -> Result<&'a [f64], StatusCode> {
    let len = checked_len::<f64>(&[nx, ny]).ok_or(SPIR_INVALID_DIMENSION)?;
    // SAFETY: `matrix` is non-null, aligned, and holds `nx * ny` readable
    // elements (caller contract), and `checked_len` bounds the byte size by
    // `isize::MAX`.
    let values = unsafe { std::slice::from_raw_parts(matrix, len) };
    if values.iter().all(|x| x.is_finite()) {
        Ok(values)
    } else {
        Err(SPIR_INVALID_ARGUMENT)
    }
}

/// Read and validate the `n_segments + 1` segment boundaries passed to the
/// `spir_sve_result_from_matrix*` functions
///
/// # Errors
/// * `SPIR_INVALID_DIMENSION` if the array is too large to be addressed
/// * `SPIR_INVALID_ARGUMENT` if a boundary is NaN or infinite, or the
///   boundaries are not strictly increasing
///
/// # Safety
/// `segments` must be non-null, aligned, and point to `n_segments + 1`
/// initialized `f64`s that stay valid for `'a`, and `n_segments` must be
/// positive.
unsafe fn validated_segments<'a>(
    segments: *const f64,
    n_segments: libc::c_int,
) -> Result<&'a [f64], StatusCode> {
    // `n_segments` is positive, so neither the cast nor the `+ 1` overflows.
    let len = n_segments as usize + 1;
    checked_len::<f64>(&[len]).ok_or(SPIR_INVALID_DIMENSION)?;
    // SAFETY: `segments` is non-null, aligned, and holds `len` readable
    // elements (caller contract), and `checked_len` bounds the byte size by
    // `isize::MAX`.
    let segments = unsafe { std::slice::from_raw_parts(segments, len) };
    let finite = segments.iter().all(|s| s.is_finite());
    if finite && segments.windows(2).all(|w| w[0] < w[1]) {
        Ok(segments)
    } else {
        Err(SPIR_INVALID_ARGUMENT)
    }
}

/// Whether `n` rows (or columns) are the Gauss points of `n_segments`
/// segments with `n_gauss` points each
///
/// The weights of those points are removed from the singular vectors, one
/// per row: a matrix of another size would index them out of bounds or
/// leave rows of the polynomials unset.
fn is_gauss_point_count(n: libc::c_int, n_segments: libc::c_int, n_gauss: libc::c_int) -> bool {
    n_segments.checked_mul(n_gauss) == Some(n)
}

/// The double-double number `hi + lo`, normalized: a pair passed in through
/// the C API need not satisfy `hi + lo == hi`.
///
/// # Errors
/// `SPIR_INVALID_ARGUMENT` if the normalized value is not finite: finite
/// parts whose sum overflows (e.g. 1.7e308 + 1.7e308) give hi = Inf and
/// lo = NaN, which the finiteness check of the parts does not catch.
fn df64_from_parts(hi: f64, lo: f64) -> Result<sparse_ir::Df64, StatusCode> {
    let v = sparse_ir::Df64::from(hi) + sparse_ir::Df64::from(lo);
    if v.hi().is_finite() && v.lo().is_finite() {
        Ok(v)
    } else {
        Err(SPIR_INVALID_ARGUMENT)
    }
}

/// Create a SVE result from a discretized kernel matrix
///
/// This function performs singular value expansion (SVE) on a discretized kernel
/// matrix K. The matrix K should already be in the appropriate form (no weight
/// application needed). The function supports both double and DDouble precision
/// based on whether K_low is provided.
///
/// # Arguments
/// * `K_high` - High part of the kernel matrix (required, size: nx * ny,
///   finite entries)
/// * `K_low` - Low part of the kernel matrix (optional, nullptr for double
///   precision; finite entries)
/// * `nx` - Number of rows in the matrix (must be `n_segments_x * n_gauss`,
///   the number of Gauss points of the segments)
/// * `ny` - Number of columns in the matrix (must be `n_segments_y *
///   n_gauss`, the number of Gauss points of the segments)
/// * `order` - Memory layout (SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR)
/// * `segments_x` - X-direction segments (array of boundary points, size:
///   n_segments_x + 1, finite and strictly increasing)
/// * `n_segments_x` - Number of segments in x direction (boundary points - 1)
/// * `segments_y` - Y-direction segments (array of boundary points, size:
///   n_segments_y + 1, finite and strictly increasing)
/// * `n_segments_y` - Number of segments in y direction (boundary points - 1)
/// * `n_gauss` - Number of Gauss points per segment
/// * `epsilon` - Target accuracy
/// * `status` - Pointer to store status code
///
/// # Returns
/// Pointer to SVE result on success, nullptr on failure. If `status` is
/// non-NULL, `*status` is set to:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `K_high`, `segments_x` or `segments_y` is NULL,
///   a size is less than 1, `epsilon` is not positive and finite or is 1 or
///   more, an entry of `K_high` or `K_low` is NaN or infinite or their sum
///   overflows, `order` is not SPIR_ORDER_ROW_MAJOR or
///   SPIR_ORDER_COLUMN_MAJOR, the segments are not finite and strictly
///   increasing, a segment length is not finite or is subnormal, the sum of
///   the ends of a segment overflows, `nx` is not `n_segments_x * n_gauss` or `ny` is not
///   `n_segments_y * n_gauss`, or the matrix has rank 0
/// - SPIR_INVALID_DIMENSION if the matrix is too large to be addressed
/// - SPIR_INTERNAL_ERROR if the SVD fails (e.g. the QR of the matrix
///   overflows) or an internal error occurs
///
/// The arrays are validated before the SVE is computed.
///
/// # Safety
/// `status` must be NULL or aligned and valid for a write of one `StatusCode`.
/// `K_high` (and `K_low` when non-NULL) must be aligned and valid for reads of
/// `nx * ny` `f64`s; `segments_x` and `segments_y` must be aligned and valid
/// for reads of `n_segments_x + 1` and `n_segments_y + 1` `f64`s respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_from_matrix(
    #[allow(non_snake_case)] K_high: *const f64,
    #[allow(non_snake_case)] K_low: *const f64,
    nx: libc::c_int,
    ny: libc::c_int,
    order: libc::c_int,
    segments_x: *const f64,
    n_segments_x: libc::c_int,
    segments_y: *const f64,
    n_segments_y: libc::c_int,
    n_gauss: libc::c_int,
    epsilon: f64,
    status: *mut StatusCode,
) -> *mut spir_sve_result {
    use crate::utils::MemoryOrder;
    use sparse_ir::gauss::legendre;
    use sparse_ir::sve::SVEResult;

    let build = || {
        if K_high.is_null() || segments_x.is_null() || segments_y.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        if nx < 1 || ny < 1 || n_segments_x < 1 || n_segments_y < 1 || n_gauss < 1 {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // epsilon >= 1 is invalid for an SVE; reject it before the SVD
        if epsilon <= 0.0 || epsilon >= 1.0 || !epsilon.is_finite() {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // An unknown memory order is rejected, not read as row-major (#325)
        let memory_order = MemoryOrder::from_c_int(order).map_err(|()| SPIR_INVALID_ARGUMENT)?;

        // Read and validate every array before computing anything: the SVD never
        // converges on a NaN or an infinity (it iterated forever before the TSVD
        // bounded its iteration). The sizes are positive (checked above).
        // Note: n_segments_x is the number of segments (boundary points - 1),
        // matching C++ API behavior: C++ uses segments_x[0..n_segments_x] (n_segments_x + 1 elements)
        let (nx_u, ny_u) = (nx as usize, ny as usize);
        // SAFETY: `K_high`, `segments_x`, and `segments_y` are non-null (checked
        // above), `K_low` is checked below, all sizes are positive, and by the C
        // contract each pointer is aligned and holds the documented number of
        // readable doubles.
        let (k_high_slice, k_low_slice, segs_x_slice, segs_y_slice) = unsafe {
            (
                validated_kernel_matrix(K_high, nx_u, ny_u)?,
                if K_low.is_null() {
                    None
                } else {
                    Some(validated_kernel_matrix(K_low, nx_u, ny_u)?)
                },
                validated_segments(segments_x, n_segments_x)?,
                validated_segments(segments_y, n_segments_y)?,
            )
        };

        // The rows and columns must be the Gauss points of the segments; check
        // it before the SVD.
        if !is_gauss_point_count(nx, n_segments_x, n_gauss)
            || !is_gauss_point_count(ny, n_segments_y, n_gauss)
        {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // Reconstruct Gauss rules
        let rule_base_dd = legendre::<sparse_ir::Df64>(n_gauss as usize);

        // DDouble precision if K_low is provided
        if let Some(k_low_slice) = k_low_slice {
            // DDouble precision path
            use sparse_ir::Df64;

            // Convert segments to DDouble
            let segs_x_dd: Vec<Df64> = segs_x_slice.iter().map(|&x| Df64::from(x)).collect();
            let segs_y_dd: Vec<Df64> = segs_y_slice.iter().map(|&y| Df64::from(y)).collect();

            // Create piecewise Gauss rules
            let gauss_x_dd = rule_base_dd
                .piecewise(&segs_x_dd)
                .map_err(|e| status_from(&e))?;
            let gauss_y_dd = rule_base_dd
                .piecewise(&segs_y_dd)
                .map_err(|e| status_from(&e))?;

            // Convert matrix from C array to a Mat
            let mut matrix = sparse_ir::matrix::Mat::<Df64>::from_elem(
                [nx as usize, ny as usize],
                Df64::new(0.0),
            );

            match memory_order {
                MemoryOrder::RowMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = i * (ny as usize) + j;
                            matrix[[i, j]] = df64_from_parts(k_high_slice[idx], k_low_slice[idx])?;
                        }
                    }
                }
                MemoryOrder::ColumnMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = j * (nx as usize) + i;
                            matrix[[i, j]] = df64_from_parts(k_high_slice[idx], k_low_slice[idx])?;
                        }
                    }
                }
            }

            let sve_result = SVEResult::from_discretized_matrix(
                &matrix,
                &gauss_x_dd,
                &gauss_y_dd,
                segs_x_slice,
                segs_y_slice,
                n_gauss as usize,
                epsilon,
            )
            .map_err(|e| status_from(&e))?;

            Ok(spir_sve_result::new(sve_result))
        } else {
            // Double precision path
            // Convert matrix from C array to a Mat
            let mut matrix = sparse_ir::matrix::Mat::<f64>::zeros([nx as usize, ny as usize]);

            match memory_order {
                MemoryOrder::RowMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = i * (ny as usize) + j;
                            matrix[[i, j]] = k_high_slice[idx];
                        }
                    }
                }
                MemoryOrder::ColumnMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = j * (nx as usize) + i;
                            matrix[[i, j]] = k_high_slice[idx];
                        }
                    }
                }
            }

            // Reconstruct Gauss rules for weight removal
            let gauss_rule_f64 = legendre::<f64>(n_gauss as usize);
            let gauss_x = gauss_rule_f64
                .piecewise(segs_x_slice)
                .map_err(|e| status_from(&e))?;
            let gauss_y = gauss_rule_f64
                .piecewise(segs_y_slice)
                .map_err(|e| status_from(&e))?;

            let sve_result = SVEResult::from_discretized_matrix(
                &matrix,
                &gauss_x,
                &gauss_y,
                segs_x_slice,
                segs_y_slice,
                n_gauss as usize,
                epsilon,
            )
            .map_err(|e| status_from(&e))?;

            Ok(spir_sve_result::new(sve_result))
        }
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Create a SVE result from centrosymmetric discretized kernel matrices
///
/// This function performs singular value expansion (SVE) on centrosymmetric
/// discretized kernel matrices using even/odd symmetry decomposition. The matrices
/// K_even and K_odd should already be in the appropriate form (no weight
/// application needed). The function supports both double and DDouble precision
/// based on whether K_low is provided.
///
/// # Arguments
/// * `K_even_high` - High part of the even-symmetry kernel matrix (required,
///   size: nx * ny, finite entries)
/// * `K_even_low` - Low part of the even-symmetry kernel matrix (optional,
///   nullptr for double precision; finite entries)
/// * `K_odd_high` - High part of the odd-symmetry kernel matrix (required,
///   size: nx * ny, finite entries)
/// * `K_odd_low` - Low part of the odd-symmetry kernel matrix (optional,
///   nullptr for double precision; finite entries)
/// * `nx` - Number of rows in the matrix (must be `n_segments_x * n_gauss`,
///   the number of Gauss points of the segments on [0, xmax])
/// * `ny` - Number of columns in the matrix (must be `n_segments_y *
///   n_gauss`, the number of Gauss points of the segments on [0, ymax])
/// * `order` - Memory layout (SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR)
/// * `segments_x` - X-direction segments on the half domain (array of
///   boundary points, size: n_segments_x + 1, finite and strictly
///   increasing, starting at 0)
/// * `n_segments_x` - Number of segments in x direction (boundary points - 1)
/// * `segments_y` - Y-direction segments on the half domain (array of
///   boundary points, size: n_segments_y + 1, finite and strictly
///   increasing, starting at 0)
/// * `n_segments_y` - Number of segments in y direction (boundary points - 1)
/// * `n_gauss` - Number of Gauss points per segment
/// * `epsilon` - Target accuracy
/// * `status` - Pointer to store status code
///
/// # Returns
/// Pointer to SVE result on success, nullptr on failure. If `status` is
/// non-NULL, `*status` is set to:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `K_even_high`, `K_odd_high`, `segments_x` or
///   `segments_y` is NULL, a size is less than 1, `epsilon` is not positive
///   and finite or is 1 or more, an entry of a matrix that is read is NaN or
///   infinite or the sum of a high and a low entry overflows, `order` is not
///   SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR, the segments are not
///   finite and strictly increasing, the segments do not start at 0,
///   a segment length is not finite or is subnormal, the sum of the ends of
///   a segment overflows, `nx` is not `n_segments_x * n_gauss` or `ny` is
///   not `n_segments_y * n_gauss`, or both matrices have rank 0
/// - SPIR_INVALID_DIMENSION if the matrices are too large to be addressed
/// - SPIR_INTERNAL_ERROR if an SVD fails (e.g. the QR of a matrix overflows)
///   or an internal error occurs
///
/// The low parts are read only if both are non-NULL. The arrays are validated
/// before the SVE is computed.
///
/// # Safety
/// `status` must be NULL or aligned and valid for a write of one `StatusCode`.
/// `K_even_high` and `K_odd_high` (and `K_even_low`/`K_odd_low` when both are
/// non-NULL) must be aligned and valid for reads of `nx * ny` `f64`s;
/// `segments_x` and `segments_y` must be aligned and valid for reads of
/// `n_segments_x + 1` and `n_segments_y + 1` `f64`s respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_sve_result_from_matrix_centrosymmetric(
    #[allow(non_snake_case)] K_even_high: *const f64,
    #[allow(non_snake_case)] K_even_low: *const f64,
    #[allow(non_snake_case)] K_odd_high: *const f64,
    #[allow(non_snake_case)] K_odd_low: *const f64,
    nx: libc::c_int,
    ny: libc::c_int,
    order: libc::c_int,
    segments_x: *const f64,
    n_segments_x: libc::c_int,
    segments_y: *const f64,
    n_segments_y: libc::c_int,
    n_gauss: libc::c_int,
    epsilon: f64,
    status: *mut StatusCode,
) -> *mut spir_sve_result {
    use crate::utils::MemoryOrder;
    use sparse_ir::gauss::legendre;
    use sparse_ir::sve::SVEResult;

    let build = || {
        if K_even_high.is_null()
            || K_odd_high.is_null()
            || segments_x.is_null()
            || segments_y.is_null()
        {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        if nx < 1 || ny < 1 || n_segments_x < 1 || n_segments_y < 1 || n_gauss < 1 {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // epsilon >= 1 is invalid for an SVE; reject it before the SVD
        if epsilon <= 0.0 || epsilon >= 1.0 || !epsilon.is_finite() {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // An unknown memory order is rejected, not read as row-major (#325)
        let memory_order = MemoryOrder::from_c_int(order).map_err(|()| SPIR_INVALID_ARGUMENT)?;

        // Determine if using DDouble precision
        let use_ddouble = !K_even_low.is_null() && !K_odd_low.is_null();

        // Read and validate every array that is used before computing anything:
        // the SVD never converges on a NaN or an infinity (it iterated forever
        // before the TSVD bounded its iteration). The sizes are positive (checked
        // above).
        // Note: n_segments_x is the number of segments (boundary points - 1),
        // matching C++ API behavior: C++ uses segments_x[0..n_segments_x] (n_segments_x + 1 elements)
        let (nx_u, ny_u) = (nx as usize, ny as usize);
        // SAFETY: `K_even_high`, `K_odd_high`, `segments_x`, and `segments_y`
        // are non-null (checked above), the low parts are read only when both
        // are non-null, all sizes are positive, and by the C contract each
        // pointer is aligned and holds the documented number of readable
        // doubles.
        let (k_even_high, k_odd_high, k_lows, segs_x_slice, segs_y_slice) = unsafe {
            (
                validated_kernel_matrix(K_even_high, nx_u, ny_u)?,
                validated_kernel_matrix(K_odd_high, nx_u, ny_u)?,
                if use_ddouble {
                    Some((
                        validated_kernel_matrix(K_even_low, nx_u, ny_u)?,
                        validated_kernel_matrix(K_odd_low, nx_u, ny_u)?,
                    ))
                } else {
                    None
                },
                validated_segments(segments_x, n_segments_x)?,
                validated_segments(segments_y, n_segments_y)?,
            )
        };

        // The centrosymmetric SVE mirrors [0, xmax] onto [-xmax, xmax]: both
        // segment lists must start at 0. The core checks this too, but only
        // after the SVD; reject it before any work.
        if segs_x_slice[0] != 0.0 || segs_y_slice[0] != 0.0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // The rows and columns must be the Gauss points of the segments; check
        // it before the SVD.
        if !is_gauss_point_count(nx, n_segments_x, n_gauss)
            || !is_gauss_point_count(ny, n_segments_y, n_gauss)
        {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // Get xmax and ymax from segments
        let xmax = segs_x_slice[segs_x_slice.len() - 1];
        let ymax = segs_y_slice[segs_y_slice.len() - 1];

        // Convert segments to f64 for polynomial conversion
        let segs_x_f64: Vec<f64> = segs_x_slice.to_vec();
        let segs_y_f64: Vec<f64> = segs_y_slice.to_vec();
        let gauss_rule_f64 = legendre::<f64>(n_gauss as usize);

        // Reconstruct Gauss rules for weight removal (reduced domain [0, xmax] x [0, ymax])
        let gauss_x = gauss_rule_f64
            .piecewise(&segs_x_f64)
            .map_err(|e| status_from(&e))?;
        let gauss_y = gauss_rule_f64
            .piecewise(&segs_y_f64)
            .map_err(|e| status_from(&e))?;

        // Assemble one symmetry block of the kernel matrix, in the precision
        // the caller asked for: the low parts of a DDouble kernel reach the
        // SVD, they are not narrowed before it (#293).
        let matrix_f64_of = |k_high_slice: &[f64]| -> sparse_ir::matrix::Mat<f64> {
            let mut matrix_f64 = sparse_ir::matrix::Mat::<f64>::zeros([nx as usize, ny as usize]);
            match memory_order {
                MemoryOrder::RowMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = i * (ny as usize) + j;
                            matrix_f64[[i, j]] = k_high_slice[idx];
                        }
                    }
                }
                MemoryOrder::ColumnMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = j * (nx as usize) + i;
                            matrix_f64[[i, j]] = k_high_slice[idx];
                        }
                    }
                }
            }
            matrix_f64
        };
        let matrix_dd_of = |k_high_slice: &[f64],
                            k_low_slice: &[f64]|
         -> Result<sparse_ir::matrix::Mat<sparse_ir::Df64>, StatusCode> {
            use sparse_ir::Df64;
            let mut matrix_dd = sparse_ir::matrix::Mat::<Df64>::from_elem(
                [nx as usize, ny as usize],
                Df64::new(0.0),
            );
            match memory_order {
                MemoryOrder::RowMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = i * (ny as usize) + j;
                            matrix_dd[[i, j]] =
                                df64_from_parts(k_high_slice[idx], k_low_slice[idx])?;
                        }
                    }
                }
                MemoryOrder::ColumnMajor => {
                    for i in 0..(nx as usize) {
                        for j in 0..(ny as usize) {
                            let idx = j * (nx as usize) + i;
                            matrix_dd[[i, j]] =
                                df64_from_parts(k_high_slice[idx], k_low_slice[idx])?;
                        }
                    }
                }
            }
            Ok(matrix_dd)
        };

        let sve_result = if let Some((k_even_low, k_odd_low)) = k_lows {
            // DDouble: the SVD itself runs in Df64
            use sparse_ir::Df64;
            let rule_base_dd = legendre::<Df64>(n_gauss as usize);
            let segs_x_dd: Vec<Df64> = segs_x_slice.iter().map(|&x| Df64::from(x)).collect();
            let segs_y_dd: Vec<Df64> = segs_y_slice.iter().map(|&y| Df64::from(y)).collect();
            let gauss_x_dd = rule_base_dd
                .piecewise(&segs_x_dd)
                .map_err(|e| status_from(&e))?;
            let gauss_y_dd = rule_base_dd
                .piecewise(&segs_y_dd)
                .map_err(|e| status_from(&e))?;
            let even = matrix_dd_of(k_even_high, k_even_low)?;
            let odd = matrix_dd_of(k_odd_high, k_odd_low)?;
            SVEResult::from_discretized_matrices_centrosymmetric(
                &even,
                &odd,
                &gauss_x_dd,
                &gauss_y_dd,
                segs_x_slice,
                segs_y_slice,
                n_gauss as usize,
                xmax,
                ymax,
                epsilon,
            )
            .map_err(|e| status_from(&e))?
        } else {
            let even = matrix_f64_of(k_even_high);
            let odd = matrix_f64_of(k_odd_high);
            SVEResult::from_discretized_matrices_centrosymmetric(
                &even,
                &odd,
                &gauss_x,
                &gauss_y,
                segs_x_slice,
                segs_y_slice,
                n_gauss as usize,
                xmax,
                ymax,
                epsilon,
            )
            .map_err(|e| status_from(&e))?
        };

        Ok(spir_sve_result::new(sve_result))
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

#[cfg(test)]
// RegularizedBoseKernel is deprecated (#273) but tested until it is removed.
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::kernel::*;
    use crate::{
        SPIR_COMPUTATION_SUCCESS, SPIR_INTERNAL_ERROR, SPIR_ORDER_COLUMN_MAJOR,
        SPIR_ORDER_ROW_MAJOR, spir_gauss_legendre_rule_piecewise_double,
    };
    use sparse_ir::sve::compute_sve;
    use std::ptr;

    #[test]
    fn test_sve_result_logistic() {
        // Create kernel
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        // Compute SVE
        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = unsafe {
            spir_sve_result_new(
                kernel,
                1e-6, // epsilon
                -1,   // lmax (auto)
                -1,   // n_gauss (auto)
                -1,   // Twork (auto)
                &mut sve_status,
            )
        };
        assert_eq!(sve_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve.is_null());

        // Get size
        let mut size = 0;
        let status = unsafe { spir_sve_result_get_size(sve, &mut size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(size > 0);
        debug_println!("SVE size: {}", size);

        // Get singular values
        let mut svals = vec![0.0; size as usize];
        let status = unsafe { spir_sve_result_get_svals(sve, svals.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Check singular values are positive and decreasing
        assert!(svals[0] > 0.0);
        for i in 1..svals.len() {
            assert!(svals[i] <= svals[i - 1]);
        }

        // Cleanup
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_sve_result_truncate() {
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };

        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, 1e-6, -1, -1, -1, &mut sve_status) };

        let mut size = 0;
        unsafe { spir_sve_result_get_size(sve, &mut size) };

        // Truncate to half size
        let mut truncate_status = SPIR_INTERNAL_ERROR;
        let sve_truncated =
            unsafe { spir_sve_result_truncate(sve, 1e-4, size / 2, &mut truncate_status) };
        assert_eq!(truncate_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve_truncated.is_null());

        let mut new_size = 0;
        unsafe { spir_sve_result_get_size(sve_truncated, &mut new_size) };
        assert!(new_size <= size / 2);

        unsafe { spir_sve_result_release(sve_truncated) };
        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    /// `spir_sve_result_new` truncates at the documented default cutoff,
    /// 2 * machine epsilon of the working precision (issue #249)
    ///
    /// At these lambdas one singular value lies between one and two machine
    /// epsilons times the largest singular value (see the
    /// `test_default_cutoff_is_two_machine_epsilon_*` tests in sparse-ir), so
    /// the result distinguishes 2 * machine epsilon from machine epsilon.
    #[test]
    fn test_sve_result_new_default_cutoff_is_two_machine_epsilon() {
        use sparse_ir::kernel::{LogisticKernel, RegularizedBoseKernel};
        use sparse_ir::numeric::CustomNumeric;
        use sparse_ir::sve::SVEResult;

        let df64_eps = CustomNumeric::to_f64(<sparse_ir::Df64 as CustomNumeric>::epsilon());
        // (lambda, epsilon, C twork value, TworkType, machine epsilon of the working precision)
        let cases = [
            (1.48, 1e-6, 0, TworkType::Float64, f64::EPSILON),
            (1.37, 1e-10, 1, TworkType::Float64X2, df64_eps),
        ];
        for (lambda, epsilon, twork, twork_type, machine_eps) in cases {
            for bosonic in [false, true] {
                let mut status = SPIR_INTERNAL_ERROR;
                let kernel = if bosonic {
                    unsafe { spir_reg_bose_kernel_new(lambda, &mut status) }
                } else {
                    unsafe { spir_logistic_kernel_new(lambda, &mut status) }
                };
                assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                let reference = |cutoff: f64| -> SVEResult {
                    if bosonic {
                        let k = RegularizedBoseKernel::new(lambda).unwrap();
                        compute_sve(k, Some(epsilon), Some(cutoff), None, twork_type).unwrap()
                    } else {
                        let k = LogisticKernel::new(lambda).unwrap();
                        compute_sve(k, Some(epsilon), Some(cutoff), None, twork_type).unwrap()
                    }
                };

                let mut status = SPIR_INTERNAL_ERROR;
                let sve =
                    unsafe { spir_sve_result_new(kernel, epsilon, -1, -1, twork, &mut status) };
                assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                assert!(!sve.is_null());
                let mut size = 0;
                assert_eq!(
                    unsafe { spir_sve_result_get_size(sve, &mut size) },
                    SPIR_COMPUTATION_SUCCESS
                );
                let mut svals = vec![0.0; size as usize];
                assert_eq!(
                    unsafe { spir_sve_result_get_svals(sve, svals.as_mut_ptr()) },
                    SPIR_COMPUTATION_SUCCESS
                );

                assert_eq!(
                    svals,
                    reference(2.0 * machine_eps).s(),
                    "default cutoff must be 2 * machine epsilon \
                     (lambda={lambda}, twork={twork}, bosonic={bosonic})"
                );
                assert_eq!(
                    reference(machine_eps).s().len(),
                    svals.len() + 1,
                    "precondition: one singular value must lie in [1, 2) machine epsilons \
                     times s[0] (lambda={lambda}, twork={twork}, bosonic={bosonic})"
                );

                unsafe { spir_sve_result_release(sve) };
                unsafe { spir_kernel_release(kernel) };
            }
        }
    }

    #[test]
    fn test_sve_null_pointers() {
        // Null kernel
        let mut status = SPIR_COMPUTATION_SUCCESS;
        let sve = unsafe { spir_sve_result_new(ptr::null(), 1e-6, -1, -1, -1, &mut status) };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert!(sve.is_null());

        // NaN epsilon must not pass the <= 0.0 guard
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);
        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, f64::NAN, -1, -1, -1, &mut sve_status) };
        assert_eq!(sve_status, SPIR_INVALID_ARGUMENT);
        assert!(sve.is_null());
        unsafe { spir_kernel_release(kernel) };

        // Null size pointer
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, 1e-6, -1, -1, -1, &mut sve_status) };

        let status = unsafe { spir_sve_result_get_size(sve, ptr::null_mut()) };
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        unsafe { spir_sve_result_release(sve) };
        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_sve_result_from_matrix() {
        let lambda = 10.0;
        let epsilon = 1e-8;

        // Create kernel and get SVE hints
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(lambda, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        // Get SVE hints
        let mut n_gauss = 0;
        let status = unsafe { spir_kernel_get_sve_hints_ngauss(kernel, epsilon, &mut n_gauss) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut n_segments_x = 0;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_x(
                kernel,
                epsilon,
                ptr::null_mut(),
                &mut n_segments_x,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut n_segments_y = 0;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_y(
                kernel,
                epsilon,
                ptr::null_mut(),
                &mut n_segments_y,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Get segments
        let mut segments_x = vec![0.0; (n_segments_x + 1) as usize];
        let mut n_segments_x_out = n_segments_x + 1;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_x(
                kernel,
                epsilon,
                segments_x.as_mut_ptr(),
                &mut n_segments_x_out,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut segments_y = vec![0.0; (n_segments_y + 1) as usize];
        let mut n_segments_y_out = n_segments_y + 1;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_y(
                kernel,
                epsilon,
                segments_y.as_mut_ptr(),
                &mut n_segments_y_out,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        assert_eq!(segments_x.len(), (n_segments_x + 1) as usize);
        assert_eq!(segments_y.len(), (n_segments_y + 1) as usize);
        // Get Gauss points and weights
        // Note: n_segments_x and n_segments_y are the number of segments, which
        // is what spir_gauss_legendre_rule_piecewise_double expects; the arrays
        // of boundaries hold one more entry than that.
        let nx = n_gauss * (n_segments_x);
        let ny = n_gauss * (n_segments_y);
        let mut x = vec![0.0; nx as usize];
        let mut w_x = vec![0.0; nx as usize];
        let mut y = vec![0.0; ny as usize];
        let mut w_y = vec![0.0; ny as usize];

        let mut status_gauss = SPIR_INTERNAL_ERROR;
        let result = unsafe {
            spir_gauss_legendre_rule_piecewise_double(
                n_gauss,
                segments_x.as_ptr(),
                n_segments_x,
                x.as_mut_ptr(),
                w_x.as_mut_ptr(),
                &mut status_gauss,
            )
        };
        assert_eq!(result, SPIR_COMPUTATION_SUCCESS);

        let mut status_gauss = SPIR_INTERNAL_ERROR;
        let result = unsafe {
            spir_gauss_legendre_rule_piecewise_double(
                n_gauss,
                segments_y.as_ptr(),
                n_segments_y,
                y.as_mut_ptr(),
                w_y.as_mut_ptr(),
                &mut status_gauss,
            )
        };
        assert_eq!(result, SPIR_COMPUTATION_SUCCESS);

        // Create a simple test kernel matrix
        // Note: In practice, this would be computed from the actual kernel
        let mut k_high = vec![0.0; (nx * ny) as usize];
        for i in 0..(nx as usize) {
            for j in 0..(ny as usize) {
                // Simple test: scaled identity-like matrix
                let k_val = if i == j {
                    (w_x[i] * w_y[j] as f64).sqrt()
                } else {
                    0.0
                };
                k_high[i * ny as usize + j] = k_val;
            }
        }

        // Create SVE result from matrix (row major)
        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve_from_matrix = unsafe {
            spir_sve_result_from_matrix(
                k_high.as_ptr(),
                ptr::null(),
                nx,
                ny,
                SPIR_ORDER_ROW_MAJOR,
                segments_x.as_ptr(),
                n_segments_x,
                segments_y.as_ptr(),
                n_segments_y,
                n_gauss,
                epsilon,
                &mut sve_status,
            )
        };

        // Note: The test matrix is very simple, so the SVE result may not be meaningful
        // But we can at least verify the function doesn't crash and returns a valid result
        if sve_status == SPIR_COMPUTATION_SUCCESS && !sve_from_matrix.is_null() {
            let mut sve_size = 0;
            let status = unsafe { spir_sve_result_get_size(sve_from_matrix, &mut sve_size) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

            unsafe { spir_sve_result_release(sve_from_matrix) };
        }

        // Test error handling
        {
            let mut sve_status = SPIR_INTERNAL_ERROR;
            let sve_err = unsafe {
                spir_sve_result_from_matrix(
                    ptr::null(),
                    ptr::null(),
                    nx,
                    ny,
                    SPIR_ORDER_ROW_MAJOR,
                    segments_x.as_ptr(),
                    n_segments_x,
                    segments_y.as_ptr(),
                    n_segments_y,
                    n_gauss,
                    epsilon,
                    &mut sve_status,
                )
            };
            assert_ne!(sve_status, SPIR_COMPUTATION_SUCCESS);
            assert!(sve_err.is_null());
        }

        // Test column major order
        {
            // Create column-major matrix
            let mut k_col = vec![0.0; (nx * ny) as usize];
            for j in 0..(ny as usize) {
                for i in 0..(nx as usize) {
                    let k_val = if i == j {
                        (w_x[i] * w_y[j] as f64).sqrt()
                    } else {
                        0.0
                    };
                    k_col[j * nx as usize + i] = k_val;
                }
            }

            let mut sve_status = SPIR_INTERNAL_ERROR;
            let sve_col = unsafe {
                spir_sve_result_from_matrix(
                    k_col.as_ptr(),
                    ptr::null(),
                    nx,
                    ny,
                    SPIR_ORDER_COLUMN_MAJOR,
                    segments_x.as_ptr(),
                    n_segments_x,
                    segments_y.as_ptr(),
                    n_segments_y,
                    n_gauss,
                    epsilon,
                    &mut sve_status,
                )
            };

            if sve_status == SPIR_COMPUTATION_SUCCESS && !sve_col.is_null() {
                unsafe { spir_sve_result_release(sve_col) };
            }
        }

        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_sve_result_from_matrix_centrosymmetric() {
        let lambda = 10.0;
        let epsilon = 1e-8;

        // Create kernel and get SVE hints
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(lambda, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        // Get SVE hints
        let mut n_gauss = 0;
        let status = unsafe { spir_kernel_get_sve_hints_ngauss(kernel, epsilon, &mut n_gauss) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut n_segments_x = 0;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_x(
                kernel,
                epsilon,
                ptr::null_mut(),
                &mut n_segments_x,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut n_segments_y = 0;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_y(
                kernel,
                epsilon,
                ptr::null_mut(),
                &mut n_segments_y,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Get segments
        let mut segments_x = vec![0.0; (n_segments_x + 1) as usize];
        let mut n_segments_x_out = n_segments_x + 1;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_x(
                kernel,
                epsilon,
                segments_x.as_mut_ptr(),
                &mut n_segments_x_out,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut segments_y = vec![0.0; (n_segments_y + 1) as usize];
        let mut n_segments_y_out = n_segments_y + 1;
        let status = unsafe {
            spir_kernel_get_sve_hints_segments_y(
                kernel,
                epsilon,
                segments_y.as_mut_ptr(),
                &mut n_segments_y_out,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Get Gauss points and weights
        let nx = n_gauss * n_segments_x;
        let ny = n_gauss * n_segments_y;
        let mut x = vec![0.0; nx as usize];
        let mut w_x = vec![0.0; nx as usize];
        let mut y = vec![0.0; ny as usize];
        let mut w_y = vec![0.0; ny as usize];

        let mut status_gauss = SPIR_INTERNAL_ERROR;
        let result = unsafe {
            spir_gauss_legendre_rule_piecewise_double(
                n_gauss,
                segments_x.as_ptr(),
                n_segments_x,
                x.as_mut_ptr(),
                w_x.as_mut_ptr(),
                &mut status_gauss,
            )
        };
        assert_eq!(result, SPIR_COMPUTATION_SUCCESS);

        let mut status_gauss = SPIR_INTERNAL_ERROR;
        let result = unsafe {
            spir_gauss_legendre_rule_piecewise_double(
                n_gauss,
                segments_y.as_ptr(),
                n_segments_y - 1,
                y.as_mut_ptr(),
                w_y.as_mut_ptr(),
                &mut status_gauss,
            )
        };
        assert_eq!(result, SPIR_COMPUTATION_SUCCESS);

        // Create even and odd symmetry matrices
        // For centrosymmetric kernel, we decompose into even and odd parts
        let mut k_even_high = vec![0.0; (nx * ny) as usize];
        let mut k_odd_high = vec![0.0; (nx * ny) as usize];

        for i in 0..(nx as usize) {
            for j in 0..(ny as usize) {
                // Simple test: even part is symmetric, odd part is antisymmetric
                let k_val = if i == j {
                    (w_x[i] * w_y[j] as f64).sqrt()
                } else {
                    0.0
                };
                k_even_high[i * ny as usize + j] = k_val;
                k_odd_high[i * ny as usize + j] = k_val * 0.5; // Smaller odd part
            }
        }

        // Create SVE result from centrosymmetric matrices
        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve_centrosymm = unsafe {
            spir_sve_result_from_matrix_centrosymmetric(
                k_even_high.as_ptr(),
                ptr::null(),
                k_odd_high.as_ptr(),
                ptr::null(),
                nx,
                ny,
                SPIR_ORDER_ROW_MAJOR,
                segments_x.as_ptr(),
                n_segments_x,
                segments_y.as_ptr(),
                n_segments_y,
                n_gauss,
                epsilon,
                &mut sve_status,
            )
        };

        // Note: The test matrices are very simple, so the SVE result may not be meaningful
        // But we can at least verify the function doesn't crash and returns a valid result
        if sve_status == SPIR_COMPUTATION_SUCCESS && !sve_centrosymm.is_null() {
            let mut sve_size = 0;
            let status = unsafe { spir_sve_result_get_size(sve_centrosymm, &mut sve_size) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

            unsafe { spir_sve_result_release(sve_centrosymm) };
        }

        // Test error handling
        {
            let mut sve_status = SPIR_INTERNAL_ERROR;
            let sve_err = unsafe {
                spir_sve_result_from_matrix_centrosymmetric(
                    ptr::null(),
                    ptr::null(),
                    k_odd_high.as_ptr(),
                    ptr::null(),
                    nx,
                    ny,
                    SPIR_ORDER_ROW_MAJOR,
                    segments_x.as_ptr(),
                    n_segments_x,
                    segments_y.as_ptr(),
                    n_segments_y,
                    n_gauss,
                    epsilon,
                    &mut sve_status,
                )
            };
            assert_ne!(sve_status, SPIR_COMPUTATION_SUCCESS);
            assert!(sve_err.is_null());
        }

        unsafe { spir_kernel_release(kernel) };
    }

    #[test]
    fn test_sve_result_from_matrix_centrosymmetric_vs_from_matrix() {
        use sparse_ir::gauss::legendre;
        use sparse_ir::kernel::{LogisticKernel, SVEHints, SVEKernel, SymmetryType};
        use sparse_ir::kernelmatrix::{
            matrix_from_gauss_noncentrosymmetric, matrix_from_gauss_with_segments,
        };

        let lambda = 10.0;
        let epsilon = 1e-6;
        let kernel = LogisticKernel::new(lambda).unwrap();

        // Get SVE hints
        let hints = kernel.sve_hints::<f64>(epsilon);
        let segments_x = sparse_ir::sve::half_domain_segments(&hints.segments_x());
        let segments_y = sparse_ir::sve::half_domain_segments(&hints.segments_y());
        let n_gauss = hints.ngauss();

        // Create Gauss rules for reduced domain [0, xmax] x [0, ymax]
        let gauss_rule = legendre::<f64>(n_gauss);
        let gauss_x_reduced = gauss_rule.piecewise(&segments_x).unwrap();
        let gauss_y_reduced = gauss_rule.piecewise(&segments_y).unwrap();

        // Compute even and odd matrices (reduced domain)
        let discretized_even = matrix_from_gauss_with_segments(
            &kernel,
            &gauss_x_reduced,
            &gauss_y_reduced,
            SymmetryType::Even,
            &hints,
        );
        let discretized_odd = matrix_from_gauss_with_segments(
            &kernel,
            &gauss_x_reduced,
            &gauss_y_reduced,
            SymmetryType::Odd,
            &hints,
        );

        // Apply weights for SVE
        let k_even_weighted = discretized_even.apply_weights_for_sve();
        let k_odd_weighted = discretized_odd.apply_weights_for_sve();

        // Create full domain segments [-xmax, xmax] x [-ymax, ymax]
        let mut segments_x_full = Vec::new();
        for i in (0..segments_x.len()).rev() {
            segments_x_full.push(-segments_x[i]);
        }
        for i in 1..segments_x.len() {
            segments_x_full.push(segments_x[i]);
        }
        let mut segments_y_full = Vec::new();
        for i in (0..segments_y.len()).rev() {
            segments_y_full.push(-segments_y[i]);
        }
        for i in 1..segments_y.len() {
            segments_y_full.push(segments_y[i]);
        }

        // Create Gauss rules for full domain
        let gauss_x_full = gauss_rule.piecewise(&segments_x_full).unwrap();
        let gauss_y_full = gauss_rule.piecewise(&segments_y_full).unwrap();

        // Compute full domain matrix
        let discretized_full =
            matrix_from_gauss_noncentrosymmetric(&kernel, &gauss_x_full, &gauss_y_full, &hints);
        let k_full_weighted = discretized_full.apply_weights_for_sve();

        // Convert matrices to C arrays (row-major)
        let nx = k_even_weighted.shape().0;
        let ny = k_even_weighted.shape().1;
        let nx_full = k_full_weighted.shape().0;
        let ny_full = k_full_weighted.shape().1;

        let mut k_even_vec = vec![0.0; nx * ny];
        let mut k_odd_vec = vec![0.0; nx * ny];
        let mut k_full_vec = vec![0.0; nx_full * ny_full];

        for i in 0..nx {
            for j in 0..ny {
                let idx = i * ny + j;
                k_even_vec[idx] = k_even_weighted[[i, j]];
                k_odd_vec[idx] = k_odd_weighted[[i, j]];
            }
        }

        for i in 0..nx_full {
            for j in 0..ny_full {
                let idx = i * ny_full + j;
                k_full_vec[idx] = k_full_weighted[[i, j]];
            }
        }

        // Convert segments to arrays
        let segments_x_vec = segments_x.clone();
        let segments_y_vec = segments_y.clone();
        let segments_x_full_vec = segments_x_full.clone();
        let segments_y_full_vec = segments_y_full.clone();

        // Compute SVE using centrosymmetric function
        let mut status_centrosymm = SPIR_INTERNAL_ERROR;
        let sve_centrosymm = unsafe {
            spir_sve_result_from_matrix_centrosymmetric(
                k_even_vec.as_ptr(),
                ptr::null(), // K_even_low (double precision)
                k_odd_vec.as_ptr(),
                ptr::null(), // K_odd_low (double precision)
                nx as libc::c_int,
                ny as libc::c_int,
                SPIR_ORDER_ROW_MAJOR,
                segments_x_vec.as_ptr(),
                (segments_x_vec.len() - 1) as libc::c_int,
                segments_y_vec.as_ptr(),
                (segments_y_vec.len() - 1) as libc::c_int,
                n_gauss as libc::c_int,
                epsilon,
                &mut status_centrosymm,
            )
        };

        assert_eq!(status_centrosymm, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve_centrosymm.is_null());

        // Compute SVE using non-centrosymmetric function
        let mut status_noncentrosymm = SPIR_INTERNAL_ERROR;
        let sve_noncentrosymm = unsafe {
            spir_sve_result_from_matrix(
                k_full_vec.as_ptr(),
                ptr::null(), // K_low (double precision)
                nx_full as libc::c_int,
                ny_full as libc::c_int,
                SPIR_ORDER_ROW_MAJOR,
                segments_x_full_vec.as_ptr(),
                (segments_x_full_vec.len() - 1) as libc::c_int,
                segments_y_full_vec.as_ptr(),
                (segments_y_full_vec.len() - 1) as libc::c_int,
                n_gauss as libc::c_int,
                epsilon,
                &mut status_noncentrosymm,
            )
        };

        assert_eq!(status_noncentrosymm, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve_noncentrosymm.is_null());

        // Compare results
        let mut size_centrosymm = 0;
        let mut size_noncentrosymm = 0;

        unsafe { spir_sve_result_get_size(sve_centrosymm, &mut size_centrosymm) };
        unsafe { spir_sve_result_get_size(sve_noncentrosymm, &mut size_noncentrosymm) };

        // Sizes should be similar (may differ slightly due to numerical precision)
        assert!(
            (size_centrosymm as i32 - size_noncentrosymm as i32).abs() <= 1,
            "Size mismatch: centrosymmetric={}, noncentrosymmetric={}",
            size_centrosymm,
            size_noncentrosymm
        );

        // Get singular values
        let mut svals_centrosymm = vec![0.0; size_centrosymm as usize];
        let mut svals_noncentrosymm = vec![0.0; size_noncentrosymm as usize];

        unsafe { spir_sve_result_get_svals(sve_centrosymm, svals_centrosymm.as_mut_ptr()) };
        unsafe { spir_sve_result_get_svals(sve_noncentrosymm, svals_noncentrosymm.as_mut_ptr()) };

        // Compare singular values (should match within tolerance)
        let min_size = size_centrosymm.min(size_noncentrosymm) as usize;
        let tolerance = 1e-10;

        for i in 0..min_size {
            let diff = (svals_centrosymm[i] - svals_noncentrosymm[i]).abs();
            let rel_diff = diff / svals_centrosymm[i].max(svals_noncentrosymm[i]);
            assert!(
                diff < tolerance || rel_diff < tolerance,
                "Singular value mismatch at index {}: centrosymmetric={}, noncentrosymmetric={}, diff={}, rel_diff={}",
                i,
                svals_centrosymm[i],
                svals_noncentrosymm[i],
                diff,
                rel_diff
            );
        }

        println!(
            "Comparison successful: {} singular values match within tolerance",
            min_size
        );

        // Cleanup
        unsafe { spir_sve_result_release(sve_centrosymm) };
        unsafe { spir_sve_result_release(sve_noncentrosymm) };
    }

    /// Weighted discretizations of the logistic kernel (Λ = 10, ε = 1e-6) in
    /// the form the `spir_sve_result_from_matrix*` functions take: the matrix
    /// on the full domain and the even and odd matrices on the half domain,
    /// all row-major, with their segments.
    struct KernelMatrices {
        n_gauss: libc::c_int,
        full: Vec<f64>,
        nx_full: usize,
        ny_full: usize,
        segs_x_full: Vec<f64>,
        segs_y_full: Vec<f64>,
        even: Vec<f64>,
        odd: Vec<f64>,
        nx: usize,
        ny: usize,
        segs_x: Vec<f64>,
        segs_y: Vec<f64>,
    }

    const MATRICES_LAMBDA: f64 = 10.0;
    const MATRICES_EPSILON: f64 = 1e-6;

    fn row_major(m: &sparse_ir::matrix::Mat<f64>) -> Vec<f64> {
        let (rows, cols) = *m.shape();
        (0..rows * cols).map(|k| m[[k / cols, k % cols]]).collect()
    }

    fn column_major(row_major: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        (0..rows * cols)
            .map(|k| row_major[(k % rows) * cols + k / rows])
            .collect()
    }

    fn logistic_kernel_matrices() -> KernelMatrices {
        use sparse_ir::gauss::legendre;
        use sparse_ir::kernel::{LogisticKernel, SVEHints, SVEKernel, SymmetryType};
        use sparse_ir::kernelmatrix::{
            matrix_from_gauss_noncentrosymmetric, matrix_from_gauss_with_segments,
        };

        let kernel = LogisticKernel::new(MATRICES_LAMBDA).unwrap();
        let hints = kernel.sve_hints::<f64>(MATRICES_EPSILON);
        let half = sparse_ir::sve::half_domain_segments::<f64>;
        let (segs_x, segs_y) = (half(&hints.segments_x()), half(&hints.segments_y()));
        let rule = legendre::<f64>(hints.ngauss());
        let (gauss_x, gauss_y) = (
            rule.piecewise(&segs_x).unwrap(),
            rule.piecewise(&segs_y).unwrap(),
        );
        let reduced = |symmetry| {
            matrix_from_gauss_with_segments(&kernel, &gauss_x, &gauss_y, symmetry, &hints)
                .apply_weights_for_sve()
        };
        let (even, odd) = (reduced(SymmetryType::Even), reduced(SymmetryType::Odd));

        let mirror = |half: &[f64]| -> Vec<f64> {
            let mut full: Vec<f64> = half.iter().rev().map(|&s| -s).collect();
            full.extend_from_slice(&half[1..]);
            full
        };
        let (segs_x_full, segs_y_full) = (mirror(&segs_x), mirror(&segs_y));
        let full = matrix_from_gauss_noncentrosymmetric(
            &kernel,
            &rule.piecewise(&segs_x_full).unwrap(),
            &rule.piecewise(&segs_y_full).unwrap(),
            &hints,
        )
        .apply_weights_for_sve();

        KernelMatrices {
            n_gauss: hints.ngauss() as libc::c_int,
            nx_full: full.shape().0,
            ny_full: full.shape().1,
            full: row_major(&full),
            segs_x_full,
            segs_y_full,
            nx: even.shape().0,
            ny: even.shape().1,
            even: row_major(&even),
            odd: row_major(&odd),
            segs_x,
            segs_y,
        }
    }

    /// Call `spir_sve_result_from_matrix` on the full-domain matrix `k_high`
    /// (and `k_low`) with the segments of `m` replaced by `segs_x`
    fn sve_from_full_matrix(
        m: &KernelMatrices,
        k_high: &[f64],
        k_low: Option<&[f64]>,
        order: libc::c_int,
        segs_x: &[f64],
    ) -> (StatusCode, *mut spir_sve_result) {
        let mut status = SPIR_INTERNAL_ERROR;
        let sve = unsafe {
            spir_sve_result_from_matrix(
                k_high.as_ptr(),
                k_low.map_or(ptr::null(), |low| low.as_ptr()),
                m.nx_full as libc::c_int,
                m.ny_full as libc::c_int,
                order,
                segs_x.as_ptr(),
                (segs_x.len() - 1) as libc::c_int,
                m.segs_y_full.as_ptr(),
                (m.segs_y_full.len() - 1) as libc::c_int,
                m.n_gauss,
                MATRICES_EPSILON,
                &mut status,
            )
        };
        (status, sve)
    }

    /// Call `spir_sve_result_from_matrix_centrosymmetric` on the half-domain
    /// matrices of `m` (row-major), with `k_low` as the low part of both, and
    /// the x segments replaced by `segs_x`
    fn sve_from_reduced_matrices(
        m: &KernelMatrices,
        k_even: &[f64],
        k_odd: &[f64],
        k_low: Option<&[f64]>,
        segs_x: &[f64],
    ) -> (StatusCode, *mut spir_sve_result) {
        let low = k_low.map_or(ptr::null(), |low| low.as_ptr());
        let mut status = SPIR_INTERNAL_ERROR;
        let sve = unsafe {
            spir_sve_result_from_matrix_centrosymmetric(
                k_even.as_ptr(),
                low,
                k_odd.as_ptr(),
                low,
                m.nx as libc::c_int,
                m.ny as libc::c_int,
                SPIR_ORDER_ROW_MAJOR,
                segs_x.as_ptr(),
                (segs_x.len() - 1) as libc::c_int,
                m.segs_y.as_ptr(),
                (m.segs_y.len() - 1) as libc::c_int,
                m.n_gauss,
                MATRICES_EPSILON,
                &mut status,
            )
        };
        (status, sve)
    }

    fn largest_singular_value(sve: *const spir_sve_result) -> f64 {
        let mut size = 0;
        assert_eq!(
            unsafe { spir_sve_result_get_size(sve, &mut size) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut svals = vec![0.0; size as usize];
        assert_eq!(
            unsafe { spir_sve_result_get_svals(sve, svals.as_mut_ptr()) },
            SPIR_COMPUTATION_SUCCESS
        );
        svals[0]
    }

    /// Relative difference of the largest singular value from that of
    /// `compute_sve` for the same kernel and accuracy
    fn s0_relative_error(sve: *const spir_sve_result) -> f64 {
        let reference = compute_sve(
            sparse_ir::kernel::LogisticKernel::new(MATRICES_LAMBDA).unwrap(),
            Some(MATRICES_EPSILON),
            None,
            None,
            TworkType::Auto,
        )
        .unwrap();
        (largest_singular_value(sve) - reference.s()[0]).abs() / reference.s()[0]
    }

    /// A NaN or an infinity in the matrix made the SVD iterate forever:
    /// before the fix these calls did not return. They must be rejected as
    /// invalid arguments, in both memory orders and in both parts of a
    /// double-double matrix.
    #[test]
    fn test_sve_result_from_matrix_rejects_non_finite_entries() {
        let m = logistic_kernel_matrices();
        let (rows, cols) = (m.nx_full, m.ny_full);
        let zeros = vec![0.0; m.full.len()];

        // The unmodified matrix is accepted; its singular values are those of
        // the kernel. It discretizes the kernel with the mirrored Gauss points
        // of `compute_sve`, so the largest singular value agrees to rounding.
        for (order, k_high) in [
            (SPIR_ORDER_ROW_MAJOR, m.full.clone()),
            (SPIR_ORDER_COLUMN_MAJOR, column_major(&m.full, rows, cols)),
        ] {
            for k_low in [None, Some(&zeros[..])] {
                let (status, sve) = sve_from_full_matrix(&m, &k_high, k_low, order, &m.segs_x_full);
                assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                assert!(!sve.is_null());
                let err = s0_relative_error(sve);
                assert!(err < 1e-12, "s_0 relative error {err:e}");
                unsafe { spir_sve_result_release(sve) };
            }
        }

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut k_bad = m.full.clone();
            k_bad[cols + 2] = bad; // entry (1, 2)
            for (order, k_high) in [
                (SPIR_ORDER_ROW_MAJOR, k_bad.clone()),
                (SPIR_ORDER_COLUMN_MAJOR, column_major(&k_bad, rows, cols)),
            ] {
                for k_low in [None, Some(&zeros[..])] {
                    let (status, sve) =
                        sve_from_full_matrix(&m, &k_high, k_low, order, &m.segs_x_full);
                    assert_eq!(status, SPIR_INVALID_ARGUMENT, "bad = {bad}");
                    assert!(sve.is_null());
                }
            }

            // Non-finite low part of a double-double matrix
            let mut low_bad = zeros.clone();
            low_bad[cols + 2] = bad;
            let (status, sve) = sve_from_full_matrix(
                &m,
                &m.full,
                Some(&low_bad),
                SPIR_ORDER_ROW_MAJOR,
                &m.segs_x_full,
            );
            assert_eq!(status, SPIR_INVALID_ARGUMENT, "low part = {bad}");
            assert!(sve.is_null());
        }

        // Finite parts whose double-double sum overflows
        let (mut k_high, mut k_low) = (m.full.clone(), zeros.clone());
        k_high[cols + 2] = 1.7e308;
        k_low[cols + 2] = 1.7e308;
        let (status, sve) = sve_from_full_matrix(
            &m,
            &k_high,
            Some(&k_low),
            SPIR_ORDER_ROW_MAJOR,
            &m.segs_x_full,
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT, "overflowing hi + lo");
        assert!(sve.is_null());
    }

    /// Same as above for the even/odd matrices of the centrosymmetric variant
    #[test]
    fn test_sve_result_from_matrix_centrosymmetric_rejects_non_finite_entries() {
        let m = logistic_kernel_matrices();
        let zeros = vec![0.0; m.even.len()];

        for k_low in [None, Some(&zeros[..])] {
            let (status, sve) = sve_from_reduced_matrices(&m, &m.even, &m.odd, k_low, &m.segs_x);
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            let err = s0_relative_error(sve);
            assert!(err < 1e-12, "s_0 relative error {err:e}");
            unsafe { spir_sve_result_release(sve) };
        }

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut k_bad = m.even.clone();
            k_bad[m.ny + 2] = bad;
            for k_low in [None, Some(&zeros[..])] {
                for (k_even, k_odd) in [(&k_bad, &m.odd), (&m.even, &k_bad)] {
                    let (status, sve) =
                        sve_from_reduced_matrices(&m, k_even, k_odd, k_low, &m.segs_x);
                    assert_eq!(status, SPIR_INVALID_ARGUMENT, "bad = {bad}");
                    assert!(sve.is_null());
                }
            }

            let mut low_bad = zeros.clone();
            low_bad[m.ny + 2] = bad;
            let (status, sve) =
                sve_from_reduced_matrices(&m, &m.even, &m.odd, Some(&low_bad), &m.segs_x);
            assert_eq!(status, SPIR_INVALID_ARGUMENT, "low part = {bad}");
            assert!(sve.is_null());
        }

        // Finite parts whose double-double sum overflows
        let (mut k_odd, mut k_low) = (m.odd.clone(), zeros.clone());
        k_odd[m.ny + 2] = 1.7e308;
        k_low[m.ny + 2] = 1.7e308;
        let (status, sve) = sve_from_reduced_matrices(&m, &m.even, &k_odd, Some(&k_low), &m.segs_x);
        assert_eq!(status, SPIR_INVALID_ARGUMENT, "overflowing hi + lo");
        assert!(sve.is_null());
    }

    /// Segments that are not strictly increasing were detected, but the status
    /// was then overwritten with SPIR_COMPUTATION_SUCCESS while NULL was
    /// returned. A NaN boundary passed the monotonicity check and failed later
    /// as SPIR_INTERNAL_ERROR.
    #[test]
    fn test_sve_result_from_matrix_rejects_invalid_segments() {
        let m = logistic_kernel_matrices();

        let invalid_segments = |segs: &[f64]| -> Vec<Vec<f64>> {
            let mut swapped = segs.to_vec();
            swapped.swap(1, 2);
            let mut repeated = segs.to_vec();
            repeated[2] = repeated[1];
            let mut nan = segs.to_vec();
            nan[1] = f64::NAN;
            let mut inf = segs.to_vec();
            *inf.last_mut().unwrap() = f64::INFINITY;
            vec![swapped, repeated, nan, inf]
        };

        for segs in invalid_segments(&m.segs_x_full) {
            let (status, sve) =
                sve_from_full_matrix(&m, &m.full, None, SPIR_ORDER_ROW_MAJOR, &segs);
            assert_eq!(status, SPIR_INVALID_ARGUMENT, "segments {segs:?}");
            assert!(sve.is_null());
        }
        for segs in invalid_segments(&m.segs_x) {
            let (status, sve) = sve_from_reduced_matrices(&m, &m.even, &m.odd, None, &segs);
            assert_eq!(status, SPIR_INVALID_ARGUMENT, "segments {segs:?}");
            assert!(sve.is_null());
        }
    }

    fn singular_values(sve: *const spir_sve_result) -> Vec<f64> {
        let mut size = 0;
        assert_eq!(
            unsafe { spir_sve_result_get_size(sve, &mut size) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut svals = vec![0.0; size as usize];
        assert_eq!(
            unsafe { spir_sve_result_get_svals(sve, svals.as_mut_ptr()) },
            SPIR_COMPUTATION_SUCCESS
        );
        svals
    }

    /// A block of rank 0, such as the odd part of a kernel that is even in y,
    /// leaves no singular functions of that parity. Before the fix the empty
    /// block was wrapped in a `PiecewiseLegendrePolyVector`, which cannot be
    /// empty, and the call failed with SPIR_INTERNAL_ERROR.
    #[test]
    fn test_sve_result_from_matrix_centrosymmetric_with_a_zero_block() {
        let m = logistic_kernel_matrices();
        let zeros = vec![0.0; m.odd.len()];

        let (status, both) = sve_from_reduced_matrices(&m, &m.even, &m.odd, None, &m.segs_x);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let (status, even_only) = sve_from_reduced_matrices(&m, &m.even, &zeros, None, &m.segs_x);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!even_only.is_null());

        // The even block is decomposed as before; for this kernel the even
        // and odd singular values interlace, so the even ones are s_0, s_2, ...
        let (s_both, s_even) = (singular_values(both), singular_values(even_only));
        let expected: Vec<f64> = s_both.iter().step_by(2).copied().collect();
        assert_eq!(s_even, expected);

        unsafe { spir_sve_result_release(both) };
        unsafe { spir_sve_result_release(even_only) };
    }

    /// Both blocks of rank 0 leave no singular value at all: merge_results
    /// panicked (SPIR_INTERNAL_ERROR, -7).
    #[test]
    fn test_sve_result_from_matrix_centrosymmetric_with_two_zero_blocks() {
        let m = logistic_kernel_matrices();
        let zeros = vec![0.0; m.even.len()];
        let (status, sve) = sve_from_reduced_matrices(&m, &zeros, &zeros, None, &m.segs_x);
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert!(sve.is_null());
    }

    /// epsilon >= 1 is rejected before the matrices are decomposed: it used
    /// to reach the SVD, where a matrix of this size indexed past the Gauss
    /// weights and panicked (SPIR_INTERNAL_ERROR, -7).
    #[test]
    fn test_sve_result_from_matrix_centrosymmetric_rejects_epsilon_before_the_svd() {
        let m = logistic_kernel_matrices();
        let (k_even, k_odd) = (&m.even, &m.odd);
        for epsilon in [1.0, 2.0] {
            let mut status = SPIR_INTERNAL_ERROR;
            let sve = unsafe {
                spir_sve_result_from_matrix_centrosymmetric(
                    k_even.as_ptr(),
                    ptr::null(),
                    k_odd.as_ptr(),
                    ptr::null(),
                    m.nx as libc::c_int,
                    m.ny as libc::c_int,
                    SPIR_ORDER_ROW_MAJOR,
                    m.segs_x.as_ptr(),
                    (m.segs_x.len() - 1) as libc::c_int,
                    m.segs_y.as_ptr(),
                    (m.segs_y.len() - 1) as libc::c_int,
                    m.n_gauss,
                    epsilon,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_INVALID_ARGUMENT, "epsilon = {epsilon}");
            assert!(sve.is_null());
        }
    }

    /// The centrosymmetric variant mirrors segments that start at 0. A
    /// negative first boundary made the mirrored knots decrease (a panic,
    /// SPIR_INTERNAL_ERROR) and a positive one gave a wrong SVE silently.
    /// Both are rejected before the SVD.
    #[test]
    fn test_sve_result_from_matrix_centrosymmetric_requires_segments_from_zero() {
        let m = logistic_kernel_matrices();
        let (k_even, k_odd) = (&m.even, &m.odd);
        let shift = |segs: &[f64], by: f64| segs.iter().map(|s| s + by).collect::<Vec<f64>>();
        for (segs_x, segs_y) in [
            (shift(&m.segs_x, -0.25), m.segs_y.clone()),
            (shift(&m.segs_x, 0.25), m.segs_y.clone()),
            (m.segs_x.clone(), shift(&m.segs_y, 0.25)),
        ] {
            let mut status = SPIR_INTERNAL_ERROR;
            let sve = unsafe {
                spir_sve_result_from_matrix_centrosymmetric(
                    k_even.as_ptr(),
                    ptr::null(),
                    k_odd.as_ptr(),
                    ptr::null(),
                    m.nx as libc::c_int,
                    m.ny as libc::c_int,
                    SPIR_ORDER_ROW_MAJOR,
                    segs_x.as_ptr(),
                    (segs_x.len() - 1) as libc::c_int,
                    segs_y.as_ptr(),
                    (segs_y.len() - 1) as libc::c_int,
                    m.n_gauss,
                    1e-6,
                    &mut status,
                )
            };
            assert_eq!(
                status, SPIR_INVALID_ARGUMENT,
                "{:?}, {:?}",
                segs_x[0], segs_y[0]
            );
            assert!(sve.is_null());
        }
    }

    /// Segments whose length overflows ([-1e308, 1e308]) or is subnormal
    /// ([0, 1e-310]) passed the check of finite, strictly increasing
    /// boundaries and gave an SVE with infinite weights or normalizations (or
    /// a panic). They are invalid arguments now.
    #[test]
    fn test_sve_result_from_matrix_rejects_degenerate_segment_lengths() {
        let k = [1.0, 0.0, 0.0, 0.5];
        let segs_y = [-1.0, 1.0];
        for segs_x in [[-1e308, 1e308], [0.0, 1e-310]] {
            let mut status = SPIR_INTERNAL_ERROR;
            let sve = unsafe {
                spir_sve_result_from_matrix(
                    k.as_ptr(),
                    ptr::null(),
                    2,
                    2,
                    SPIR_ORDER_ROW_MAJOR,
                    segs_x.as_ptr(),
                    1,
                    segs_y.as_ptr(),
                    1,
                    2,
                    1e-10,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_INVALID_ARGUMENT, "{segs_x:?}");
            assert!(sve.is_null());
        }
    }

    /// Normalized (hi, lo) pairs are kept as they are; others are normalized
    /// without changing their value.
    #[test]
    fn test_df64_from_parts() {
        let x = sparse_ir::Df64::from(1.0) / sparse_ir::Df64::from(3.0);
        let y = df64_from_parts(x.hi(), x.lo()).unwrap();
        assert_eq!((y.hi(), y.lo()), (x.hi(), x.lo()));

        let z = df64_from_parts(1.0, 1.0).unwrap();
        assert_eq!((z.hi(), z.lo()), (2.0, 0.0));
        let w = df64_from_parts(1.0, 1e-17 + 2f64.powi(-53)).unwrap();
        assert_eq!(w.hi() + w.lo(), w.hi());

        // Finite parts whose sum overflows
        assert_eq!(
            df64_from_parts(1.7e308, 1.7e308),
            Err(SPIR_INVALID_ARGUMENT)
        );
        assert_eq!(
            df64_from_parts(-f64::MAX, -f64::MAX),
            Err(SPIR_INVALID_ARGUMENT)
        );
        assert!(df64_from_parts(f64::MAX, -f64::MAX).is_ok());
    }

    /// The DDouble path of `spir_sve_result_from_matrix_centrosymmetric` runs
    /// the SVD in Df64: with an ill-conditioned block its smallest singular
    /// values must differ from those of the f64 path, which loses `cond * eps`
    /// digits (#293)
    ///
    /// Before the fix the DDouble matrix was narrowed to f64 before the SVD,
    /// so `use_ddouble` produced exactly the f64 decomposition and this test
    /// compared two identical spectra.
    #[test]
    fn test_centrosymmetric_sve_ddouble_is_not_the_f64_decomposition() {
        // An 8 x 8 Hilbert block: condition number about 1.5e10, so an f64 SVD
        // resolves its smallest singular value only to ~1e-6 relative
        let n: libc::c_int = 8;
        let epsilon = 1e-10;
        let segments_x = [0.0, 1.0];
        let segments_y = [0.0, 1.0];
        let mut k_even = vec![0.0; (n * n) as usize];
        let mut k_odd = vec![0.0; (n * n) as usize];
        for i in 0..n as usize {
            for j in 0..n as usize {
                k_even[i * n as usize + j] = 1.0 / (i + j + 1) as f64;
                k_odd[i * n as usize + j] = 1.0 / (i + j + 2) as f64;
            }
        }

        let svals_of = |even_low: *const f64, odd_low: *const f64| -> Vec<f64> {
            let mut status = SPIR_INTERNAL_ERROR;
            let sve = unsafe {
                spir_sve_result_from_matrix_centrosymmetric(
                    k_even.as_ptr(),
                    even_low,
                    k_odd.as_ptr(),
                    odd_low,
                    n,
                    n,
                    SPIR_ORDER_ROW_MAJOR,
                    segments_x.as_ptr(),
                    1,
                    segments_y.as_ptr(),
                    1,
                    n,
                    epsilon,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(!sve.is_null());
            let mut size = 0;
            assert_eq!(
                unsafe { spir_sve_result_get_size(sve, &mut size) },
                SPIR_COMPUTATION_SUCCESS
            );
            let mut svals = vec![0.0; size as usize];
            assert_eq!(
                unsafe { spir_sve_result_get_svals(sve, svals.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            unsafe { spir_sve_result_release(sve) };
            svals
        };

        let f64_svals = svals_of(ptr::null(), ptr::null());
        // Zero low parts: the Df64 matrix holds exactly the same values
        let zeros = vec![0.0; k_even.len()];
        let dd_svals = svals_of(zeros.as_ptr(), zeros.as_ptr());

        assert_eq!(f64_svals.len(), dd_svals.len());
        assert!(f64_svals.len() >= 8, "too few singular values");
        // The smallest singular value is where the f64 SVD loses its digits
        let worst = f64_svals
            .iter()
            .zip(&dd_svals)
            .map(|(a, b)| ((a - b) / b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst > 1e-10,
            "the DDouble path reproduced the f64 decomposition (worst relative \
             difference {worst:e}): the low parts are being narrowed before the SVD"
        );
        assert!(worst < 1e-3, "the two spectra disagree too much: {worst:e}");
    }

    #[test]
    fn test_sve_invalid_arguments() {
        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Null status returns null without crashing
        assert!(
            unsafe { spir_sve_result_new(kernel, 1e-6, -1, -1, -1, ptr::null_mut()) }.is_null()
        );

        // Invalid twork
        let mut status = SPIR_INTERNAL_ERROR;
        assert!(unsafe { spir_sve_result_new(kernel, 1e-6, -1, -1, 99, &mut status) }.is_null());
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        // Null sve in truncate / getters / clone / release
        let mut status = SPIR_INTERNAL_ERROR;
        assert!(unsafe { spir_sve_result_truncate(ptr::null(), 1e-6, -1, &mut status) }.is_null());
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        assert!(
            unsafe { spir_sve_result_truncate(ptr::null(), 1e-6, -1, ptr::null_mut()) }.is_null()
        );
        assert!(unsafe { spir_sve_result_clone(ptr::null()) }.is_null());
        unsafe { spir_sve_result_release(ptr::null_mut()) };

        let mut size = 7;
        assert_eq!(
            unsafe { spir_sve_result_get_size(ptr::null(), &mut size) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(size, 7);

        let mut sval = 7.0;
        assert_eq!(
            unsafe { spir_sve_result_get_svals(ptr::null(), &mut sval) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(sval, 7.0);

        let mut status = SPIR_INTERNAL_ERROR;
        let sve = unsafe { spir_sve_result_new(kernel, 1e-6, -1, -1, 0, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve.is_null());

        assert!(unsafe { spir_sve_result_truncate(sve, 1e-4, -1, ptr::null_mut()) }.is_null());
        assert_eq!(
            unsafe { spir_sve_result_get_svals(sve, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );

        let cloned = unsafe { spir_sve_result_clone(sve) };
        assert!(!cloned.is_null());
        unsafe { spir_sve_result_release(cloned) };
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
    fn test_sve_result_new_threadpool_matches_serial_bitwise() {
        use crate::SPIR_TWORK_AUTO;
        use crate::threadpool::{spir_threadpool_destroy, spir_threadpool_new};

        let mut status = SPIR_INTERNAL_ERROR;
        let pool = unsafe { spir_threadpool_new(4, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!pool.is_null());

        // LogisticKernel at Lambda=100, eps=1e-10 exercises Float64X2 parallel SVE regions.
        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(100.0, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut status = SPIR_INTERNAL_ERROR;
        let serial =
            unsafe { spir_sve_result_new(kernel, 1e-10, -1, -1, SPIR_TWORK_AUTO, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!serial.is_null());

        let mut serial_size = 0;
        assert_eq!(
            unsafe { spir_sve_result_get_size(serial, &mut serial_size) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert!(serial_size > 0);
        let mut serial_svals = vec![0.0_f64; serial_size as usize];
        assert_eq!(
            unsafe { spir_sve_result_get_svals(serial, serial_svals.as_mut_ptr()) },
            SPIR_COMPUTATION_SUCCESS
        );

        // Test budget = 1, full pool width = 4, and budget > pool width (clamped to 4).
        for budget in [1, 4, 8] {
            let mut status = SPIR_INTERNAL_ERROR;
            let pooled = unsafe {
                spir_sve_result_new_threadpool(
                    kernel,
                    1e-10,
                    -1,
                    -1,
                    SPIR_TWORK_AUTO,
                    pool,
                    budget,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(!pooled.is_null());

            let mut pooled_size = 0;
            assert_eq!(
                unsafe { spir_sve_result_get_size(pooled, &mut pooled_size) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(pooled_size, serial_size);

            let mut pooled_svals = vec![0.0_f64; pooled_size as usize];
            assert_eq!(
                unsafe { spir_sve_result_get_svals(pooled, pooled_svals.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_f64_bits_eq(
                &serial_svals,
                &pooled_svals,
                &format!("logistic svals budget={budget}"),
            );

            // Also check polynomial coefficients bitwise.
            // SAFETY: both `serial` and `pooled` are live handles returned above.
            let (s_inner, p_inner) = unsafe { ((*serial).inner(), (*pooled).inner()) };
            assert_eq!(s_inner.u().polys().len(), p_inner.u().polys().len());
            for (idx, (a, b)) in s_inner
                .u()
                .polys()
                .iter()
                .zip(p_inner.u().polys())
                .enumerate()
            {
                assert_f64_bits_eq(
                    a.data().as_slice(),
                    b.data().as_slice(),
                    &format!("logistic u[{idx}] budget={budget}"),
                );
            }
            assert_eq!(s_inner.v().polys().len(), p_inner.v().polys().len());
            for (idx, (a, b)) in s_inner
                .v()
                .polys()
                .iter()
                .zip(p_inner.v().polys())
                .enumerate()
            {
                assert_f64_bits_eq(
                    a.data().as_slice(),
                    b.data().as_slice(),
                    &format!("logistic v[{idx}] budget={budget}"),
                );
            }

            unsafe { spir_sve_result_release(pooled) };
        }

        unsafe { spir_sve_result_release(serial) };
        unsafe { spir_kernel_release(kernel) };

        // Also check RegularizedBoseKernel with 4 threads vs serial.
        let mut status = SPIR_INTERNAL_ERROR;
        let bose_kernel = unsafe { spir_reg_bose_kernel_new(100.0, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut status = SPIR_INTERNAL_ERROR;
        let bose_serial =
            unsafe { spir_sve_result_new(bose_kernel, 1e-6, -1, -1, SPIR_TWORK_AUTO, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut status = SPIR_INTERNAL_ERROR;
        let bose_pooled = unsafe {
            spir_sve_result_new_threadpool(
                bose_kernel,
                1e-6,
                -1,
                -1,
                SPIR_TWORK_AUTO,
                pool,
                4,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut s_sz = 0;
        let mut p_sz = 0;
        assert_eq!(
            unsafe { spir_sve_result_get_size(bose_serial, &mut s_sz) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(
            unsafe { spir_sve_result_get_size(bose_pooled, &mut p_sz) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(s_sz, p_sz);
        let mut s_vals = vec![0.0_f64; s_sz as usize];
        let mut p_vals = vec![0.0_f64; p_sz as usize];
        assert_eq!(
            unsafe { spir_sve_result_get_svals(bose_serial, s_vals.as_mut_ptr()) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(
            unsafe { spir_sve_result_get_svals(bose_pooled, p_vals.as_mut_ptr()) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_f64_bits_eq(&s_vals, &p_vals, "reg_bose svals");

        unsafe { spir_sve_result_release(bose_pooled) };
        unsafe { spir_sve_result_release(bose_serial) };
        unsafe { spir_kernel_release(bose_kernel) };
        unsafe { spir_threadpool_destroy(pool) };
    }

    #[test]
    fn test_sve_result_new_threadpool_rejects_invalid_args() {
        use crate::SPIR_TWORK_AUTO;
        use crate::threadpool::{
            MAX_THREADPOOL_THREADS, spir_threadpool_destroy, spir_threadpool_new,
        };

        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let pool = unsafe { spir_threadpool_new(4, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // NULL pool
        let mut status = SPIR_COMPUTATION_SUCCESS;
        assert!(
            unsafe {
                spir_sve_result_new_threadpool(
                    kernel,
                    1e-6,
                    -1,
                    -1,
                    SPIR_TWORK_AUTO,
                    ptr::null(),
                    4,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        // Invalid thread budgets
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
                    spir_sve_result_new_threadpool(
                        kernel,
                        1e-6,
                        -1,
                        -1,
                        SPIR_TWORK_AUTO,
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

        // NULL kernel with valid pool
        let mut status = SPIR_COMPUTATION_SUCCESS;
        assert!(
            unsafe {
                spir_sve_result_new_threadpool(
                    ptr::null(),
                    1e-6,
                    -1,
                    -1,
                    SPIR_TWORK_AUTO,
                    pool,
                    4,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        // NULL status
        assert!(
            unsafe {
                spir_sve_result_new_threadpool(
                    kernel,
                    1e-6,
                    -1,
                    -1,
                    SPIR_TWORK_AUTO,
                    pool,
                    4,
                    ptr::null_mut(),
                )
            }
            .is_null()
        );

        unsafe { spir_threadpool_destroy(pool) };
        unsafe { spir_kernel_release(kernel) };
    }
}
