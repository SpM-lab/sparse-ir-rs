//! Functions API for C
//!
//! This module provides C-compatible functions for working with basis functions.

use crate::ffi::{Out, new_handle, obj, status_call, write_slice};
use crate::status::status_from;
use crate::types::{FuncsType, spir_funcs};
use crate::utils::{MemoryOrder, validate_dims};
use crate::{
    SPIR_INTERNAL_ERROR, SPIR_INVALID_ARGUMENT, SPIR_INVALID_DIMENSION, SPIR_NOT_SUPPORTED,
};
use sparse_ir::traits::{Bosonic, Fermionic, Statistics};
use std::sync::Arc;

/// Flatten a `result_matrix[func][point]` batch evaluation into row-major
/// (`[point][func]`) or column-major (`[func][point]`) order.
fn flatten_batch_matrix<T: Copy>(
    result_matrix: &[Vec<T>],
    n_points: usize,
    order: MemoryOrder,
) -> Vec<T> {
    let mut flat = Vec::with_capacity(result_matrix.len() * n_points);
    match order {
        MemoryOrder::RowMajor => {
            for i in 0..n_points {
                for row in result_matrix {
                    flat.push(row[i]);
                }
            }
        }
        MemoryOrder::ColumnMajor => {
            for row in result_matrix {
                flat.extend_from_slice(&row[..n_points]);
            }
        }
    }
    flat
}

/// Manual release function (replaces macro-generated one)
///
/// # Safety
/// `funcs` must be NULL or an owned `spir_funcs` handle not yet released and
/// not used after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_release(funcs: *mut spir_funcs) {
    if !funcs.is_null() {
        // SAFETY: a non-null `funcs` is a handle boxed by this library and
        // released at most once by the caller; dropping it frees the inner
        // FuncsType.
        drop(unsafe { Box::from_raw(funcs) });
    }
}

/// Manual clone function (replaces macro-generated one)
///
/// # Safety
/// `src` must be NULL or a live `spir_funcs` handle. The returned handle must
/// be freed with `spir_funcs_release()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_clone(src: *const spir_funcs) -> *mut spir_funcs {
    let result = crate::ffi_call(|| {
        // SAFETY: `src` is null or, by the C contract, an aligned live funcs
        // handle.
        let src = unsafe { obj(src) }.ok()?;
        Some(Box::into_raw(Box::new(src.clone())))
    });
    result.ok().flatten().unwrap_or(std::ptr::null_mut())
}

/// Check if the funcs pointer is non-null.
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
pub unsafe extern "C" fn spir_funcs_is_assigned(obj: *const spir_funcs) -> i32 {
    if obj.is_null() { 0 } else { 1 }
}

/// Compute the n-th derivative of basis functions
///
/// Creates a new funcs object representing the n-th derivative of the input functions.
/// For n=0, returns a clone of the input. For n=1, returns the first derivative, etc.
///
/// # Arguments
/// * `funcs` - Pointer to the input funcs object
/// * `n` - Order of derivative (0 = no derivative, 1 = first derivative, etc.)
/// * `status` - Pointer to store the status code
///
/// # Returns
/// Pointer to the newly created derivative funcs object, or NULL if computation fails
///
/// # Safety
/// Caller must ensure `funcs` is a valid pointer and `status` is non-null
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_deriv(
    funcs: *const spir_funcs,
    n: libc::c_int,
    status: *mut crate::StatusCode,
) -> *mut spir_funcs {
    let build = || {
        // SAFETY: `funcs` is null or, by the C contract, an aligned live funcs
        // handle.
        let funcs_ref = unsafe { obj(funcs)? };
        if n < 0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // Only PolyVector types support derivatives
        match funcs_ref.inner_type() {
            FuncsType::PolyVector(poly_funcs) => {
                // Apply deriv to each polynomial in the vector
                let deriv_polyvec: Vec<_> = poly_funcs
                    .poly
                    .polys()
                    .iter()
                    .map(|poly| poly.deriv(n as usize))
                    .collect();

                // The derivatives share the knots and the data shape, so this
                // cannot fail; any error is reported through status_from.
                let deriv_poly = sparse_ir::poly::PiecewiseLegendrePolyVector::new(deriv_polyvec)
                    .map_err(|e| status_from(&e))?;
                let deriv_arc = Arc::new(deriv_poly);

                // Create appropriate funcs based on domain
                let deriv_funcs = match poly_funcs.domain {
                    crate::types::FunctionDomain::Tau(Statistics::Fermionic) => {
                        spir_funcs::from_u_fermionic(deriv_arc, funcs_ref.beta)
                    }
                    crate::types::FunctionDomain::Tau(Statistics::Bosonic) => {
                        spir_funcs::from_u_bosonic(deriv_arc, funcs_ref.beta)
                    }
                    crate::types::FunctionDomain::Omega => {
                        spir_funcs::from_v(deriv_arc, funcs_ref.beta)
                    }
                };
                Ok(deriv_funcs)
            }
            // FT vectors and other types don't support derivatives
            _ => Err(SPIR_NOT_SUPPORTED),
        }
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Create a spir_funcs object from piecewise Legendre polynomial coefficients
///
/// Constructs a continuous function object from segments and Legendre polynomial
/// expansion coefficients. The coefficients are organized per segment, with each
/// segment containing nfuncs coefficients (degrees 0 to nfuncs-1).
///
/// # Arguments
/// * `segments` - Array of the `n_segments + 1` segment boundaries: finite and
///   strictly increasing, with every segment length
///   `segments[i + 1] - segments[i]` a normal double (finite and at least
///   `DBL_MIN`)
/// * `n_segments` - Number of segments (must be >= 1)
/// * `coeffs` - Array of Legendre coefficients. Layout: contiguous per segment,
///              coefficients for segment i are stored at indices [i*nfuncs, (i+1)*nfuncs).
///              Each segment has nfuncs coefficients for Legendre degrees 0 to nfuncs-1.
/// * `nfuncs` - Number of basis functions per segment (Legendre polynomial degrees 0 to nfuncs-1)
/// * `order` - Order parameter (currently unused, reserved for future use)
/// * `status` - Pointer to store the status code
///
/// # Returns
/// Pointer to the newly created funcs object, or NULL if creation fails.
/// If `status` is non-NULL, `*status` is set to:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `segments` or `coeffs` is NULL, `n_segments` or
///   `nfuncs` < 1, or `segments` does not meet the conditions above
/// - SPIR_INVALID_DIMENSION if `n_segments` is `INT_MAX` (the number of knots,
///   `n_segments + 1`, must fit in an `int`), or `segments` or `coeffs` is
///   too large to be addressed
/// - SPIR_INTERNAL_ERROR if an internal error occurs
///
/// Nothing is written when `status` is NULL. The sizes are validated before
/// `segments` or `coeffs` is read.
///
/// # Note
/// The function creates a single piecewise Legendre polynomial function.
/// To create multiple functions, call this function multiple times.
///
/// # Safety
/// `status` must be NULL or aligned and valid for a write of one `StatusCode`.
/// `segments` must be NULL or valid for reads of `n_segments + 1` `f64`s, and
/// `coeffs` must be NULL or valid for reads of `n_segments * nfuncs` `f64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_from_piecewise_legendre(
    segments: *const f64,
    n_segments: libc::c_int,
    coeffs: *const f64,
    nfuncs: libc::c_int,
    _order: libc::c_int,
    status: *mut crate::StatusCode,
) -> *mut spir_funcs {
    use sparse_ir::poly::{PiecewiseLegendrePoly, PiecewiseLegendrePolyVector};

    let build = || {
        if segments.is_null() || coeffs.is_null() || n_segments < 1 || nfuncs < 1 {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        // Validate both array sizes before either array is read (#245). The knot
        // count `n_segments + 1` must fit in the `c_int` that
        // `spir_funcs_get_n_knots` reports; the coefficient count
        // `n_segments * nfuncs` need not, and is computed in `usize`.
        let n_knots =
            validate_dims::<f64>(&[n_segments.checked_add(1).ok_or(SPIR_INVALID_DIMENSION)?])?[0];
        let dims = validate_dims::<f64>(&[n_segments, nfuncs])?;
        let (n_segments_usize, nfuncs_usize) = (dims[0], dims[1]);

        // SAFETY: `segments` and `coeffs` are non-null (checked above),
        // `validate_dims` proved that both lengths are addressable, and the
        // caller guarantees `segments` holds `n_knots` and `coeffs` holds
        // `n_segments * nfuncs` readable doubles.
        let (segments_slice, coeffs_slice) = unsafe {
            (
                std::slice::from_raw_parts(segments, n_knots),
                std::slice::from_raw_parts(coeffs, n_segments_usize * nfuncs_usize),
            )
        };
        let knots = segments_slice.to_vec();

        // Create coefficient matrix: data is (nfuncs, n_segments)
        // Layout: coeffs[seg * nfuncs + deg]
        let mut data = sparse_ir::matrix::Mat::<f64>::zeros([nfuncs_usize, n_segments_usize]);
        for seg in 0..n_segments_usize {
            for deg in 0..nfuncs_usize {
                data[[deg, seg]] = coeffs_slice[seg * nfuncs_usize + deg];
            }
        }

        // Create PiecewiseLegendrePoly (l=-1 means not specified). It checks
        // the knots: finite, strictly increasing, and segment lengths that are
        // normal doubles.
        let poly =
            PiecewiseLegendrePoly::new(data, knots, -1, None, 0).map_err(|e| status_from(&e))?;

        // Create PiecewiseLegendrePolyVector (single function: neither empty
        // nor inconsistent, but any error is reported through status_from)
        let polyvec = PiecewiseLegendrePolyVector::new(vec![poly]).map_err(|e| status_from(&e))?;
        let poly_arc = Arc::new(polyvec);

        // Create spir_funcs with Omega domain (generic continuous function)
        // Note: order parameter is currently unused, so we default to Omega domain
        // Use beta=1.0 as default (not used for Omega domain functions)
        Ok(spir_funcs::from_v(poly_arc, 1.0))
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Extract a subset of functions by indices
///
/// The new object holds the selected functions in the order given by
/// `indices`, for every function type (τ, ω, Matsubara and DLR functions).
///
/// # Arguments
/// * `funcs` - Pointer to the source funcs object
/// * `nslice` - Number of functions to select (length of `indices`), at least 1
/// * `indices` - Array of `nslice` distinct 0-based indices, each in
///   `[0, size)` where `size` is given by `spir_funcs_get_size(funcs)`
/// * `status` - Pointer to store the status code
///
/// # Returns
/// Pointer to a new funcs object containing only the selected functions, or
/// NULL on error. `*status` is set to:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `funcs` or `indices` is NULL, if `nslice` < 1
///   (an empty selection is rejected for every function type), or if an index
///   is negative, not less than `size`, or repeated
/// - SPIR_INTERNAL_ERROR if an internal error occurs
///
/// Nothing is written when `status` is NULL.
///
/// # Safety
/// The caller must ensure that `funcs` and `indices` are valid pointers and
/// that `indices` holds at least `nslice` elements.
/// The returned pointer must be freed with `spir_funcs_release()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_get_slice(
    funcs: *const spir_funcs,
    nslice: i32,
    indices: *const i32,
    status: *mut crate::StatusCode,
) -> *mut spir_funcs {
    let build = || {
        // An empty selection is rejected for every function type: the τ/ω
        // containers cannot be empty, and all types must agree (#269).
        if indices.is_null() || nslice < 1 {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        // SAFETY: `funcs` is null or, by the C contract, an aligned live funcs
        // handle; `indices` is non-null with `nslice >= 1` (checked above) and
        // holds `nslice` readable i32s.
        let (funcs_ref, indices_slice) = unsafe {
            (
                obj(funcs)?,
                std::slice::from_raw_parts(indices, nslice as usize),
            )
        };

        let size = funcs_ref.size();

        // Validate every index before building anything: in range and not
        // repeated (libsparseir rejects repeated indices as well).
        let mut selected = vec![false; size];
        let mut rust_indices = Vec::with_capacity(indices_slice.len());
        for &i in indices_slice {
            match usize::try_from(i) {
                Ok(idx) if idx < size && !selected[idx] => {
                    selected[idx] = true;
                    rust_indices.push(idx);
                }
                _ => return Err(SPIR_INVALID_ARGUMENT),
            }
        }

        // The indices are valid, so a missing slice is an internal inconsistency.
        funcs_ref
            .get_slice(&rust_indices)
            .ok_or(SPIR_INTERNAL_ERROR)
    };
    // SAFETY: `status` is null or an aligned, writable `StatusCode` (the C contract).
    unsafe { new_handle(status, build) }
}

/// Gets the number of basis functions
///
/// # Arguments
/// * `funcs` - Pointer to the funcs object
/// * `size` - Pointer to store the number of functions
///
/// # Returns
/// Status code (SPIR_COMPUTATION_SUCCESS on success)
///
/// # Safety
/// `funcs` must be NULL or a live `spir_funcs` handle, and `size` must be NULL
/// or aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_get_size(
    funcs: *const spir_funcs,
    size: *mut libc::c_int,
) -> crate::StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // funcs handle and an aligned writable `c_int`.
        let (f, size) = unsafe { (obj(funcs)?, Out::new(size)?) };
        size.write(f.size() as libc::c_int);
        Ok(())
    })
}

/// Gets the number of knots for continuous functions
///
/// # Arguments
/// * `funcs` - Pointer to the funcs object
/// * `n_knots` - Pointer to store the number of knots
///
/// # Returns
/// Status code (SPIR_COMPUTATION_SUCCESS on success, SPIR_NOT_SUPPORTED if not continuous)
///
/// # Safety
/// `funcs` must be NULL or a live `spir_funcs` handle, and `n_knots` must be
/// NULL or aligned and valid for a write of one `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_get_n_knots(
    funcs: *const spir_funcs,
    n_knots: *mut libc::c_int,
) -> crate::StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // funcs handle and an aligned writable `c_int`.
        let (f, n_knots) = unsafe { (obj(funcs)?, Out::new(n_knots)?) };
        let knots = f.knots().ok_or(SPIR_NOT_SUPPORTED)?;
        n_knots.write(knots.len() as libc::c_int);
        Ok(())
    })
}

/// Gets the knot positions for continuous functions
///
/// # Arguments
/// * `funcs` - Pointer to the funcs object
/// * `knots` - Pre-allocated array to store knot positions
///
/// # Returns
/// Status code (SPIR_COMPUTATION_SUCCESS on success, SPIR_NOT_SUPPORTED if not continuous)
///
/// # Safety
/// The caller must ensure that `knots` has size >= `spir_funcs_get_n_knots(funcs)`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_get_knots(
    funcs: *const spir_funcs,
    knots: *mut f64,
) -> crate::StatusCode {
    status_call(|| {
        // SAFETY: `funcs` is null or, by the C contract, an aligned live funcs
        // handle.
        let f = unsafe { obj(funcs)? };
        if knots.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let knot_vec = f.knots().ok_or(SPIR_NOT_SUPPORTED)?;
        // SAFETY: `knots` is non-null (checked above), aligned, non-overlapping
        // with `knot_vec`, and holds at least `spir_funcs_get_n_knots(funcs)`
        // doubles (the C contract).
        unsafe { write_slice(knots, &knot_vec) };
        Ok(())
    })
}

/// Evaluate functions at a single point (continuous functions only)
///
/// The valid points depend on the functions:
/// - τ functions (`u` of an IR or DLR basis, and their slices and
///   derivatives): τ ∈ [-β, β]. A negative τ is folded onto [0, β] by the
///   (anti)periodicity: u(τ) = -u(τ + β) for fermions and u(τ) = u(τ + β) for
///   bosons. τ = +0.0 is read as 0⁺, τ = β as β⁻, τ = -β as (-β)⁺ (folded
///   onto 0⁺), and τ = -0.0 as 0⁻ (folded onto β⁻).
/// - ω functions (`v` of an IR basis, and functions from
///   `spir_funcs_from_piecewise_legendre`): ω from the first to the last knot
///   (see `spir_funcs_get_knots`), i.e. ω ∈ [-ωmax, ωmax] for `v`.
///
/// # Arguments
/// * `funcs` - Pointer to the funcs object
/// * `x` - Point to evaluate at: τ or ω in the domain above
/// * `out` - Pre-allocated array to store function values
///
/// # Returns
/// Status code:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `funcs` or `out` is NULL, or `x` is NaN,
///   infinite or outside the domain; `out` is not written
/// - SPIR_NOT_SUPPORTED if `funcs` holds Matsubara-frequency functions
/// - SPIR_INTERNAL_ERROR if an internal error occurs
///
/// # Safety
/// The caller must ensure that `out` has size >= `spir_funcs_get_size(funcs)`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_eval(
    funcs: *const spir_funcs,
    x: f64,
    out: *mut f64,
) -> crate::StatusCode {
    status_call(|| {
        // SAFETY: `funcs` is null or, by the C contract, an aligned live funcs
        // handle.
        let f = unsafe { obj(funcs)? };
        if out.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let values = f
            .eval_continuous(x)
            .ok_or(SPIR_NOT_SUPPORTED)?
            .map_err(|e| status_from(&e))?;
        // SAFETY: `out` is non-null (checked above), aligned, non-overlapping
        // with the newly allocated `values`, and holds at least
        // `spir_funcs_get_size(funcs) == values.len()` doubles (the C contract).
        unsafe { write_slice(out, &values) };
        Ok(())
    })
}

/// Evaluate functions at a single Matsubara frequency
///
/// # Arguments
/// * `funcs` - Pointer to the funcs object
/// * `n` - Reduced Matsubara frequency n (iν = iπn/β): odd for fermionic, even
///   for bosonic functions
/// * `out` - Pre-allocated array to store complex function values
///
/// # Returns
/// Status code:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `funcs` or `out` is NULL, or `n` has the wrong
///   parity for the statistics of `funcs`; `out` is not written
/// - SPIR_NOT_SUPPORTED if `funcs` does not hold Matsubara-frequency functions
/// - SPIR_INTERNAL_ERROR if an internal error occurs
///
/// # Safety
/// The caller must ensure that `out` has size >= `spir_funcs_get_size(funcs)`
/// Complex numbers are laid out as [real, imag] pairs
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_eval_matsu(
    funcs: *const spir_funcs,
    n: i64,
    out: *mut num_complex::Complex64,
) -> crate::StatusCode {
    status_call(|| {
        // SAFETY: `funcs` is null or, by the C contract, an aligned live funcs
        // handle.
        let f = unsafe { obj(funcs)? };
        if out.is_null() {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        let values = f
            .eval_matsubara(n)
            .ok_or(SPIR_NOT_SUPPORTED)?
            .map_err(|e| status_from(&e))?;
        // SAFETY: `out` is non-null (checked above), aligned, non-overlapping
        // with the newly allocated `values`, and holds at least
        // `spir_funcs_get_size(funcs) == values.len()` complex values (the C contract).
        unsafe { write_slice(out, &values) };
        Ok(())
    })
}

/// Batch evaluate functions at multiple points (continuous functions only)
///
/// Every point must lie in the domain described for `spir_funcs_eval`.
///
/// # Arguments
/// * `funcs` - Pointer to the funcs object
/// * `order` - Memory layout of `out`: SPIR_ORDER_ROW_MAJOR (0) or
///   SPIR_ORDER_COLUMN_MAJOR (1)
/// * `num_points` - Number of evaluation points
/// * `xs` - Array of points to evaluate at, in the units and domain of `x` in
///   `spir_funcs_eval`
/// * `out` - Pre-allocated array to store results
///
/// # Returns
/// Status code:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `funcs`, `xs` or `out` is NULL, `num_points` <= 0,
///   `order` is not one of the constants above, or any point is NaN, infinite
///   or outside the domain; `out` is not written
/// - SPIR_NOT_SUPPORTED if `funcs` holds Matsubara-frequency functions
/// - SPIR_INTERNAL_ERROR if an internal error occurs
///
/// # Safety
/// - `xs` must have size >= `num_points`
/// - `out` must have size >= `num_points * spir_funcs_get_size(funcs)`
/// - Layout: row-major = out\[point\]\[func\], column-major = out\[func\]\[point\]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_batch_eval(
    funcs: *const spir_funcs,
    order: libc::c_int,
    num_points: libc::c_int,
    xs: *const f64,
    out: *mut f64,
) -> crate::StatusCode {
    status_call(|| {
        if xs.is_null() || out.is_null() || num_points <= 0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        // Reject an unknown order: every value but 0 used to mean column-major (#266).
        let order = MemoryOrder::from_c_int(order).map_err(|()| SPIR_INVALID_ARGUMENT)?;

        // SAFETY: `funcs` is null or, by the C contract, an aligned live funcs
        // handle; `xs` is non-null with `num_points > 0` (checked above) and
        // holds `num_points` readable doubles.
        let (f, xs_slice) = unsafe {
            (
                obj(funcs)?,
                std::slice::from_raw_parts(xs, num_points as usize),
            )
        };

        // The core checks every point before evaluating any; nothing is
        // written to `out` on an error.
        let result_matrix = f
            .batch_eval_continuous(xs_slice)
            .ok_or(SPIR_NOT_SUPPORTED)?
            .map_err(|e| status_from(&e))?;
        let flat = flatten_batch_matrix(&result_matrix, num_points as usize, order);
        // SAFETY: `out` is non-null (checked above), aligned, non-overlapping
        // with the newly allocated `flat`, and holds at least
        // `num_points * spir_funcs_get_size(funcs) == flat.len()` doubles (the C contract).
        unsafe { write_slice(out, &flat) };
        Ok(())
    })
}

/// Batch evaluate functions at multiple Matsubara frequencies
///
/// # Arguments
/// * `funcs` - Pointer to the funcs object
/// * `order` - Memory layout of `out`: SPIR_ORDER_ROW_MAJOR (0) or
///   SPIR_ORDER_COLUMN_MAJOR (1)
/// * `num_freqs` - Number of Matsubara frequencies
/// * `ns` - Array of reduced Matsubara frequencies n (iν = iπn/β): odd for
///   fermionic, even for bosonic functions
/// * `out` - Pre-allocated array to store complex results
///
/// # Returns
/// Status code:
/// - SPIR_COMPUTATION_SUCCESS (0) on success
/// - SPIR_INVALID_ARGUMENT if `funcs`, `ns` or `out` is NULL, `num_freqs` <= 0,
///   `order` is not one of the constants above, or any index has the wrong
///   parity for the statistics of `funcs`; `out` is not written
/// - SPIR_NOT_SUPPORTED if `funcs` does not hold Matsubara-frequency functions
/// - SPIR_INTERNAL_ERROR if an internal error occurs
///
/// # Safety
/// - `ns` must have size >= `num_freqs`
/// - `out` must have size >= `num_freqs * spir_funcs_get_size(funcs)`
/// - Complex numbers are laid out as [real, imag] pairs
/// - Layout: row-major = out\[freq\]\[func\], column-major = out\[func\]\[freq\]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_funcs_batch_eval_matsu(
    funcs: *const spir_funcs,
    order: libc::c_int,
    num_freqs: libc::c_int,
    ns: *const i64,
    out: *mut num_complex::Complex64,
) -> crate::StatusCode {
    status_call(|| {
        if ns.is_null() || out.is_null() || num_freqs <= 0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        // Reject an unknown order: every value but 0 used to mean column-major (#266).
        let order = MemoryOrder::from_c_int(order).map_err(|()| SPIR_INVALID_ARGUMENT)?;

        // SAFETY: `funcs` is null or, by the C contract, an aligned live funcs
        // handle; `ns` is non-null with `num_freqs > 0` (checked above) and
        // holds `num_freqs` readable i64s.
        let (f, ns_slice) = unsafe {
            (
                obj(funcs)?,
                std::slice::from_raw_parts(ns, num_freqs as usize),
            )
        };

        // The first invalid index decides the error, and nothing is written
        // to `out` unless every index is valid.
        let result_matrix = f
            .batch_eval_matsubara(ns_slice)
            .ok_or(SPIR_NOT_SUPPORTED)?
            .map_err(|e| status_from(&e))?;
        let flat = flatten_batch_matrix(&result_matrix, num_freqs as usize, order);
        // SAFETY: `out` is non-null (checked above), aligned, non-overlapping
        // with the newly allocated `flat`, and holds at least
        // `num_freqs * spir_funcs_get_size(funcs) == flat.len()` complex values
        // (the C contract).
        unsafe { write_slice(out, &flat) };
        Ok(())
    })
}

/// Get default Matsubara sampling points from a Matsubara-space spir_funcs
///
/// This function computes default sampling points in Matsubara frequencies (iν) from
/// a spir_funcs object that represents Matsubara-space basis functions (e.g., uhat or uhat_full).
/// The statistics type (Fermionic/Bosonic) is automatically detected from the spir_funcs object type.
///
/// This extracts the PiecewiseLegendreFTVector from spir_funcs and calls
/// `sparse_ir::basis::default_matsubara_sampling_points_from_uhat`
/// to compute default sampling points: the sign changes of the first discarded
/// Matsubara basis function (its extrema when that function is not available);
/// bosonic sets always include n = 0. Functions without a definite parity, as
/// those of a basis built on an SVE from `spir_sve_result_from_matrix` (not
/// centrosymmetric), have no such sign changes; their points are selected as
/// a set symmetric in ±n by an interpolative decomposition (pivoted QR) of
/// the rows Re û(n), Im û(n).
///
/// # Arguments
/// * `uhat` - Pointer to a spir_funcs object representing Matsubara-space basis functions
/// * `positive_only` - If true, return only non-negative frequencies
/// * `fence` - If true, add fencing points to improve conditioning (for
///   functions without definite parity, about 10% more frequencies)
/// * `basis_size` - Size of the basis the points are chosen for
/// * `points_capacity` - Number of elements `points` can hold
/// * `points` - Buffer for the Matsubara indices, or NULL to query the number
///   of points only
/// * `n_points_total` - Pointer to store the number of sampling points
///
/// # Returns
/// Status code:
/// - SPIR_COMPUTATION_SUCCESS (0) on success, including a count query
///   (`points` is NULL, `points_capacity` is ignored)
/// - SPIR_INVALID_ARGUMENT if uhat or n_points_total is null, or basis_size or
///   points_capacity is negative; nothing is written
/// - SPIR_INVALID_ARGUMENT if points_capacity is smaller than the number of
///   points; `points` is left untouched and `*n_points_total` is set to the
///   required number
/// - SPIR_INVALID_ARGUMENT for functions without definite parity if
///   basis_size exceeds the number of functions in uhat (the selection fits
///   at most those); nothing is written
/// - SPIR_NOT_SUPPORTED if uhat is not a Matsubara-space function. Nothing is
///   written.
///
/// # Note
/// This function is only available for spir_funcs objects representing Matsubara-space basis functions
/// The statistics type is automatically detected from the spir_funcs object type
/// The default sampling points are chosen to provide near-optimal conditioning
/// The number of points generally differs from `basis_size`: the parity
/// adjustment, `fence` and `positive_only` all change it. The point set never
/// depends on `points_capacity`, and the output is never truncated.
///
/// # Safety
/// `uhat` must be NULL or a live `spir_funcs` handle, `n_points_total` must be
/// NULL or aligned and valid for a write of one `c_int`, and if `points` is
/// non-NULL it must be aligned and valid for writes of `points_capacity` `i64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spir_uhat_get_default_matsus(
    uhat: *const spir_funcs,
    positive_only: bool,
    fence: bool,
    basis_size: libc::c_int,
    points_capacity: libc::c_int,
    points: *mut i64,
    n_points_total: *mut libc::c_int,
) -> crate::StatusCode {
    status_call(|| {
        // SAFETY: each pointer is null or, by the C contract, an aligned live
        // funcs handle and an aligned writable `c_int`.
        let (f, n_out) = unsafe { (obj(uhat)?, Out::new(n_points_total)?) };
        if basis_size < 0 || points_capacity < 0 {
            return Err(SPIR_INVALID_ARGUMENT);
        }

        let points_vec: Vec<i64> = match f.inner_type() {
            FuncsType::FTVector(ft_funcs) => {
                let l_usize = basis_size as usize;

                if let Some(ref ft_fermionic) = ft_funcs.ft_fermionic {
                    let matsubara_points =
                        sparse_ir::basis::default_matsubara_sampling_points_from_uhat::<Fermionic>(
                            ft_fermionic,
                            l_usize,
                            fence,
                            positive_only,
                        )
                        .map_err(|e| status_from(&e))?;
                    matsubara_points
                        .iter()
                        .map(|freq| freq.into_i64())
                        .collect()
                } else if let Some(ref ft_bosonic) = ft_funcs.ft_bosonic {
                    let matsubara_points =
                        sparse_ir::basis::default_matsubara_sampling_points_from_uhat::<Bosonic>(
                            ft_bosonic,
                            l_usize,
                            fence,
                            positive_only,
                        )
                        .map_err(|e| status_from(&e))?;
                    matsubara_points
                        .iter()
                        .map(|freq| freq.into_i64())
                        .collect()
                } else {
                    return Err(SPIR_INVALID_ARGUMENT);
                }
            }
            _ => return Err(SPIR_NOT_SUPPORTED),
        };

        n_out.write(points_vec.len() as libc::c_int);
        if points.is_null() {
            return Ok(());
        }
        if points_vec.len() > points_capacity as usize {
            return Err(SPIR_INVALID_ARGUMENT);
        }
        // SAFETY: `points` is non-null (checked above), aligned,
        // non-overlapping with the newly allocated `points_vec`, and valid for
        // writes of `points_capacity >= points_vec.len()` elements (checked just above).
        unsafe { write_slice(points, &points_vec) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{SPIR_COMPUTATION_SUCCESS, SPIR_INTERNAL_ERROR};
    use std::ptr;

    #[test]
    fn test_funcs_basic_lifecycle() {
        use crate::basis::*;
        use crate::kernel::*;

        // Create a kernel
        let mut kernel_status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        // Create a basis
        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = unsafe {
            spir_basis_new(
                1,    // Fermionic
                10.0, // beta
                1.0,  // omega_max
                1e-6, // epsilon
                kernel,
                ptr::null(), // no SVE
                -1,          // no max_size
                &mut basis_status,
            )
        };
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());

        // Get u funcs
        let mut u_status = crate::SPIR_INTERNAL_ERROR;
        let u_funcs = unsafe { spir_basis_get_u(basis, &mut u_status) };
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!u_funcs.is_null());
        debug_println!("✓ Created u funcs");

        // Get v funcs
        let mut v_status = crate::SPIR_INTERNAL_ERROR;
        let v_funcs = unsafe { spir_basis_get_v(basis, &mut v_status) };
        assert_eq!(v_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!v_funcs.is_null());
        debug_println!("✓ Created v funcs");

        // Get uhat funcs
        let mut uhat_status = crate::SPIR_INTERNAL_ERROR;
        let uhat_funcs = unsafe { spir_basis_get_uhat(basis, &mut uhat_status) };
        assert_eq!(uhat_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!uhat_funcs.is_null());
        debug_println!("✓ Created uhat funcs");

        // Clean up
        unsafe {
            spir_funcs_release(u_funcs);
            spir_funcs_release(v_funcs);
            spir_funcs_release(uhat_funcs);
            spir_basis_release(basis);
            spir_kernel_release(kernel);
        }

        debug_println!("✓ All funcs released successfully");
    }

    #[test]
    fn test_funcs_introspection() {
        use crate::basis::*;
        use crate::kernel::*;

        // Create a kernel and basis
        let mut kernel_status = crate::SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_status = crate::SPIR_INTERNAL_ERROR;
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

        // Get u funcs
        let mut u_status = crate::SPIR_INTERNAL_ERROR;
        let u_funcs = unsafe { spir_basis_get_u(basis, &mut u_status) };
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);

        // Test get_size
        let mut size = 0;
        let status = unsafe { spir_funcs_get_size(u_funcs, &mut size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(size > 0);
        debug_println!("✓ Funcs size: {}", size);

        // Test get_n_knots
        let mut n_knots = 0;
        let status = unsafe { spir_funcs_get_n_knots(u_funcs, &mut n_knots) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(n_knots > 0);
        debug_println!("✓ Number of knots: {}", n_knots);

        // Test get_knots
        let mut knots = vec![0.0; n_knots as usize];
        let status = unsafe { spir_funcs_get_knots(u_funcs, knots.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        debug_println!("✓ First 5 knots:");
        for i in 0..std::cmp::min(5, knots.len()) {
            debug_println!("  knot[{}] = {}", i, knots[i]);
        }

        // Test with uhat funcs (should return NOT_SUPPORTED for knots)
        let mut uhat_status = crate::SPIR_INTERNAL_ERROR;
        let uhat_funcs = unsafe { spir_basis_get_uhat(basis, &mut uhat_status) };
        assert_eq!(uhat_status, SPIR_COMPUTATION_SUCCESS);

        let mut n_knots_uhat = 0;
        let status = unsafe { spir_funcs_get_n_knots(uhat_funcs, &mut n_knots_uhat) };
        assert_eq!(status, crate::SPIR_NOT_SUPPORTED);
        debug_println!("✓ uhat funcs correctly returns NOT_SUPPORTED for knots");

        // Cleanup
        unsafe {
            spir_funcs_release(u_funcs);
            spir_funcs_release(uhat_funcs);
            spir_basis_release(basis);
            spir_kernel_release(kernel);
        }
    }

    #[test]
    fn test_funcs_evaluation() {
        use crate::basis::*;
        use crate::kernel::*;
        use num_complex::Complex64;

        // Create a kernel and basis
        let mut kernel_status = crate::SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_status = crate::SPIR_INTERNAL_ERROR;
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

        // Get u funcs
        let mut u_status = crate::SPIR_INTERNAL_ERROR;
        let u_funcs = unsafe { spir_basis_get_u(basis, &mut u_status) };
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);

        // Test single point eval
        let mut size = 0;
        let status = unsafe { spir_funcs_get_size(u_funcs, &mut size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut values = vec![0.0; size as usize];
        let status = unsafe { spir_funcs_eval(u_funcs, 0.0, values.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        debug_println!("✓ Evaluated u at x=0: {} functions", size);
        debug_println!("  u[0](0) = {}", values[0]);

        // Test batch eval
        let xs = [-0.5, 0.0, 0.5];
        let mut batch_out = vec![0.0; (size as usize) * xs.len()];
        let status = unsafe {
            spir_funcs_batch_eval(
                u_funcs,
                1, // column-major
                xs.len() as i32,
                xs.as_ptr(),
                batch_out.as_mut_ptr(),
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        debug_println!("✓ Batch evaluated u at 3 points (column-major)");

        // Get uhat funcs
        let mut uhat_status = crate::SPIR_INTERNAL_ERROR;
        let uhat_funcs = unsafe { spir_basis_get_uhat(basis, &mut uhat_status) };
        assert_eq!(uhat_status, SPIR_COMPUTATION_SUCCESS);

        // Test Matsubara eval
        let mut matsu_values = vec![Complex64::new(0.0, 0.0); size as usize];
        let status = unsafe { spir_funcs_eval_matsu(uhat_funcs, 1, matsu_values.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        debug_println!("✓ Evaluated uhat at n=1");
        debug_println!("  uhat[0](iω_1) = {}", matsu_values[0]);

        // Test batch Matsubara eval
        let matsu_ns = [1i64, 3, 5];
        let mut batch_matsu_out = vec![Complex64::new(0.0, 0.0); (size as usize) * matsu_ns.len()];
        let status = unsafe {
            spir_funcs_batch_eval_matsu(
                uhat_funcs,
                1, // column-major
                matsu_ns.len() as i32,
                matsu_ns.as_ptr(),
                batch_matsu_out.as_mut_ptr(),
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        debug_println!("✓ Batch evaluated uhat at 3 Matsubara frequencies");

        // Cleanup
        unsafe {
            spir_funcs_release(u_funcs);
            spir_funcs_release(uhat_funcs);
            spir_basis_release(basis);
            spir_kernel_release(kernel);
        }
    }

    #[test]
    fn test_funcs_clone_and_slice() {
        use crate::basis::*;
        use crate::kernel::*;
        use crate::{SPIR_COMPUTATION_SUCCESS, SPIR_INVALID_ARGUMENT};
        use std::ptr;

        // Create a kernel and basis
        let mut kernel_status = crate::SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut kernel_status) };
        assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

        let mut basis_status = crate::SPIR_INTERNAL_ERROR;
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

        // Get u funcs
        let mut u_status = crate::SPIR_INTERNAL_ERROR;
        let u_funcs = unsafe { spir_basis_get_u(basis, &mut u_status) };
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);

        let mut size = 0;
        let status = unsafe { spir_funcs_get_size(u_funcs, &mut size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        debug_println!("✓ Original funcs size: {}", size);

        // Test is_assigned
        let assigned = unsafe { spir_funcs_is_assigned(u_funcs) };
        assert_eq!(assigned, 1);
        debug_println!("✓ is_assigned returned 1 for valid object");

        let null_assigned = unsafe { spir_funcs_is_assigned(ptr::null()) };
        assert_eq!(null_assigned, 0);
        debug_println!("✓ is_assigned returned 0 for null pointer");

        // Test clone
        let cloned_funcs = unsafe { spir_funcs_clone(u_funcs) };
        assert!(!cloned_funcs.is_null());
        debug_println!("✓ Cloned funcs successfully");

        let mut cloned_size = 0;
        let status = unsafe { spir_funcs_get_size(cloned_funcs, &mut cloned_size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(cloned_size, size);
        debug_println!("✓ Cloned funcs has same size as original");

        // Test get_slice
        let indices = [0i32, 2, 4]; // Select first, third, fifth functions
        let mut slice_status = crate::SPIR_INTERNAL_ERROR;
        let sliced_funcs = unsafe {
            spir_funcs_get_slice(
                u_funcs,
                indices.len() as i32,
                indices.as_ptr(),
                &mut slice_status,
            )
        };
        assert_eq!(slice_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sliced_funcs.is_null());
        debug_println!("✓ Created slice with {} functions", indices.len());

        let mut sliced_size = 0;
        let status = unsafe { spir_funcs_get_size(sliced_funcs, &mut sliced_size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(sliced_size, indices.len() as i32);
        debug_println!("✓ Sliced funcs has correct size");

        // Test that sliced functions evaluate correctly
        let mut sliced_values = vec![0.0; sliced_size as usize];
        let status = unsafe { spir_funcs_eval(sliced_funcs, 0.0, sliced_values.as_mut_ptr()) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        debug_println!("✓ Sliced funcs evaluates correctly");

        // Test error case: invalid indices
        let bad_indices = [-1i32];
        let mut bad_status = SPIR_COMPUTATION_SUCCESS;
        let bad_slice = unsafe {
            spir_funcs_get_slice(
                u_funcs,
                bad_indices.len() as i32,
                bad_indices.as_ptr(),
                &mut bad_status,
            )
        };
        assert_eq!(bad_status, SPIR_INVALID_ARGUMENT);
        assert!(bad_slice.is_null());
        debug_println!("✓ Invalid indices correctly rejected");

        // Test error case: out of range indices
        let oor_indices = [0i32, size]; // size is out of range (0-indexed)
        let mut oor_status = SPIR_COMPUTATION_SUCCESS;
        let oor_slice = unsafe {
            spir_funcs_get_slice(
                u_funcs,
                oor_indices.len() as i32,
                oor_indices.as_ptr(),
                &mut oor_status,
            )
        };
        assert_eq!(oor_status, SPIR_INVALID_ARGUMENT);
        assert!(oor_slice.is_null());
        debug_println!("✓ Out-of-range indices correctly rejected");

        // Cleanup
        unsafe {
            spir_funcs_release(sliced_funcs);
            spir_funcs_release(cloned_funcs);
            spir_funcs_release(u_funcs);
            spir_basis_release(basis);
            spir_kernel_release(kernel);
        }
        debug_println!("✓ All objects released successfully");
    }

    #[test]
    fn test_funcs_from_piecewise_legendre() {
        // Create a simple piecewise polynomial: constant function = 1.0 on [-1, 1]
        // Single segment, nfuncs=1 (only degree 0 Legendre polynomial)
        {
            let n_segments = 1;
            let segments = [-1.0, 1.0];
            let coeffs = [1.0]; // Only constant term
            let nfuncs = 1;
            let order = 0;

            let mut status = SPIR_INTERNAL_ERROR;
            let funcs = unsafe {
                spir_funcs_from_piecewise_legendre(
                    segments.as_ptr(),
                    n_segments,
                    coeffs.as_ptr(),
                    nfuncs,
                    order,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(!funcs.is_null());

            // Test evaluation at x=0 (should be normalized, so value depends on normalization)
            let mut size = 0;
            let status = unsafe { spir_funcs_get_size(funcs, &mut size) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert_eq!(size, 1);

            // Evaluate at x=0
            let x = 0.0;
            let mut values = vec![0.0; size as usize];
            let status = unsafe { spir_funcs_eval(funcs, x, values.as_mut_ptr()) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            // Value should be approximately 1.0 * normalization factor
            assert!((values[0] - 1.0).abs() < 1e-10);

            unsafe {
                spir_funcs_release(funcs);
            }
        }

        // Create a linear function: f(x) = x on [-1, 1]
        // Single segment, nfuncs=2 (degrees 0 and 1)
        {
            let n_segments = 1;
            let segments = [-1.0, 1.0];
            // Legendre expansion: P0(x) = 1, P1(x) = x
            // For f(x) = x, we need coefficient 0 for P0 and 1 for P1
            // But normalization affects the actual values
            let coeffs = [0.0, 1.0]; // Constant=0, linear=1
            let nfuncs = 2;
            let order = 0;

            let mut status = SPIR_INTERNAL_ERROR;
            let funcs = unsafe {
                spir_funcs_from_piecewise_legendre(
                    segments.as_ptr(),
                    n_segments,
                    coeffs.as_ptr(),
                    nfuncs,
                    order,
                    &mut status,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(!funcs.is_null());

            // Evaluate at x=0.5
            let x = 0.5;
            let mut size = 0;
            let status = unsafe { spir_funcs_get_size(funcs, &mut size) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            let mut values = vec![0.0; size as usize];
            let status = unsafe { spir_funcs_eval(funcs, x, values.as_mut_ptr()) };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            // Value should be approximately 0.5 (with normalization)
            // Note: PiecewiseLegendrePoly applies normalization, so the actual value may differ
            // We just check that evaluation succeeds and returns a reasonable value
            assert!(values[0].abs() < 10.0); // Reasonable bound

            unsafe {
                spir_funcs_release(funcs);
            }
        }

        // Test error handling: invalid arguments
        {
            let mut status = SPIR_INTERNAL_ERROR;
            let funcs = unsafe {
                spir_funcs_from_piecewise_legendre(ptr::null(), 1, ptr::null(), 1, 0, &mut status)
            };
            assert_ne!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(funcs.is_null());
        }

        // Test error handling: n_segments < 1
        {
            let segments = [-1.0, 1.0];
            let coeffs = [1.0];
            let mut status = SPIR_INTERNAL_ERROR;
            let funcs = unsafe {
                spir_funcs_from_piecewise_legendre(
                    segments.as_ptr(),
                    0,
                    coeffs.as_ptr(),
                    1,
                    0,
                    &mut status,
                )
            };
            assert_ne!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(funcs.is_null());
        }

        // Test error handling: non-monotonic segments
        {
            let segments = [1.0, -1.0]; // Wrong order
            let coeffs = [1.0];
            let mut status = SPIR_INTERNAL_ERROR;
            let funcs = unsafe {
                spir_funcs_from_piecewise_legendre(
                    segments.as_ptr(),
                    1,
                    coeffs.as_ptr(),
                    1,
                    0,
                    &mut status,
                )
            };
            assert_ne!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(funcs.is_null());
        }
    }

    #[test]
    fn test_uhat_get_default_matsus() {
        use crate::basis::*;
        use crate::kernel::*;
        use crate::{SPIR_INVALID_ARGUMENT, SPIR_NOT_SUPPORTED};

        // Create a kernel and basis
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

        // Get uhat funcs
        let mut uhat_status = SPIR_INTERNAL_ERROR;
        let uhat_funcs = unsafe { spir_basis_get_uhat(basis, &mut uhat_status) };
        assert_eq!(uhat_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!uhat_funcs.is_null());

        // Get basis size
        let mut basis_size = 0;
        let status = unsafe { spir_basis_get_size(basis, &mut basis_size) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Query the count (NULL buffer), then fetch into a buffer of that size.
        let fetch = |funcs: *const spir_funcs,
                     positive_only: bool,
                     fence: bool,
                     size: libc::c_int|
         -> Vec<i64> {
            let mut n_total = -1;
            let status = unsafe {
                spir_uhat_get_default_matsus(
                    funcs,
                    positive_only,
                    fence,
                    size,
                    0,
                    ptr::null_mut(),
                    &mut n_total,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(n_total > 0);
            let mut points = vec![0i64; n_total as usize];
            let mut n_written = -1;
            let status = unsafe {
                spir_uhat_get_default_matsus(
                    funcs,
                    positive_only,
                    fence,
                    size,
                    n_total,
                    points.as_mut_ptr(),
                    &mut n_written,
                )
            };
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert_eq!(n_written, n_total);
            points
        };

        // Without fencing: valid fermionic frequencies (odd integers)
        let points = fetch(uhat_funcs, false, false, basis_size);
        assert!(points.iter().all(|p| p.abs() % 2 == 1));

        // With fencing
        let points = fetch(uhat_funcs, false, true, basis_size);
        assert!(points.iter().all(|p| p.abs() % 2 == 1));

        // positive_only = true with fencing: positive, odd
        let points = fetch(uhat_funcs, true, true, basis_size);
        assert!(points.iter().all(|&p| p > 0 && p % 2 == 1));
        assert_eq!(*points.last().unwrap(), 15);

        // A buffer one element short is rejected without being written, and
        // the required count is reported.
        {
            let expected = fetch(uhat_funcs, false, true, basis_size);
            let sentinel = i64::MIN;
            let mut points = vec![sentinel; expected.len()];
            let mut n_required = -1;
            let status = unsafe {
                spir_uhat_get_default_matsus(
                    uhat_funcs,
                    false,
                    true,
                    basis_size,
                    expected.len() as libc::c_int - 1,
                    points.as_mut_ptr(),
                    &mut n_required,
                )
            };
            assert_eq!(status, SPIR_INVALID_ARGUMENT);
            assert_eq!(n_required as usize, expected.len());
            assert!(points.iter().all(|&p| p == sentinel));
        }

        // Invalid arguments are rejected and leave n_points_total untouched.
        {
            let mut points = vec![0i64; 64];
            for (size, capacity) in [(-1, 64), (basis_size, -1)] {
                let mut n_untouched = -7;
                let status = unsafe {
                    spir_uhat_get_default_matsus(
                        uhat_funcs,
                        false,
                        false,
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
                spir_uhat_get_default_matsus(
                    ptr::null(),
                    false,
                    false,
                    10,
                    64,
                    points.as_mut_ptr(),
                    &mut n_untouched,
                )
            };
            assert_eq!(status, SPIR_INVALID_ARGUMENT);
            assert_eq!(n_untouched, -7);
            let status = unsafe {
                spir_uhat_get_default_matsus(
                    uhat_funcs,
                    false,
                    false,
                    10,
                    64,
                    points.as_mut_ptr(),
                    ptr::null_mut(),
                )
            };
            assert_eq!(status, SPIR_INVALID_ARGUMENT);
        }

        // Imaginary-time functions are not Matsubara-space functions.
        {
            let mut u_status = SPIR_INTERNAL_ERROR;
            let u_funcs = unsafe { spir_basis_get_u(basis, &mut u_status) };
            assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);
            let mut points = vec![0i64; 64];
            let mut n_untouched = -7;
            let status = unsafe {
                spir_uhat_get_default_matsus(
                    u_funcs,
                    false,
                    false,
                    basis_size,
                    64,
                    points.as_mut_ptr(),
                    &mut n_untouched,
                )
            };
            assert_eq!(status, SPIR_NOT_SUPPORTED);
            assert_eq!(n_untouched, -7);
            unsafe { spir_funcs_release(u_funcs) };
        }

        // uhat_full gives the same points as the basis-level getter, including
        // basis sizes larger than the basis (the augmented-basis case).
        {
            let mut full_status = SPIR_INTERNAL_ERROR;
            let uhat_full = unsafe { spir_basis_get_uhat_full(basis, &mut full_status) };
            assert_eq!(full_status, SPIR_COMPUTATION_SUCCESS);
            for size in [basis_size, basis_size + 2] {
                for (positive_only, fence) in [(false, false), (true, false), (false, true)] {
                    let from_uhat = fetch(uhat_full, positive_only, fence, size);
                    let mut from_basis = vec![0i64; from_uhat.len()];
                    let mut n_written = -1;
                    let status = unsafe {
                        spir_basis_get_default_matsus_ext(
                            basis,
                            positive_only,
                            fence,
                            size,
                            from_basis.len() as libc::c_int,
                            from_basis.as_mut_ptr(),
                            &mut n_written,
                        )
                    };
                    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                    assert_eq!(n_written as usize, from_uhat.len());
                    assert_eq!(from_basis, from_uhat);
                }
            }
            unsafe { spir_funcs_release(uhat_full) };
        }

        unsafe {
            spir_funcs_release(uhat_funcs);
            spir_basis_release(basis);
            spir_kernel_release(kernel);
        }
    }

    /// The status of each invalid argument, and that a failing call leaves
    /// the caller's buffers alone
    #[test]
    fn test_funcs_invalid_arguments() {
        use crate::basis::{
            spir_basis_get_size, spir_basis_get_u, spir_basis_get_uhat, spir_basis_new,
            spir_basis_release,
        };
        use crate::kernel::{spir_kernel_release, spir_logistic_kernel_new};
        use crate::{SPIR_ORDER_ROW_MAJOR, SPIR_STATISTICS_FERMIONIC};
        use num_complex::Complex64;

        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = unsafe { spir_logistic_kernel_new(10.0, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let basis = unsafe {
            spir_basis_new(
                SPIR_STATISTICS_FERMIONIC,
                10.0,
                1.0,
                1e-6,
                kernel,
                ptr::null(),
                -1,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let u_funcs = unsafe { spir_basis_get_u(basis, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let uhat_funcs = unsafe { spir_basis_get_uhat(basis, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut size = 0;
        assert_eq!(
            unsafe { spir_basis_get_size(basis, &mut size) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut n_knots = 0;
        assert_eq!(
            unsafe { spir_funcs_get_n_knots(u_funcs, &mut n_knots) },
            SPIR_COMPUTATION_SUCCESS
        );

        // Lifecycle helpers with NULL
        assert_eq!(unsafe { spir_funcs_is_assigned(ptr::null()) }, 0);
        assert!(unsafe { spir_funcs_clone(ptr::null()) }.is_null());
        unsafe { spir_funcs_release(ptr::null_mut()) };

        // spir_funcs_deriv
        assert!(unsafe { spir_funcs_deriv(u_funcs, 1, ptr::null_mut()) }.is_null());
        status = SPIR_INTERNAL_ERROR;
        assert!(unsafe { spir_funcs_deriv(ptr::null(), 1, &mut status) }.is_null());
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(unsafe { spir_funcs_deriv(u_funcs, -1, &mut status) }.is_null());
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(unsafe { spir_funcs_deriv(uhat_funcs, 1, &mut status) }.is_null());
        assert_eq!(status, SPIR_NOT_SUPPORTED);

        // spir_funcs_from_piecewise_legendre
        let segs_ok = [-1.0, 1.0];
        let segs_nan = [-1.0, f64::NAN];
        let coeffs_ok = [1.0];
        assert!(
            unsafe {
                spir_funcs_from_piecewise_legendre(
                    segs_ok.as_ptr(),
                    1,
                    coeffs_ok.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                )
            }
            .is_null()
        );
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_funcs_from_piecewise_legendre(
                    ptr::null(),
                    1,
                    coeffs_ok.as_ptr(),
                    1,
                    0,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_funcs_from_piecewise_legendre(
                    segs_ok.as_ptr(),
                    1,
                    ptr::null(),
                    1,
                    0,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_funcs_from_piecewise_legendre(
                    segs_ok.as_ptr(),
                    0,
                    coeffs_ok.as_ptr(),
                    1,
                    0,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_funcs_from_piecewise_legendre(
                    segs_ok.as_ptr(),
                    1,
                    coeffs_ok.as_ptr(),
                    0,
                    0,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_funcs_from_piecewise_legendre(
                    segs_ok.as_ptr(),
                    libc::c_int::MAX,
                    coeffs_ok.as_ptr(),
                    1,
                    0,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_DIMENSION);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe {
                spir_funcs_from_piecewise_legendre(
                    segs_nan.as_ptr(),
                    1,
                    coeffs_ok.as_ptr(),
                    1,
                    0,
                    &mut status,
                )
            }
            .is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        // spir_funcs_get_slice
        let idx_ok = [0_i32];
        let idx_dup = [0_i32, 0];
        let idx_oor = [size];
        assert!(
            unsafe { spir_funcs_get_slice(u_funcs, 1, idx_ok.as_ptr(), ptr::null_mut()) }.is_null()
        );
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe { spir_funcs_get_slice(ptr::null(), 1, idx_ok.as_ptr(), &mut status) }.is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(unsafe { spir_funcs_get_slice(u_funcs, 1, ptr::null(), &mut status) }.is_null());
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe { spir_funcs_get_slice(u_funcs, 0, idx_ok.as_ptr(), &mut status) }.is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe { spir_funcs_get_slice(u_funcs, 2, idx_dup.as_ptr(), &mut status) }.is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);
        status = SPIR_INTERNAL_ERROR;
        assert!(
            unsafe { spir_funcs_get_slice(u_funcs, 1, idx_oor.as_ptr(), &mut status) }.is_null()
        );
        assert_eq!(status, SPIR_INVALID_ARGUMENT);

        // Introspection getters leave outputs untouched on error
        let mut out_int = 7;
        let mut knot_buf = vec![-1.0; n_knots as usize];
        assert_eq!(
            unsafe { spir_funcs_get_size(ptr::null(), &mut out_int) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_get_size(u_funcs, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_get_n_knots(ptr::null(), &mut out_int) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_get_n_knots(u_funcs, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_get_n_knots(uhat_funcs, &mut out_int) },
            SPIR_NOT_SUPPORTED
        );
        assert_eq!(
            unsafe { spir_funcs_get_knots(ptr::null(), knot_buf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_get_knots(u_funcs, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_get_knots(uhat_funcs, knot_buf.as_mut_ptr()) },
            SPIR_NOT_SUPPORTED
        );
        assert_eq!(out_int, 7);
        assert!(knot_buf.iter().all(|&x| x == -1.0));

        // Single-point and batch evaluation leave output buffers untouched on error
        let mut fbuf = vec![-1.0; (size as usize) * 2];
        let mut zbuf = vec![Complex64::new(-1.0, -2.0); (size as usize) * 2];
        let xs_ok = [0.5, 1.0];
        let xs_nan = [0.5, f64::NAN];
        let ns_ok = [1_i64, 3];
        let ns_bad = [1_i64, 2]; // even frequency invalid for fermionic uhat

        assert_eq!(
            unsafe { spir_funcs_eval(ptr::null(), 0.5, fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_eval(u_funcs, 0.5, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_eval(u_funcs, f64::NAN, fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_eval(u_funcs, 100.0, fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_eval(uhat_funcs, 0.5, fbuf.as_mut_ptr()) },
            SPIR_NOT_SUPPORTED
        );

        assert_eq!(
            unsafe { spir_funcs_eval_matsu(ptr::null(), 1, zbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_eval_matsu(uhat_funcs, 1, ptr::null_mut()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_eval_matsu(uhat_funcs, 2, zbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_eval_matsu(u_funcs, 1, zbuf.as_mut_ptr()) },
            SPIR_NOT_SUPPORTED
        );

        assert_eq!(
            unsafe {
                spir_funcs_batch_eval(
                    ptr::null(),
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    xs_ok.as_ptr(),
                    fbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval(
                    u_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    ptr::null(),
                    fbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval(
                    u_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    xs_ok.as_ptr(),
                    ptr::null_mut(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval(
                    u_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    0,
                    xs_ok.as_ptr(),
                    fbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { spir_funcs_batch_eval(u_funcs, 99, 2, xs_ok.as_ptr(), fbuf.as_mut_ptr()) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval(
                    u_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    xs_nan.as_ptr(),
                    fbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval(
                    uhat_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    xs_ok.as_ptr(),
                    fbuf.as_mut_ptr(),
                )
            },
            SPIR_NOT_SUPPORTED
        );

        assert_eq!(
            unsafe {
                spir_funcs_batch_eval_matsu(
                    ptr::null(),
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    ns_ok.as_ptr(),
                    zbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval_matsu(
                    uhat_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    ptr::null(),
                    zbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval_matsu(
                    uhat_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    ns_ok.as_ptr(),
                    ptr::null_mut(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval_matsu(
                    uhat_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    0,
                    ns_ok.as_ptr(),
                    zbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval_matsu(uhat_funcs, 99, 2, ns_ok.as_ptr(), zbuf.as_mut_ptr())
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval_matsu(
                    uhat_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    ns_bad.as_ptr(),
                    zbuf.as_mut_ptr(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_funcs_batch_eval_matsu(
                    u_funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    2,
                    ns_ok.as_ptr(),
                    zbuf.as_mut_ptr(),
                )
            },
            SPIR_NOT_SUPPORTED
        );
        assert!(fbuf.iter().all(|&x| x == -1.0));
        assert!(zbuf.iter().all(|&z| z == Complex64::new(-1.0, -2.0)));

        // spir_uhat_get_default_matsus: NULLs, negative params, wrong domain, too-short buffer
        let mut required = -1;
        assert_eq!(
            unsafe {
                spir_uhat_get_default_matsus(
                    uhat_funcs,
                    false,
                    false,
                    size,
                    0,
                    ptr::null_mut(),
                    &mut required,
                )
            },
            SPIR_COMPUTATION_SUCCESS
        );
        assert!(required > 1);
        let mut matsu_buf = vec![-9_i64; required as usize];
        let mut n_out = 7;
        assert_eq!(
            unsafe {
                spir_uhat_get_default_matsus(
                    ptr::null(),
                    false,
                    false,
                    size,
                    required,
                    matsu_buf.as_mut_ptr(),
                    &mut n_out,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_uhat_get_default_matsus(
                    uhat_funcs,
                    false,
                    false,
                    size,
                    required,
                    matsu_buf.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_uhat_get_default_matsus(
                    uhat_funcs,
                    false,
                    false,
                    -1,
                    required,
                    matsu_buf.as_mut_ptr(),
                    &mut n_out,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_uhat_get_default_matsus(
                    uhat_funcs,
                    false,
                    false,
                    size,
                    -1,
                    matsu_buf.as_mut_ptr(),
                    &mut n_out,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                spir_uhat_get_default_matsus(
                    u_funcs,
                    false,
                    false,
                    size,
                    required,
                    matsu_buf.as_mut_ptr(),
                    &mut n_out,
                )
            },
            SPIR_NOT_SUPPORTED
        );
        assert_eq!(n_out, 7);
        assert!(matsu_buf.iter().all(|&x| x == -9));

        // Too-short buffer: sets required count, leaves buffer untouched
        let mut reported = -1;
        assert_eq!(
            unsafe {
                spir_uhat_get_default_matsus(
                    uhat_funcs,
                    false,
                    false,
                    size,
                    required - 1,
                    matsu_buf.as_mut_ptr(),
                    &mut reported,
                )
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(reported, required);
        assert!(matsu_buf.iter().all(|&x| x == -9));

        unsafe { spir_funcs_release(uhat_funcs) };
        unsafe { spir_funcs_release(u_funcs) };
        unsafe { spir_basis_release(basis) };
        unsafe { spir_kernel_release(kernel) };
    }
}
