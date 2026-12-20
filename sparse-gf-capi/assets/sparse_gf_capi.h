#pragma once


#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#define SPIR_ORDER_ROW_MAJOR 0

#define SPIR_ORDER_COLUMN_MAJOR 1

#define SPIR_STATISTICS_BOSONIC 0

#define SPIR_STATISTICS_FERMIONIC 1

#define SPIR_TWORK_FLOAT64 0

#define SPIR_TWORK_FLOAT64X2 1

#define SPIR_TWORK_AUTO -1

/**
 * Opaque basis type for C API (compatible with libsparseir)
 *
 * Represents a finite temperature basis (IR or DLR).
 *
 * Note: Named `spir_basis` to match libsparseir C++ API exactly.
 */
typedef struct spir_basis spir_basis;

/**
 * Opaque funcs type for C API (compatible with libsparseir)
 *
 * Wraps piecewise Legendre polynomial representations:
 * - PiecewiseLegendrePolyVector for u and v
 * - PiecewiseLegendreFTVector for uhat
 *
 * Note: Named `spir_funcs` to match libsparseir C++ API exactly.
 */
typedef struct spir_funcs spir_funcs;

/**
 * Opaque kernel type for C API (compatible with libsparseir)
 *
 * This is a tagged union that can hold either LogisticKernel or RegularizedBoseKernel.
 * The actual type is determined by which constructor was used.
 *
 * Note: Named `spir_kernel` to match libsparseir C++ API exactly.
 */
typedef struct spir_kernel spir_kernel;

/**
 * Sampling type for C API (unified type for all domains)
 *
 * This wraps different sampling implementations:
 * - TauSampling (for tau-domain)
 * - MatsubaraSampling (for Matsubara frequencies, full range or positive-only)
 */
typedef struct spir_sampling spir_sampling;

/**
 * Opaque SVE result type for C API (compatible with libsparseir)
 *
 * Contains singular values and singular functions from SVE computation.
 *
 * Note: Named `spir_sve_result` to match libsparseir C++ API exactly.
 */
typedef struct spir_sve_result spir_sve_result;

/**
 * Error codes for C API (compatible with libsparseir)
 */
typedef int StatusCode;

/**
 * Opaque thread pool handle for explicit parallel execution in the C API
 *
 * Owns a `threadteam::Pool` with a caller-specified number of worker threads
 * and lends an execution budget (`threadteam::Exec`) to `*_threadpool` calls.
 * The handle has unique ownership: create it with `spir_threadpool_new` and
 * destroy it with `spir_threadpool_destroy`.
 *
 * Note: The internal structure is hidden using a void pointer so no Rust or
 * scheduler types are exposed to C.
 */
typedef struct spir_threadpool {
  const void *_private;
} spir_threadpool;

/**
 * Opaque pointer type for GEMM backend handle
 *
 * This type wraps a `GemmBackendHandle` and provides a C-compatible interface.
 * The handle can be created, cloned, and passed to evaluate/fit functions.
 *
 * Note: The internal structure is hidden using a void pointer to prevent exposing GemmBackendHandle to C.
 */
typedef struct spir_gemm_backend {
  const void *_private;
} spir_gemm_backend;

/**
 * Complex number type for C API (compatible with C's double complex)
 *
 * This type is compatible with C99's `double complex` and C++'s `std::complex<double>`.
 * Layout: `{double re; double im;}` with standard alignment.
 */
typedef struct Complex64 {
  double re;
  double im;
} Complex64;

/**
 * Opaque minimal pole representation for C API
 *
 * Holds complex poles `ξ_j`, residues `A_j` and a constant `C` with
 * `G(z) ≈ Σ_j A_j / (z - ξ_j) + C`.
 */
typedef struct spir_pole_repr {
  const void *_private;
} spir_pole_repr;

#define SPIR_COMPUTATION_SUCCESS 0

#define SPIR_GET_IMPL_FAILED -1

#define SPIR_INVALID_DIMENSION -2

#define SPIR_INPUT_DIMENSION_MISMATCH -3

#define SPIR_OUTPUT_DIMENSION_MISMATCH -4

#define SPIR_NOT_SUPPORTED -5

#define SPIR_INVALID_ARGUMENT -6

#define SPIR_INTERNAL_ERROR -7

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Manual release function (replaces macro-generated one)
 *
 * # Safety
 * `basis` must be NULL or an owned `spir_basis` handle not yet released and
 * not used after this call.
 */
 void spir_basis_release(struct spir_basis *basis);

/**
 * Manual clone function (replaces macro-generated one)
 *
 * # Safety
 * `src` must be NULL or a live `spir_basis` handle. The returned handle must
 * be freed with `spir_basis_release()`.
 */
 struct spir_basis *spir_basis_clone(const struct spir_basis *src);

/**
 * Check if the basis pointer is non-null.
 *
 * Note: This only performs a null check. It cannot detect dangling
 * pointers; dereferencing an arbitrary non-null pointer would be
 * undefined behaviour that `catch_unwind` cannot reliably catch.
 *
 * # Returns
 * 1 if the pointer is non-null, 0 otherwise
 *
 * # Safety
 * Only inspects `obj` for null; does not dereference it.
 */
 int32_t spir_basis_is_assigned(const struct spir_basis *obj);

/**
 * Create a finite temperature basis (libsparseir compatible)
 *
 * # Arguments
 * * `statistics` - 0 for Bosonic, 1 for Fermionic
 * * `beta` - Inverse temperature (must be > 0)
 * * `omega_max` - Frequency cutoff (must be > 0)
 * * `epsilon` - Accuracy target (must be > 0)
 * * `k` - Kernel object (required; its Λ must equal beta * omega_max)
 * * `sve` - Pre-computed SVE result (can be NULL, will compute if needed)
 * * `max_size` - Maximum basis size (-1 for no limit). It truncates the basis,
 *   not the SVE (also when `sve` is NULL and the SVE is computed here): the
 *   default sampling points and `spir_basis_get_uhat_full` use the SVE
 *   functions beyond the basis
 * * `status` - Pointer to store status code
 *
 * # Returns
 * * Pointer to basis object, or NULL on failure
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `k` is NULL, `statistics` is invalid,
 *     `beta`, `omega_max` or `epsilon` is not positive and finite,
 *     `epsilon` is 1 or more, `max_size` is 0, the lambda of `k` differs
 *     from `beta * omega_max` by more than
 *     `1e-10 * max(|lambda|, |beta * omega_max|, 1)` (a relative 1e-10
 *     with an absolute floor), `sve` is not an SVE on
 *     [-1, 1] × [-1, 1] (e.g. from `spir_sve_result_from_matrix` with other
 *     segments), or `sve` is NULL and the discretized kernel has a
 *     non-finite entry (e.g. a `RegularizedBoseKernel` with a tiny lambda)
 *   - `SPIR_NOT_SUPPORTED` (-5) if `k` is a `RegularizedBoseKernel` and
 *     `statistics` is fermionic: that kernel supports bosonic statistics
 *     only
 *   - `SPIR_INTERNAL_ERROR` (-7) if the SVE cannot be computed (an SVD does
 *     not converge) or an internal panic occurs
 *
 * # Safety
 * The caller must ensure `status` is a valid pointer.
 */

struct spir_basis *spir_basis_new(int statistics,
                                  double beta,
                                  double omega_max,
                                  double epsilon,
                                  const struct spir_kernel *k,
                                  const struct spir_sve_result *sve,
                                  int max_size,
                                  StatusCode *status);

/**
 * Create a finite temperature basis using a caller-owned thread pool
 *
 * Identical to `spir_basis_new`, except when `sve` is NULL the SVE computation
 * runs its parallel regions on `pool` with up to `num_threads` threads instead
 * of running sequentially on the calling thread. Every output value is computed
 * by the same operations regardless of thread count, so the resulting basis is
 * bitwise identical to `spir_basis_new`.
 *
 * # Arguments
 * * `statistics` - 0 for Bosonic, 1 for Fermionic
 * * `beta` - Inverse temperature (must be > 0)
 * * `omega_max` - Frequency cutoff (must be > 0)
 * * `epsilon` - Accuracy target (must be > 0)
 * * `k` - Kernel object (required; its Λ must equal beta * omega_max)
 * * `sve` - Pre-computed SVE result (can be NULL, will compute on `pool` if needed)
 * * `max_size` - Maximum basis size (-1 for no limit)
 * * `pool` - Thread pool handle created by `spir_threadpool_new` (must not be NULL)
 * * `num_threads` - Thread budget for this call (must be in `1..=1024`; budgets
 *   larger than the pool's worker count are clamped to the pool's width)
 * * `status` - Pointer to store status code
 *
 * # Returns
 * * Pointer to basis object, or NULL on failure
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `k` or `pool` is NULL, `num_threads` is
 *     `<= 0` or `> 1024`, or any argument validation of `spir_basis_new` fails
 *   - `SPIR_NOT_SUPPORTED` (-5) if `k` is a `RegularizedBoseKernel` and
 *     `statistics` is fermionic
 *   - `SPIR_INTERNAL_ERROR` (-7) if the SVE cannot be computed or an internal
 *     panic occurs
 *
 * # Safety
 * The caller must ensure `status` is a valid pointer and `pool` remains alive
 * for the duration of the call.
 */

struct spir_basis *spir_basis_new_threadpool(int statistics,
                                             double beta,
                                             double omega_max,
                                             double epsilon,
                                             const struct spir_kernel *k,
                                             const struct spir_sve_result *sve,
                                             int max_size,
                                             const struct spir_threadpool *pool,
                                             int num_threads,
                                             StatusCode *status);

/**
 * Create a finite temperature basis from a pre-computed SVE result
 *
 * The kernel and its built-in regularizer are determined solely by `ypower`:
 * 0 selects `LogisticKernel` and 1 selects `RegularizedBoseKernel`. Both
 * `conv_radius` and `regularizer_funcs` are currently ignored (except that
 * `regularizer_funcs` must be non-NULL for C ABI compatibility).
 *
 * # Arguments
 * * `statistics` - 0 for Bosonic, 1 for Fermionic
 * * `beta` - Inverse temperature (must be > 0)
 * * `omega_max` - Frequency cutoff (must be > 0)
 * * `epsilon` - Accuracy target (must be > 0)
 * * `lambda` - Kernel parameter Λ = β * ωmax (must be > 0)
 * * `ypower` - Power of y in kernel: 0 for `LogisticKernel`, 1 for `RegularizedBoseKernel`.
 *              Other values return `SPIR_INVALID_ARGUMENT`.
 * * `conv_radius` - Currently ignored (kept for C ABI compatibility)
 * * `sve` - Pre-computed SVE result (must not be NULL)
 * * `regularizer_funcs` - Currently ignored (must not be NULL for C ABI compatibility)
 * * `max_size` - Maximum basis size (-1 for no limit)
 * * `status` - Pointer to store status code
 *
 * # Returns
 * * Pointer to basis object, or NULL on failure
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `sve` or `regularizer_funcs` is NULL,
 *     `statistics` or `ypower` is invalid, `beta`, `omega_max`, `epsilon` or
 *     `lambda` is not positive and finite, `epsilon` is 1 or more,
 *     `max_size` is 0, `lambda` differs from `beta * omega_max` by more
 *     than `1e-10 * max(|lambda|, |beta * omega_max|, 1)` (a relative
 *     1e-10 with an absolute floor), or `sve` is not an SVE on [-1, 1] × [-1, 1]
 *   - `SPIR_NOT_SUPPORTED` (-5) if `ypower` is 1 (`RegularizedBoseKernel`)
 *     and `statistics` is fermionic: that kernel supports bosonic statistics
 *     only
 *   - `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
 *
 * # Note
 * Both `conv_radius` and `regularizer_funcs` are ignored: the basis always
 * uses the built-in kernel and regularizer selected by `ypower`.
 *
 * # Safety
 * The caller must ensure `status` is a valid pointer.
 */

struct spir_basis *spir_basis_new_from_sve_and_regularizer(int statistics,
                                                           double beta,
                                                           double omega_max,
                                                           double epsilon,
                                                           double lambda,
                                                           int ypower,
                                                           double _conv_radius,
                                                           const struct spir_sve_result *sve,
                                                           const struct spir_funcs *regularizer_funcs,
                                                           int max_size,
                                                           StatusCode *status);

/**
 * Get the number of basis functions
 *
 * # Arguments
 * * `b` - Basis object
 * * `size` - Pointer to store the size
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or size is null
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `size` must be NULL or
 * aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_basis_get_size(const struct spir_basis *b, int *size);

/**
 * Get singular values from a basis
 *
 * # Arguments
 * * `b` - Basis object
 * * `svals` - Pre-allocated array to store singular values (size must be >= basis size)
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or svals is null
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `svals` must be NULL or
 * aligned and valid for writes of `spir_basis_get_size(b)` `f64`s.
 */
 StatusCode spir_basis_get_svals(const struct spir_basis *b, double *svals);

/**
 * Get statistics type (Fermionic or Bosonic) of a basis
 *
 * # Arguments
 * * `b` - Basis object
 * * `statistics` - Pointer to store statistics (0 = Bosonic, 1 = Fermionic)
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or statistics is null
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `statistics` must be
 * NULL or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_basis_get_stats(const struct spir_basis *b, int *statistics);

/**
 * Get singular values (alias for spir_basis_get_svals for libsparseir compatibility)
 *
 * # Safety
 * Same requirements as [`spir_basis_get_svals`].
 */
 StatusCode spir_basis_get_singular_values(const struct spir_basis *b, double *svals);

/**
 * Get the number of default tau sampling points
 *
 * # Arguments
 * * `b` - Basis object
 * * `num_points` - Pointer to store the number of points
 *
 * For a DLR the default points are its τ interpolation nodes, one per pole
 * (the DLR had none up to 0.10).
 *
 * The count is not bounded by `spir_basis_get_size(b)` in either direction:
 * it can be smaller (the root search came back short) or larger (a basis
 * built from a forced `Float64` SVE with a requested `epsilon < 1e-8` keeps
 * numerical null-space modes, whose first discarded singular function has
 * more roots than the basis has modes). It is the count to allocate for
 * `spir_basis_get_default_taus`; do not use the basis size as an upper bound.
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or num_points is null
 * * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
 *   `b`: its SVE has so few singular functions that the last one has no
 *   extrema to stand in for the roots of the missing one (e.g. an SVE from
 *   `spir_sve_result_truncate` with `max_size = 2`). Nothing is written.
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `num_points` must be
 * NULL or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_basis_get_n_default_taus(const struct spir_basis *b, int *num_points);

/**
 * Get default tau sampling points
 *
 * The points are the roots of the first discarded basis function u_L (the
 * extrema of u_{L-1} when u_L is not available), sorted and in (-β/2, β/2]; a
 * negative point τ stands for τ + β with the sign of the statistics (see
 * `spir_funcs_eval`).
 *
 * # Arguments
 * * `b` - Basis object
 * * `points` - Pre-allocated array to store tau points. It must hold at
 *   least as many elements as `spir_basis_get_n_default_taus` reports for
 *   the same `b`; this function takes no capacity and writes exactly that
 *   many elements.
 *
 * Call `spir_basis_get_n_default_taus` first and allocate the count it
 * returns. That count is authoritative: it is the number of points this
 * function writes, and it is not guaranteed to equal `spir_basis_get_size(b)`.
 * The count can be smaller than the basis size (the search came back short; the
 * core then prints a warning only with `SPARSEIR_DEBUG` enabled) or larger
 * (a basis built from a forced `Float64` SVE with a requested `epsilon <
 * 1e-8` keeps numerical null-space modes, whose first discarded singular
 * function has more roots than the basis has modes). Do not size `points`
 * from `spir_basis_get_size`: the basis size is not an upper bound for the
 * count.
 *
 * This function cannot detect an undersized buffer: it copies the whole
 * count into `points` without a capacity check and then returns
 * `SPIR_COMPUTATION_SUCCESS`, so a buffer holding fewer elements is
 * silently overrun. `spir_basis_get_default_taus_ext` takes an explicit
 * capacity `n_points`, rejects a negative one before writing, and reports
 * the number of points it wrote.
 *
 * For a DLR the default points are its τ interpolation nodes, one per pole
 * (the DLR had none up to 0.10).
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or points is null
 * * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
 *   `b`: its SVE has so few singular functions that the last one has no
 *   extrema to stand in for the roots of the missing one (e.g. an SVE from
 *   `spir_sve_result_truncate` with `max_size = 2`). Nothing is written.
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # See also
 * * `spir_basis_get_n_default_taus` - the count to allocate
 * * `spir_basis_get_default_taus_ext` - the capacity-checked variant
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `points` must be NULL or
 * aligned and valid for writes of `spir_basis_get_n_default_taus(b)` `f64`s.
 */
 StatusCode spir_basis_get_default_taus(const struct spir_basis *b, double *points);

/**
 * Get the number of default Matsubara sampling points
 *
 * # Arguments
 * * `b` - Basis object
 * * `positive_only` - If true, return only non-negative frequencies (n ≥ 0; bosonic
 *   sets include n = 0)
 * * `num_points` - Pointer to store the number of points
 *
 * For a DLR the default points are its Matsubara interpolation nodes, one
 * per pole (the DLR had none up to 0.10).
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or num_points is null
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `num_points` must be
 * NULL or aligned and valid for a write of one `c_int`.
 */

StatusCode spir_basis_get_n_default_matsus(const struct spir_basis *b,
                                           bool positive_only,
                                           int *num_points);

/**
 * Get default Matsubara sampling points
 *
 * # Arguments
 * * `b` - Basis object
 * * `positive_only` - If true, return only non-negative frequencies (n ≥ 0; bosonic
 *   sets include n = 0)
 * * `points` - Pre-allocated array to store the reduced Matsubara frequencies n
 *   (iν = iπn/β). It must hold at least as many elements as
 *   `spir_basis_get_n_default_matsus` reports for the same `b` and
 *   `positive_only`; this function takes no capacity and writes exactly that
 *   many elements.
 *
 * Call `spir_basis_get_n_default_matsus` first and allocate the count it
 * returns. Do not size `points` by `spir_basis_get_size`: the count can
 * exceed it (a bosonic basis of even size L has L + 1 points when
 * `positive_only` is false). `spir_basis_get_default_matsus_ext` takes an
 * explicit capacity and checks it before writing.
 *
 * For a DLR the default points are its Matsubara interpolation nodes, one
 * per pole (the DLR had none up to 0.10).
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or points is null
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `points` must be NULL or
 * aligned and valid for writes of `spir_basis_get_n_default_matsus(b, positive_only)` `i64`s.
 */

StatusCode spir_basis_get_default_matsus(const struct spir_basis *b,
                                         bool positive_only,
                                         int64_t *points);

/**
 * Gets the basis functions in imaginary time (τ) domain
 *
 * # Arguments
 * * `b` - Pointer to the finite temperature basis object
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the basis functions object (`spir_funcs`), or NULL if creation fails
 *
 * # Safety
 * The caller must ensure that `b` is a valid pointer, and must call
 * `spir_funcs_release()` on the returned pointer when done.
 */
 struct spir_funcs *spir_basis_get_u(const struct spir_basis *b, StatusCode *status);

/**
 * Gets the basis functions in real frequency (ω) domain
 *
 * # Arguments
 * * `b` - Pointer to the finite temperature basis object
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the basis functions object (`spir_funcs`), or NULL on failure.
 *
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success; the returned functions are the
 *   continuous basis functions v(ω)
 * * `SPIR_INVALID_ARGUMENT` (-6) if `b` is NULL
 * * `SPIR_NOT_SUPPORTED` (-5) if `b` is a DLR basis, which has no continuous
 *   real-frequency functions; NULL is returned
 * * `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
 *
 * # Safety
 * The caller must ensure that `b` is a valid pointer, and must call
 * `spir_funcs_release()` on the returned pointer when done.
 */
 struct spir_funcs *spir_basis_get_v(const struct spir_basis *b, StatusCode *status);

/**
 * Gets the number of default omega (real frequency) sampling points
 *
 * # Arguments
 * * `b` - Pointer to the finite temperature basis object
 * * `num_points` - Pointer to store the number of sampling points
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or num_points is null
 * * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
 *   `b`: its SVE has so few singular functions that the last v has no
 *   extrema to stand in for the roots of the missing one. Nothing is
 *   written.
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * The caller must ensure that `b` and `num_points` are valid pointers
 */
 StatusCode spir_basis_get_n_default_ws(const struct spir_basis *b, int *num_points);

/**
 * Gets the default omega (real frequency) sampling points
 *
 * # Arguments
 * * `b` - Pointer to the finite temperature basis object
 * * `points` - Pre-allocated array to store the omega sampling points
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if b or points is null
 * * `SPIR_NOT_SUPPORTED` (-5) if the default points are not defined for
 *   `b`: its SVE has so few singular functions that the last v has no
 *   extrema to stand in for the roots of the missing one. Nothing is
 *   written.
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * The caller must ensure that `points` has size >= `spir_basis_get_n_default_ws(b)`
 */
 StatusCode spir_basis_get_default_ws(const struct spir_basis *b, double *points);

/**
 * Gets the basis functions in Matsubara frequency domain
 *
 * # Arguments
 * * `b` - Pointer to the finite temperature basis object
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the basis functions object (`spir_funcs`), or NULL if creation fails
 *
 * # Safety
 * The caller must ensure that `b` is a valid pointer, and must call
 * `spir_funcs_release()` on the returned pointer when done.
 */
 struct spir_funcs *spir_basis_get_uhat(const struct spir_basis *b, StatusCode *status);

/**
 * Gets the full (untruncated) Matsubara-frequency basis functions
 *
 * This function returns an object representing all basis functions
 * in the Matsubara-frequency domain, including those beyond the truncation
 * threshold. Unlike `spir_basis_get_uhat`, which returns only the truncated
 * basis functions (up to `basis.size()`), this function returns all basis
 * functions from the SVE result (up to `sve_result.s.size()`).
 *
 * # Arguments
 * * `b` - Pointer to the finite temperature basis object (must be an IR basis)
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the basis functions object (`spir_funcs`), or NULL on failure.
 *
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if `b` is NULL
 * * `SPIR_NOT_SUPPORTED` (-5) if `b` is a DLR basis (only IR bases have
 *   `uhat_full`); NULL is returned
 * * `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
 *
 * # Note
 * The returned object must be freed using `spir_funcs_release`
 * when no longer needed
 * This function is only available for IR basis objects (not DLR)
 * uhat_full.size() >= uhat.size() is always true
 * The first uhat.size() functions in uhat_full are identical to uhat
 *
 * # Safety
 * The caller must ensure that `b` is a valid pointer, and must call
 * `spir_funcs_release()` on the returned pointer when done.
 */
 struct spir_funcs *spir_basis_get_uhat_full(const struct spir_basis *b, StatusCode *status);

/**
 * Get default tau sampling points with custom limit (extended version)
 *
 * # Arguments
 * * `b` - Basis object
 * * `n_points` - Maximum number of points requested
 * * `points` - Pre-allocated array to store tau points (size >= n_points)
 * * `n_points_returned` - Pointer to store actual number of points returned
 *
 * The points and return code are the same as for
 * `spir_basis_get_default_taus` when `n_points` is at least
 * `spir_basis_get_n_default_taus(b)`. For a DLR they are its τ
 * interpolation nodes, one per pole. A smaller `n_points` is the one
 * legitimate difference: for an IR basis it selects the points of an
 * `n_points`-function basis rather than truncating the unrestricted set,
 * while for a DLR it truncates the fixed node set.
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if any pointer is null or n_points < 0
 * * `SPIR_NOT_SUPPORTED` (-5) if `n_points` is at least the number of
 *   singular functions of the SVE of `b` and the default points are not
 *   defined for it: the last singular function has no extrema to stand in
 *   for the roots of the missing one (e.g. an SVE from
 *   `spir_sve_result_truncate` with `max_size = 2`). Nothing is written.
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Note
 * Returns min(n_points, actual_default_points) sampling points
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, `n_points_returned` must be
 * NULL or aligned and valid for a write of one `c_int`, and `points` must be
 * NULL or aligned and valid for writes of `n_points` `f64`s.
 */

StatusCode spir_basis_get_default_taus_ext(const struct spir_basis *b,
                                           int n_points,
                                           double *points,
                                           int *n_points_returned);

/**
 * Get the number of default Matsubara sampling points for a given basis size
 * (extended version)
 *
 * # Arguments
 * * `b` - Basis object
 * * `positive_only` - If true, return only non-negative frequencies
 * * `fence` - If true, add fencing points to improve conditioning (for a
 *   basis without definite parity, about 10% more frequencies)
 * * `basis_size` - Size of the basis the points are chosen for. When sampling
 *   an augmented basis, pass the augmented size; it may differ from the size
 *   of `b`.
 * * `n_points_total` - Pointer to store the number of sampling points
 *
 * For a DLR the count is its Matsubara interpolation nodes, one per pole,
 * and matches `spir_basis_get_n_default_matsus` for the same
 * `positive_only`; `fence` and `basis_size` do not change it.
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if `b` or `n_points_total` is null, or
 *   `basis_size < 0`
 * * `SPIR_INVALID_ARGUMENT` (-6) for a basis without definite parity if
 *   `basis_size` exceeds the number of singular functions of its SVE (the
 *   selection fits at most those)
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Note
 * The count generally differs from `basis_size`: the parity adjustment,
 * `fence` and `positive_only` all change it. Pass it as `points_capacity` to
 * `spir_basis_get_default_matsus_ext` with the same `positive_only`, `fence`
 * and `basis_size`.
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, and `n_points_total` must be
 * NULL or aligned and valid for a write of one `c_int`.
 */

StatusCode spir_basis_get_n_default_matsus_ext(const struct spir_basis *b,
                                               bool positive_only,
                                               bool fence,
                                               int basis_size,
                                               int *n_points_total);

/**
 * Get default Matsubara sampling points for a given basis size (extended
 * version)
 *
 * # Arguments
 * * `b` - Basis object
 * * `positive_only` - If true, return only non-negative frequencies
 * * `fence` - If true, add fencing points to improve conditioning (for a
 *   basis without definite parity, about 10% more frequencies)
 * * `basis_size` - Size of the basis the points are chosen for. When sampling
 *   an augmented basis, pass the augmented size; it may differ from the size
 *   of `b`.
 * * `points_capacity` - Number of elements `points` can hold
 * * `points` - Buffer for the Matsubara indices, or NULL to query the number
 *   of points only
 * * `n_points_total` - Pointer to store the number of sampling points
 *
 * For a DLR the points are its Matsubara interpolation nodes, one per pole;
 * they match `spir_basis_get_default_matsus` for the same `positive_only`,
 * and `fence` and `basis_size` do not change them. A `points_capacity`
 * smaller than their count is rejected as described below.
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success, including a count query
 *   (`points` is NULL, `points_capacity` is ignored)
 * * `SPIR_INVALID_ARGUMENT` (-6) if `b` or `n_points_total` is null, or
 *   `basis_size` or `points_capacity` is negative; nothing is written
 * * `SPIR_INVALID_ARGUMENT` (-6) if `points_capacity` is smaller than the
 *   number of points; `points` is left untouched and `*n_points_total` is
 *   set to the required number
 * * `SPIR_INVALID_ARGUMENT` (-6) for a basis without definite parity if
 *   `basis_size` exceeds the number of singular functions of its SVE (the
 *   selection fits at most those); nothing is written
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Note
 * The point set depends only on `positive_only`, `fence` and `basis_size`.
 * `points_capacity` never changes it, and the output is never truncated.
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, `n_points_total` must be
 * NULL or aligned and valid for a write of one `c_int`, and if `points` is
 * non-NULL it must be aligned and valid for writes of `points_capacity` `i64`s.
 */

StatusCode spir_basis_get_default_matsus_ext(const struct spir_basis *b,
                                             bool positive_only,
                                             bool fence,
                                             int basis_size,
                                             int points_capacity,
                                             int64_t *points,
                                             int *n_points_total);

/**
 * Whether this build of the library may execute fused multiply-add
 * instructions
 *
 * # Returns
 * 1 if the library was compiled with the FMA target feature (the default
 * build on x86-64 and every aarch64 build), 0 if it was built without it,
 * e.g. with `RUSTFLAGS="-C target-feature=-fma"`. A build that returns 0
 * runs on any CPU of its architecture.
 *
 * # Safety
 * Takes no pointers and has no preconditions.
 */
 int spir_build_uses_fma(void);

/**
 * Whether this CPU, and the operating system, support fused multiply-add
 * instructions
 *
 * On x86-64 this reads CPUID and the enabled register state directly,
 * because `is_x86_feature_detected!` answers "yes" without asking the CPU
 * in a build compiled with the feature. On aarch64 FMA is part of the base
 * instruction set. The result is computed once and cached. The function
 * executes no FMA instruction itself, so it is safe to call on any CPU.
 *
 * # Returns
 * 1 if the CPU can execute FMA instructions, 0 otherwise (and on
 * architectures other than x86-64 and aarch64)
 *
 * # Safety
 * Takes no pointers and has no preconditions.
 */
 int spir_cpu_has_fma(void);

/**
 * Creates a new DLR directly from its physical parameters, without an IR basis
 *
 * This is the recommended DLR constructor. The poles are selected by an
 * interpolative decomposition of the logistic kernel, so no SVE is computed.
 * The resulting basis has default τ and Matsubara sampling points (the DLR
 * interpolation nodes), one per pole.
 *
 * # Arguments
 * * `statistics` - `SPIR_STATISTICS_FERMIONIC` or `SPIR_STATISTICS_BOSONIC`
 * * `beta` - Inverse temperature (must be > 0)
 * * `omega_max` - Frequency cutoff (must be > 0)
 * * `epsilon` - Target relative accuracy of the representation (must be > 0).
 *   Values below about 1e-14 are beyond double-precision resolution: they add
 *   near-redundant poles without improving accuracy. 1e-14 is recommended for
 *   full precision.
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the newly created DLR basis object, or NULL if creation fails
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`.
 * The returned handle must be freed with `spir_basis_release()`.
 */

struct spir_basis *spir_dlr_new_independent(int statistics,
                                            double beta,
                                            double omega_max,
                                            double epsilon,
                                            StatusCode *status);

/**
 * Creates a new DLR from an IR basis with default poles
 *
 * The default poles are the default real-frequency sampling points of `b`
 * (see `spir_basis_get_default_ws`).
 *
 * # Arguments
 * * `b` - Pointer to a finite temperature (IR) basis object
 * * `status` - Pointer to store the status code (may be NULL, in which case
 *   no status is written)
 *
 * # Returns
 * * Pointer to the newly created DLR basis object, or NULL on failure. The
 *   caller owns it and must release it with `spir_basis_release`.
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `b` is NULL or already a DLR, or if
 *     `b` has fewer default poles than basis functions
 *     (`spir_basis_get_n_default_ws` < `spir_basis_get_size`). Root finding
 *     can lose poles, e.g. for `RegularizedBoseKernel` at large lambda; pass
 *     the poles explicitly with `spir_dlr_new_with_poles` instead.
 *   - `SPIR_NOT_SUPPORTED` (-5) if the kernel of `b` does not support its
 *     statistics (`RegularizedBoseKernel` with fermionic statistics; the
 *     basis constructors already reject this combination), or the default
 *     poles of `b` are not defined (see `spir_basis_get_default_ws`)
 *   - `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
 *
 * # Safety
 * Caller must ensure `b` is a valid IR basis pointer
 */
 struct spir_basis *spir_dlr_new(const struct spir_basis *b, StatusCode *status);

/**
 * Creates a new DLR with custom poles
 *
 * # Arguments
 * * `b` - Pointer to a finite temperature (IR) basis object
 * * `npoles` - Number of poles to use (must be > 0)
 * * `poles` - Array of `npoles` pole locations in [-omega_max, omega_max] of `b`
 * * `status` - Pointer to store the status code (may be NULL, in which case
 *   no status is written)
 *
 * # Returns
 * * Pointer to the newly created DLR basis object, or NULL on failure. The
 *   caller owns it and must release it with `spir_basis_release`.
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `b` or `poles` is NULL, `npoles <= 0`,
 *     or `b` is already a DLR, or a pole is outside [-omega_max, omega_max]
 *     of `b` or not finite
 *   - `SPIR_NOT_SUPPORTED` (-5) if the kernel of `b` does not support its
 *     statistics (`RegularizedBoseKernel` with fermionic statistics). The
 *     basis constructors already reject this combination.
 *   - `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
 *
 * Duplicate poles are accepted. They make `spir_ir2dlr_dd` and
 * `spir_ir2dlr_zz` ill-conditioned: the coefficients of equal poles are not
 * unique, although the round trip through `spir_dlr2ir_dd` /
 * `spir_dlr2ir_zz` still recovers the IR coefficients.
 *
 * # Safety
 * Caller must ensure `b` is valid and `poles` has `npoles` elements
 */

struct spir_basis *spir_dlr_new_with_poles(const struct spir_basis *b,
                                           int npoles,
                                           const double *poles,
                                           StatusCode *status);

/**
 * Gets the number of poles in a DLR
 *
 * # Arguments
 * * `dlr` - Pointer to a DLR basis object
 * * `num_poles` - Pointer to store the number of poles
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if `dlr` or `num_poles` is null; nothing is
 *   written
 * * `SPIR_NOT_SUPPORTED` (-5) if `dlr` is not a DLR basis; nothing is written
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * Caller must ensure `dlr` is a valid DLR basis pointer
 */
 StatusCode spir_dlr_get_npoles(const struct spir_basis *dlr, int *num_poles);

/**
 * Gets the pole locations in a DLR
 *
 * # Arguments
 * * `dlr` - Pointer to a DLR basis object
 * * `poles` - Pre-allocated array to store pole locations. It must hold at
 *   least as many elements as `spir_dlr_get_npoles` reports for the same
 *   `dlr`; this function takes no capacity and writes exactly that many
 *   elements.
 *
 * Call `spir_dlr_get_npoles` first and allocate the count it returns. Do not
 * size `poles` by `spir_basis_get_size`: the two are equal for a DLR today
 * (both are the number of poles), but the count query is the contract. The
 * poles are written in the order the DLR keeps them, which is the order the
 * caller passed to `spir_dlr_new_with_poles` (sorted ascending for a DLR
 * chosen by `spir_dlr_new_independent` or `spir_dlr_new`), not necessarily
 * sorted.
 *
 * This function cannot detect an undersized buffer: it writes the whole
 * count without a capacity check and then returns
 * `SPIR_COMPUTATION_SUCCESS`, so a buffer holding fewer elements is silently
 * overrun. There is no capacity-taking variant of this getter; query the
 * count first.
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if `dlr` or `poles` is null; nothing is
 *   written
 * * `SPIR_NOT_SUPPORTED` (-5) if `dlr` is not a DLR basis; nothing is written
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * Caller must ensure `dlr` is a valid DLR basis pointer and `poles` holds at
 * least `spir_dlr_get_npoles(dlr)` elements
 *
 * # See also
 * * `spir_dlr_get_npoles` - the count to allocate
 */
 StatusCode spir_dlr_get_poles(const struct spir_basis *dlr, double *poles);

/**
 * Convert IR coefficients to DLR (real-valued)
 *
 * # Arguments
 * * `dlr` - Pointer to a DLR basis object
 * * `order` - Memory layout order
 * * `ndim` - Number of dimensions
 * * `input_dims` - Array of `ndim` input dimensions, each of which must be positive
 * * `target_dim` - Dimension to transform
 * * `input` - IR coefficients
 * * `out` - Output DLR coefficients
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if `dlr`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * * `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * * `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the
 *   size of the IR basis of `dlr`
 * * `SPIR_NOT_SUPPORTED` if `dlr` is not a DLR basis
 * * `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * `input_dims` is validated before `input` or `out` is accessed.
 *
 * `input` and `out` must not overlap: the transform reads `input` while it
 * writes `out`, so an in-place call gives an undefined result.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed, and conditioning or cancellation can amplify
 * the difference (SpM-lab/sparse-ir-rs#326).
 *
 * # Safety
 * Caller must ensure pointers are valid and arrays have correct sizes
 */

StatusCode spir_ir2dlr_dd(const struct spir_basis *dlr,
                          const struct spir_gemm_backend *backend,
                          int order,
                          int ndim,
                          const int *input_dims,
                          int target_dim,
                          const double *input,
                          double *out);

/**
 * Convert IR coefficients to DLR (complex-valued)
 *
 * # Arguments
 * * `dlr` - Pointer to a DLR basis object
 * * `order` - Memory layout order
 * * `ndim` - Number of dimensions
 * * `input_dims` - Array of `ndim` input dimensions, each of which must be positive
 * * `target_dim` - Dimension to transform
 * * `input` - Complex IR coefficients
 * * `out` - Output complex DLR coefficients
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if `dlr`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * * `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * * `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the
 *   size of the IR basis of `dlr`
 * * `SPIR_NOT_SUPPORTED` if `dlr` is not a DLR basis
 * * `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * `input_dims` is validated before `input` or `out` is accessed.
 *
 * `input` and `out` must not overlap: the transform reads `input` while it
 * writes `out`, so an in-place call gives an undefined result.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed, and conditioning or cancellation can amplify
 * the difference (SpM-lab/sparse-ir-rs#326).
 *
 * # Safety
 * Caller must ensure pointers are valid and arrays have correct sizes
 */

StatusCode spir_ir2dlr_zz(const struct spir_basis *dlr,
                          const struct spir_gemm_backend *backend,
                          int order,
                          int ndim,
                          const int *input_dims,
                          int target_dim,
                          const struct Complex64 *input,
                          struct Complex64 *out);

/**
 * Convert DLR coefficients to IR (real-valued)
 *
 * # Arguments
 * * `dlr` - Pointer to a DLR basis object
 * * `order` - Memory layout order
 * * `ndim` - Number of dimensions
 * * `input_dims` - Array of `ndim` input dimensions, each of which must be positive
 * * `target_dim` - Dimension to transform
 * * `input` - DLR coefficients
 * * `out` - Output IR coefficients
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if `dlr`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * * `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * * `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the
 *   number of poles of `dlr` (`spir_dlr_get_npoles`)
 * * `SPIR_NOT_SUPPORTED` if `dlr` is not a DLR basis
 * * `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * `input_dims` is validated before `input` or `out` is accessed.
 *
 * `input` and `out` must not overlap: the transform reads `input` while it
 * writes `out`, so an in-place call gives an undefined result.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed, and conditioning or cancellation can amplify
 * the difference (SpM-lab/sparse-ir-rs#326).
 *
 * # Safety
 * Caller must ensure pointers are valid and arrays have correct sizes
 */

StatusCode spir_dlr2ir_dd(const struct spir_basis *dlr,
                          const struct spir_gemm_backend *backend,
                          int order,
                          int ndim,
                          const int *input_dims,
                          int target_dim,
                          const double *input,
                          double *out);

/**
 * Convert DLR coefficients to IR (complex-valued)
 *
 * # Arguments
 * * `dlr` - Pointer to a DLR basis object
 * * `order` - Memory layout order
 * * `ndim` - Number of dimensions
 * * `input_dims` - Array of `ndim` input dimensions, each of which must be positive
 * * `target_dim` - Dimension to transform
 * * `input` - Complex DLR coefficients
 * * `out` - Output complex IR coefficients
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if `dlr`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * * `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * * `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the
 *   number of poles of `dlr` (`spir_dlr_get_npoles`)
 * * `SPIR_NOT_SUPPORTED` if `dlr` is not a DLR basis
 * * `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * `input_dims` is validated before `input` or `out` is accessed.
 *
 * `input` and `out` must not overlap: the transform reads `input` while it
 * writes `out`, so an in-place call gives an undefined result.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed, and conditioning or cancellation can amplify
 * the difference (SpM-lab/sparse-ir-rs#326).
 *
 * # Safety
 * Caller must ensure pointers are valid and arrays have correct sizes
 */

StatusCode spir_dlr2ir_zz(const struct spir_basis *dlr,
                          const struct spir_gemm_backend *backend,
                          int order,
                          int ndim,
                          const int *input_dims,
                          int target_dim,
                          const struct Complex64 *input,
                          struct Complex64 *out);

/**
 * Manual release function (replaces macro-generated one)
 *
 * # Safety
 * `funcs` must be NULL or an owned `spir_funcs` handle not yet released and
 * not used after this call.
 */
 void spir_funcs_release(struct spir_funcs *funcs);

/**
 * Manual clone function (replaces macro-generated one)
 *
 * # Safety
 * `src` must be NULL or a live `spir_funcs` handle. The returned handle must
 * be freed with `spir_funcs_release()`.
 */
 struct spir_funcs *spir_funcs_clone(const struct spir_funcs *src);

/**
 * Check if the funcs pointer is non-null.
 *
 * Note: This only performs a null check. It cannot detect dangling
 * pointers; dereferencing an arbitrary non-null pointer would be
 * undefined behaviour that `catch_unwind` cannot reliably catch.
 *
 * # Returns
 * 1 if the pointer is non-null, 0 otherwise
 *
 * # Safety
 * Only inspects `obj` for null; does not dereference it.
 */
 int32_t spir_funcs_is_assigned(const struct spir_funcs *obj);

/**
 * Compute the n-th derivative of basis functions
 *
 * Creates a new funcs object representing the n-th derivative of the input functions.
 * For n=0, returns a clone of the input. For n=1, returns the first derivative, etc.
 *
 * # Arguments
 * * `funcs` - Pointer to the input funcs object
 * * `n` - Order of derivative (0 = no derivative, 1 = first derivative, etc.)
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the newly created derivative funcs object, or NULL if computation fails
 *
 * # Safety
 * Caller must ensure `funcs` is a valid pointer and `status` is non-null
 */
 struct spir_funcs *spir_funcs_deriv(const struct spir_funcs *funcs, int n, StatusCode *status);

/**
 * Create a spir_funcs object from piecewise Legendre polynomial coefficients
 *
 * Constructs a continuous function object from segments and Legendre polynomial
 * expansion coefficients. The coefficients are organized per segment, with each
 * segment containing nfuncs coefficients (degrees 0 to nfuncs-1).
 *
 * # Arguments
 * * `segments` - Array of the `n_segments + 1` segment boundaries: finite and
 *   strictly increasing, with every segment length
 *   `segments[i + 1] - segments[i]` a normal double (finite and at least
 *   `DBL_MIN`)
 * * `n_segments` - Number of segments (must be >= 1)
 * * `coeffs` - Array of Legendre coefficients. Layout: contiguous per segment,
 *              coefficients for segment i are stored at indices [i*nfuncs, (i+1)*nfuncs).
 *              Each segment has nfuncs coefficients for Legendre degrees 0 to nfuncs-1.
 * * `nfuncs` - Number of basis functions per segment (Legendre polynomial degrees 0 to nfuncs-1)
 * * `order` - Order parameter (currently unused, reserved for future use)
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the newly created funcs object, or NULL if creation fails.
 * If `status` is non-NULL, `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `segments` or `coeffs` is NULL, `n_segments` or
 *   `nfuncs` < 1, or `segments` does not meet the conditions above
 * - SPIR_INVALID_DIMENSION if `n_segments` is `INT_MAX` (the number of knots,
 *   `n_segments + 1`, must fit in an `int`), or `segments` or `coeffs` is
 *   too large to be addressed
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * Nothing is written when `status` is NULL. The sizes are validated before
 * `segments` or `coeffs` is read.
 *
 * # Note
 * The function creates a single piecewise Legendre polynomial function.
 * To create multiple functions, call this function multiple times.
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`.
 * `segments` must be NULL or valid for reads of `n_segments + 1` `f64`s, and
 * `coeffs` must be NULL or valid for reads of `n_segments * nfuncs` `f64`s.
 */

struct spir_funcs *spir_funcs_from_piecewise_legendre(const double *segments,
                                                      int n_segments,
                                                      const double *coeffs,
                                                      int nfuncs,
                                                      int _order,
                                                      StatusCode *status);

/**
 * Extract a subset of functions by indices
 *
 * The new object holds the selected functions in the order given by
 * `indices`, for every function type (τ, ω, Matsubara and DLR functions).
 *
 * # Arguments
 * * `funcs` - Pointer to the source funcs object
 * * `nslice` - Number of functions to select (length of `indices`), at least 1
 * * `indices` - Array of `nslice` distinct 0-based indices, each in
 *   `[0, size)` where `size` is given by `spir_funcs_get_size(funcs)`
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to a new funcs object containing only the selected functions, or
 * NULL on error. `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `funcs` or `indices` is NULL, if `nslice` < 1
 *   (an empty selection is rejected for every function type), or if an index
 *   is negative, not less than `size`, or repeated
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * Nothing is written when `status` is NULL.
 *
 * # Safety
 * The caller must ensure that `funcs` and `indices` are valid pointers and
 * that `indices` holds at least `nslice` elements.
 * The returned pointer must be freed with `spir_funcs_release()`.
 */

struct spir_funcs *spir_funcs_get_slice(const struct spir_funcs *funcs,
                                        int32_t nslice,
                                        const int32_t *indices,
                                        StatusCode *status);

/**
 * Gets the number of basis functions
 *
 * # Arguments
 * * `funcs` - Pointer to the funcs object
 * * `size` - Pointer to store the number of functions
 *
 * # Returns
 * Status code (SPIR_COMPUTATION_SUCCESS on success)
 *
 * # Safety
 * `funcs` must be NULL or a live `spir_funcs` handle, and `size` must be NULL
 * or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_funcs_get_size(const struct spir_funcs *funcs, int *size);

/**
 * Gets the number of knots for continuous functions
 *
 * # Arguments
 * * `funcs` - Pointer to the funcs object
 * * `n_knots` - Pointer to store the number of knots
 *
 * # Returns
 * Status code (SPIR_COMPUTATION_SUCCESS on success, SPIR_NOT_SUPPORTED if not continuous)
 *
 * # Safety
 * `funcs` must be NULL or a live `spir_funcs` handle, and `n_knots` must be
 * NULL or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_funcs_get_n_knots(const struct spir_funcs *funcs, int *n_knots);

/**
 * Gets the knot positions for continuous functions
 *
 * # Arguments
 * * `funcs` - Pointer to the funcs object
 * * `knots` - Pre-allocated array to store knot positions
 *
 * # Returns
 * Status code (SPIR_COMPUTATION_SUCCESS on success, SPIR_NOT_SUPPORTED if not continuous)
 *
 * # Safety
 * The caller must ensure that `knots` has size >= `spir_funcs_get_n_knots(funcs)`
 */
 StatusCode spir_funcs_get_knots(const struct spir_funcs *funcs, double *knots);

/**
 * Evaluate functions at a single point (continuous functions only)
 *
 * The valid points depend on the functions:
 * - τ functions (`u` of an IR or DLR basis, and their slices and
 *   derivatives): τ ∈ [-β, β]. A negative τ is folded onto [0, β] by the
 *   (anti)periodicity: u(τ) = -u(τ + β) for fermions and u(τ) = u(τ + β) for
 *   bosons. τ = +0.0 is read as 0⁺, τ = β as β⁻, τ = -β as (-β)⁺ (folded
 *   onto 0⁺), and τ = -0.0 as 0⁻ (folded onto β⁻).
 * - ω functions (`v` of an IR basis, and functions from
 *   `spir_funcs_from_piecewise_legendre`): ω from the first to the last knot
 *   (see `spir_funcs_get_knots`), i.e. ω ∈ [-ωmax, ωmax] for `v`.
 *
 * # Arguments
 * * `funcs` - Pointer to the funcs object
 * * `x` - Point to evaluate at: τ or ω in the domain above
 * * `out` - Pre-allocated array to store function values
 *
 * # Returns
 * Status code:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `funcs` or `out` is NULL, or `x` is NaN,
 *   infinite or outside the domain; `out` is not written
 * - SPIR_NOT_SUPPORTED if `funcs` holds Matsubara-frequency functions
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * # Safety
 * The caller must ensure that `out` has size >= `spir_funcs_get_size(funcs)`
 */
 StatusCode spir_funcs_eval(const struct spir_funcs *funcs, double x, double *out);

/**
 * Evaluate functions at a single Matsubara frequency
 *
 * # Arguments
 * * `funcs` - Pointer to the funcs object
 * * `n` - Reduced Matsubara frequency n (iν = iπn/β): odd for fermionic, even
 *   for bosonic functions
 * * `out` - Pre-allocated array to store complex function values
 *
 * # Returns
 * Status code:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `funcs` or `out` is NULL, or `n` has the wrong
 *   parity for the statistics of `funcs`; `out` is not written
 * - SPIR_NOT_SUPPORTED if `funcs` does not hold Matsubara-frequency functions
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * # Safety
 * The caller must ensure that `out` has size >= `spir_funcs_get_size(funcs)`
 * Complex numbers are laid out as [real, imag] pairs
 */
 StatusCode spir_funcs_eval_matsu(const struct spir_funcs *funcs, int64_t n, struct Complex64 *out);

/**
 * Batch evaluate functions at multiple points (continuous functions only)
 *
 * Every point must lie in the domain described for `spir_funcs_eval`.
 *
 * # Arguments
 * * `funcs` - Pointer to the funcs object
 * * `order` - Memory layout of `out`: SPIR_ORDER_ROW_MAJOR (0) or
 *   SPIR_ORDER_COLUMN_MAJOR (1)
 * * `num_points` - Number of evaluation points
 * * `xs` - Array of points to evaluate at, in the units and domain of `x` in
 *   `spir_funcs_eval`
 * * `out` - Pre-allocated array to store results
 *
 * # Returns
 * Status code:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `funcs`, `xs` or `out` is NULL, `num_points` <= 0,
 *   `order` is not one of the constants above, or any point is NaN, infinite
 *   or outside the domain; `out` is not written
 * - SPIR_NOT_SUPPORTED if `funcs` holds Matsubara-frequency functions
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * # Safety
 * - `xs` must have size >= `num_points`
 * - `out` must have size >= `num_points * spir_funcs_get_size(funcs)`
 * - Layout: row-major = out\[point\]\[func\], column-major = out\[func\]\[point\]
 */

StatusCode spir_funcs_batch_eval(const struct spir_funcs *funcs,
                                 int order,
                                 int num_points,
                                 const double *xs,
                                 double *out);

/**
 * Batch evaluate functions at multiple Matsubara frequencies
 *
 * # Arguments
 * * `funcs` - Pointer to the funcs object
 * * `order` - Memory layout of `out`: SPIR_ORDER_ROW_MAJOR (0) or
 *   SPIR_ORDER_COLUMN_MAJOR (1)
 * * `num_freqs` - Number of Matsubara frequencies
 * * `ns` - Array of reduced Matsubara frequencies n (iν = iπn/β): odd for
 *   fermionic, even for bosonic functions
 * * `out` - Pre-allocated array to store complex results
 *
 * # Returns
 * Status code:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `funcs`, `ns` or `out` is NULL, `num_freqs` <= 0,
 *   `order` is not one of the constants above, or any index has the wrong
 *   parity for the statistics of `funcs`; `out` is not written
 * - SPIR_NOT_SUPPORTED if `funcs` does not hold Matsubara-frequency functions
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * # Safety
 * - `ns` must have size >= `num_freqs`
 * - `out` must have size >= `num_freqs * spir_funcs_get_size(funcs)`
 * - Complex numbers are laid out as [real, imag] pairs
 * - Layout: row-major = out\[freq\]\[func\], column-major = out\[func\]\[freq\]
 */

StatusCode spir_funcs_batch_eval_matsu(const struct spir_funcs *funcs,
                                       int order,
                                       int num_freqs,
                                       const int64_t *ns,
                                       struct Complex64 *out);

/**
 * Get default Matsubara sampling points from a Matsubara-space spir_funcs
 *
 * This function computes default sampling points in Matsubara frequencies (iν) from
 * a spir_funcs object that represents Matsubara-space basis functions (e.g., uhat or uhat_full).
 * The statistics type (Fermionic/Bosonic) is automatically detected from the spir_funcs object type.
 *
 * This extracts the PiecewiseLegendreFTVector from spir_funcs and calls
 * `sparse_gf::basis::default_matsubara_sampling_points_from_uhat`
 * to compute default sampling points: the sign changes of the first discarded
 * Matsubara basis function (its extrema when that function is not available);
 * bosonic sets always include n = 0. Functions without a definite parity, as
 * those of a basis built on an SVE from `spir_sve_result_from_matrix` (not
 * centrosymmetric), have no such sign changes; their points are selected as
 * a set symmetric in ±n by an interpolative decomposition (pivoted QR) of
 * the rows Re û(n), Im û(n).
 *
 * # Arguments
 * * `uhat` - Pointer to a spir_funcs object representing Matsubara-space basis functions
 * * `positive_only` - If true, return only non-negative frequencies
 * * `fence` - If true, add fencing points to improve conditioning (for
 *   functions without definite parity, about 10% more frequencies)
 * * `basis_size` - Size of the basis the points are chosen for
 * * `points_capacity` - Number of elements `points` can hold
 * * `points` - Buffer for the Matsubara indices, or NULL to query the number
 *   of points only
 * * `n_points_total` - Pointer to store the number of sampling points
 *
 * # Returns
 * Status code:
 * - SPIR_COMPUTATION_SUCCESS (0) on success, including a count query
 *   (`points` is NULL, `points_capacity` is ignored)
 * - SPIR_INVALID_ARGUMENT if uhat or n_points_total is null, or basis_size or
 *   points_capacity is negative; nothing is written
 * - SPIR_INVALID_ARGUMENT if points_capacity is smaller than the number of
 *   points; `points` is left untouched and `*n_points_total` is set to the
 *   required number
 * - SPIR_INVALID_ARGUMENT for functions without definite parity if
 *   basis_size exceeds the number of functions in uhat (the selection fits
 *   at most those); nothing is written
 * - SPIR_NOT_SUPPORTED if uhat is not a Matsubara-space function. Nothing is
 *   written.
 *
 * # Note
 * This function is only available for spir_funcs objects representing Matsubara-space basis functions
 * The statistics type is automatically detected from the spir_funcs object type
 * The default sampling points are chosen to provide near-optimal conditioning
 * The number of points generally differs from `basis_size`: the parity
 * adjustment, `fence` and `positive_only` all change it. The point set never
 * depends on `points_capacity`, and the output is never truncated.
 *
 * # Safety
 * `uhat` must be NULL or a live `spir_funcs` handle, `n_points_total` must be
 * NULL or aligned and valid for a write of one `c_int`, and if `points` is
 * non-NULL it must be aligned and valid for writes of `points_capacity` `i64`s.
 */

StatusCode spir_uhat_get_default_matsus(const struct spir_funcs *uhat,
                                        bool positive_only,
                                        bool fence,
                                        int basis_size,
                                        int points_capacity,
                                        int64_t *points,
                                        int *n_points_total);

/**
 * Create GEMM backend from Fortran BLAS function pointers (LP64)
 *
 * Creates a new backend handle from Fortran BLAS function pointers.
 *
 * # Arguments
 * * `dgemm` - Function pointer to Fortran BLAS dgemm (double precision)
 * * `zgemm` - Function pointer to Fortran BLAS zgemm (complex double precision)
 *
 * # Returns
 * * Pointer to `spir_gemm_backend` on success
 * * `NULL` if function pointers are null
 *
 * # Safety
 * The provided function pointers must:
 * - Be valid Fortran BLAS function pointers following the standard Fortran BLAS interface
 * - Use 32-bit integers for all dimension parameters (LP64 interface)
 * - Be thread-safe (will be called from multiple threads)
 * - Remain valid for the entire lifetime of the backend handle
 *
 * The returned pointer must be released with `spir_gemm_backend_release` when no longer needed.
 */

struct spir_gemm_backend *spir_gemm_backend_new_from_fblas_lp64(const void *dgemm,
                                                                const void *zgemm);

/**
 * Create GEMM backend from Fortran BLAS function pointers (ILP64)
 *
 * Creates a new backend handle from Fortran BLAS function pointers with 64-bit integers.
 *
 * # Arguments
 * * `dgemm64` - Function pointer to Fortran BLAS dgemm (double precision, 64-bit integers)
 * * `zgemm64` - Function pointer to Fortran BLAS zgemm (complex double precision, 64-bit integers)
 *
 * # Returns
 * * Pointer to `spir_gemm_backend` on success
 * * `NULL` if function pointers are null
 *
 * # Safety
 * The provided function pointers must:
 * - Be valid Fortran BLAS function pointers following the standard Fortran BLAS interface
 * - Use 64-bit integers for all dimension parameters (ILP64 interface)
 * - Be thread-safe (will be called from multiple threads)
 * - Remain valid for the entire lifetime of the backend handle
 *
 * The returned pointer must be released with `spir_gemm_backend_release` when no longer needed.
 */

struct spir_gemm_backend *spir_gemm_backend_new_from_fblas_ilp64(const void *dgemm64,
                                                                 const void *zgemm64);

/**
 * Release GEMM backend handle
 *
 * Releases the memory associated with a backend handle.
 *
 * # Arguments
 * * `backend` - Pointer to backend handle (can be NULL)
 *
 * # Safety
 * The pointer must have been created by `spir_gemm_backend_new_from_fblas_lp64` or
 * `spir_gemm_backend_new_from_fblas_ilp64`.
 * After calling this function, the pointer must not be used again.
 */
 void spir_gemm_backend_release(struct spir_gemm_backend *backend);

/**
 * Create a new Logistic kernel
 *
 * # Arguments
 * * `lambda` - The kernel parameter Λ = β * ωmax (must be > 0)
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * * Pointer to the newly created kernel object, or NULL if creation fails
 *
 * # Safety
 * The caller must ensure `status` is a valid pointer.
 *
 * # Example (C)
 * ```c
 * int status;
 * spir_kernel* kernel = spir_logistic_kernel_new(10.0, &status);
 * if (kernel != NULL) {
 *     // Use kernel...
 *     spir_kernel_release(kernel);
 * }
 * ```
 */
 struct spir_kernel *spir_logistic_kernel_new(double lambda, StatusCode *status);

/**
 * Create a new RegularizedBose kernel
 *
 * # Deprecated
 * Use `spir_logistic_kernel_new`, the default kernel for both statistics.
 * `RegularizedBoseKernel` will be removed in a future release
 * (https://github.com/SpM-lab/sparse-ir-rs/issues/273).
 *
 * # Arguments
 * * `lambda` - The kernel parameter Λ = β * ωmax (must be > 0)
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * * Pointer to the newly created kernel object, or NULL if creation fails
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`.
 * The returned handle must be freed with `spir_kernel_release()`.
 */
 struct spir_kernel *spir_reg_bose_kernel_new(double lambda, StatusCode *status);

/**
 * Get the lambda parameter of a kernel
 *
 * # Arguments
 * * `kernel` - Kernel object
 * * `lambda_out` - Pointer to store the lambda value
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if kernel or lambda_out is null
 * * `SPIR_INTERNAL_ERROR` if internal panic occurs
 *
 * # Safety
 * `kernel` must be NULL or a live `spir_kernel` handle, and `lambda_out` must
 * be NULL or aligned and valid for a write of one `f64`.
 */
 StatusCode spir_kernel_get_lambda(const struct spir_kernel *kernel, double *lambda_out);

/**
 * Compute kernel value K(x, y)
 *
 * # Arguments
 * * `kernel` - Kernel object
 * * `x` - First argument (typically in [-1, 1])
 * * `y` - Second argument (typically in [-1, 1])
 * * `out` - Pointer to store the result
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if kernel or out is null
 * * `SPIR_INTERNAL_ERROR` if internal panic occurs
 *
 * # Safety
 * `kernel` must be NULL or a live `spir_kernel` handle, and `out` must be NULL
 * or aligned and valid for a write of one `f64`.
 */
 StatusCode spir_kernel_compute(const struct spir_kernel *kernel, double x, double y, double *out);

/**
 * Manual release function (replaces macro-generated one)
 *
 * # Safety
 * This function drops the kernel. The inner KernelType data is automatically freed
 * by the Drop implementation when the spir_kernel structure is dropped.
 */
 void spir_kernel_release(struct spir_kernel *kernel);

/**
 * Manual clone function (replaces macro-generated one)
 *
 * # Safety
 * `src` must be NULL or a live `spir_kernel` handle. The returned handle must
 * be freed with `spir_kernel_release()`.
 */
 struct spir_kernel *spir_kernel_clone(const struct spir_kernel *src);

/**
 * Check if the kernel pointer is non-null.
 *
 * Note: This only performs a null check. It cannot detect dangling
 * pointers; dereferencing an arbitrary non-null pointer would be
 * undefined behaviour that `catch_unwind` cannot reliably catch.
 *
 * # Returns
 * 1 if the pointer is non-null, 0 otherwise
 *
 * # Safety
 * Only inspects `obj` for null; does not dereference it.
 */
 int32_t spir_kernel_is_assigned(const struct spir_kernel *obj);

/**
 * Get kernel domain boundaries
 *
 * # Arguments
 * * `k` - Kernel object
 * * `xmin` - Pointer to store minimum x value
 * * `xmax` - Pointer to store maximum x value
 * * `ymin` - Pointer to store minimum y value
 * * `ymax` - Pointer to store maximum y value
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if any pointer is null
 * * `SPIR_INTERNAL_ERROR` if internal panic occurs
 *
 * # Safety
 * `k` must be NULL or a live `spir_kernel` handle; `xmin`, `xmax`, `ymin`, and
 * `ymax` must be NULL or aligned and valid for writes of one `f64` each.
 */

StatusCode spir_kernel_get_domain(const struct spir_kernel *k,
                                  double *xmin,
                                  double *xmax,
                                  double *ymin,
                                  double *ymax);

/**
 * Get x-segments for SVE discretization hints from a kernel
 *
 * This function should be called twice:
 * 1. First call with segments=NULL: sets `*n_segments` to the number of segment intervals.
 * 2. Second call with segments allocated: fills `segments[0..n_segments]` with boundary
 *    points (`n_segments + 1` values total). The caller must allocate at least
 *    `n_segments + 1` elements.
 *
 * # Arguments
 * * `k` - Kernel object
 * * `epsilon` - Accuracy target for the basis
 * * `segments` - Pointer to store segments array (NULL for first call)
 * * `n_segments` - [IN/OUT] Input: ignored when segments is NULL. Output: number of segment intervals
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if k or n_segments is null, or segments array is too small
 * * `SPIR_INTERNAL_ERROR` if internal panic occurs
 *
 * # Safety
 * `k` must be NULL or a live `spir_kernel` handle, `n_segments` must be NULL
 * or aligned and valid for reads/writes of one `c_int`, and if `segments` is
 * non-NULL it must be aligned and valid for writes of `*n_segments + 1` `f64`s.
 */

StatusCode spir_kernel_get_sve_hints_segments_x(const struct spir_kernel *k,
                                                double epsilon,
                                                double *segments,
                                                int *n_segments);

/**
 * Get y-segments for SVE discretization hints from a kernel
 *
 * This function should be called twice:
 * 1. First call with segments=NULL: sets `*n_segments` to the number of segment intervals.
 * 2. Second call with segments allocated: fills `segments[0..n_segments]` with boundary
 *    points (`n_segments + 1` values total). The caller must allocate at least
 *    `n_segments + 1` elements.
 *
 * # Arguments
 * * `k` - Kernel object
 * * `epsilon` - Accuracy target for the basis
 * * `segments` - Pointer to store segments array (NULL for first call)
 * * `n_segments` - [IN/OUT] Input: ignored when segments is NULL. Output: number of segment intervals
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if k or n_segments is null, or segments array is too small
 * * `SPIR_INTERNAL_ERROR` if internal panic occurs
 *
 * # Safety
 * `k` must be NULL or a live `spir_kernel` handle, `n_segments` must be NULL
 * or aligned and valid for reads/writes of one `c_int`, and if `segments` is
 * non-NULL it must be aligned and valid for writes of `*n_segments + 1` `f64`s.
 */

StatusCode spir_kernel_get_sve_hints_segments_y(const struct spir_kernel *k,
                                                double epsilon,
                                                double *segments,
                                                int *n_segments);

/**
 * Get the number of singular values hint from a kernel
 *
 * # Arguments
 * * `k` - Kernel object
 * * `epsilon` - Accuracy target for the basis
 * * `nsvals` - Pointer to store the number of singular values
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if k or nsvals is null
 * * `SPIR_INTERNAL_ERROR` if internal panic occurs
 *
 * # Safety
 * `k` must be NULL or a live `spir_kernel` handle, and `nsvals` must be NULL
 * or aligned and valid for a write of one `c_int`.
 */

StatusCode spir_kernel_get_sve_hints_nsvals(const struct spir_kernel *k,
                                            double epsilon,
                                            int *nsvals);

/**
 * Get the number of Gauss points hint from a kernel
 *
 * # Arguments
 * * `k` - Kernel object
 * * `epsilon` - Accuracy target for the basis
 * * `ngauss` - Pointer to store the number of Gauss points
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if k or ngauss is null
 * * `SPIR_INTERNAL_ERROR` if internal panic occurs
 *
 * # Safety
 * `k` must be NULL or a live `spir_kernel` handle, and `ngauss` must be NULL
 * or aligned and valid for a write of one `c_int`.
 */

StatusCode spir_kernel_get_sve_hints_ngauss(const struct spir_kernel *k,
                                            double epsilon,
                                            int *ngauss);

/**
 * Releases a pole representation
 *
 * # Safety
 * `rep` must be NULL or an owned `spir_pole_repr` handle not yet released and
 * not used after this call.
 */
 void spir_pole_repr_release(struct spir_pole_repr *rep);

/**
 * Clones a pole representation (shared data, reference counted)
 *
 * The returned pointer must be freed with `spir_pole_repr_release()`.
 *
 * # Safety
 * `src` must be NULL or a live `spir_pole_repr` handle.
 */
 struct spir_pole_repr *spir_pole_repr_clone(const struct spir_pole_repr *src);

/**
 * Checks if the pointer is non-null (1) or null (0)
 *
 * # Safety
 * Only inspects `obj` for null; does not dereference it.
 */
 int32_t spir_pole_repr_is_assigned(const struct spir_pole_repr *obj);

/**
 * Minimal pole representation from DLR coefficients (MPM-DLR)
 *
 * The poles `ω_l` of the DLR and the residues `A_l = g_l w_l` (`w_l` the
 * pole weights) are compressed as in `MiniPoleDLR` of Green-Phys/MiniPole.
 *
 * # Arguments
 * * `dlr` - Pointer to a DLR basis object
 * * `order` - Memory layout order (`SPIR_ORDER_ROW_MAJOR` or `SPIR_ORDER_COLUMN_MAJOR`)
 * * `ndim` - Number of dimensions of `coeffs`
 * * `input_dims` - Dimensions of `coeffs`; `input_dims[target_dim]` must equal the number of DLR poles
 * * `target_dim` - Dimension holding the DLR coefficients
 * * `coeffs` - Complex DLR coefficients `g_l`
 * * `n0` - The contour starts at `(2 n0 + 1)π/β` (>= 0)
 * * `nmax` - The contour ends at `(2 nmax + 1)π/β` without symmetry, or <= 0 for `nmax = β`
 * * `err` - Error tolerance of ESPRIT, or <= 0 to use `n_poles` alone
 * * `err_type` - 0: `err` is absolute, 1: relative to the largest singular value
 * * `n_poles` - Maximum number of poles, or <= 0 to choose it from `err`; one of `err` and
 *   `n_poles` is required. The result can have fewer: the number is capped by the size of
 *   the Hankel matrix and lowered until the approximation error is controlled, and nodes
 *   with |γ| >= 1 are dropped
 * * `symmetry` - Impose up-down symmetry (gapless map)
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the pole representation, or NULL on failure. Residues share the
 * layout of `coeffs` with `input_dims[target_dim]` replaced by the number of poles.
 *
 * # Safety
 * `dlr` must be NULL or a live `spir_basis` handle; `status` must be NULL or
 * aligned and valid for a write of one `StatusCode`; `input_dims` and `coeffs`
 * must be valid for reads of `ndim` and `prod(input_dims)` elements respectively.
 */

struct spir_pole_repr *spir_minipole_from_dlr(const struct spir_basis *dlr,
                                              int order,
                                              int ndim,
                                              const int *input_dims,
                                              int target_dim,
                                              const struct Complex64 *coeffs,
                                              int n0,
                                              double nmax,
                                              double err,
                                              int err_type,
                                              int n_poles,
                                              bool symmetry,
                                              StatusCode *status);

/**
 * Minimal pole representation from Matsubara data (MPM)
 *
 * The data are given on a uniform grid of non-negative Matsubara
 * frequencies `ω_n = nπ/β` and compressed as in `MiniPole` of
 * Green-Phys/MiniPole.
 *
 * # Arguments
 * * `beta` - Inverse temperature
 * * `n_freqs` - Number of Matsubara frequencies (>= 3)
 * * `matsubara_indices` - Matsubara indices `n`, non-negative, increasing and uniformly spaced
 *   (e.g. `1, 3, 5, ...` for fermions, `0, 2, 4, ...` for bosons)
 * * `order`, `ndim`, `input_dims`, `target_dim` - Layout of `values`; `input_dims[target_dim]`
 *   must equal `n_freqs`, and the other dimensions must be none or two equal ones (a matrix)
 * * `values` - Complex values `G(iω_n)`
 * * `n0` - Number of low frequencies left out of the contour, or < 0 to choose it from the data
 * * `n0_shift` - Shift (>= 0) added to the automatic choice of `n0`
 * * `err` - Error tolerance (> 0), at least the noise level of the data
 * * `err_type` - 0: `err` is absolute, 1: relative
 * * `n_poles` - Maximum number of poles, or <= 0 to use the precision of the first
 *   approximation. The result can have fewer: the number is capped and lowered as in
 *   `spir_minipole_from_dlr`, and nodes with |γ| >= 1 and poles whose weights do not
 *   exceed the error are dropped
 * * `symmetry` - Preserve up-down symmetry
 * * `g_symmetric` - Symmetrize the data as `G_ij = G_ji`
 * * `compute_const` - Fit a constant term (not with `symmetry`)
 * * `plane` - Pole weights from a least-squares fit to the data (0), from the mapped plane (1),
 *   or < 0 for the default (0 without, 1 with `symmetry`)
 * * `include_n0` - Include the first `n0` frequencies in the least-squares fit
 * * `k_max` - Maximum number of contour integrals, or <= 0 for 999
 * * `ratio_max` - Maximum ratio of oscillation when choosing `n0`, or <= 0 for 10
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the pole representation, or NULL on failure.
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`;
 * `matsubara_indices`, `input_dims`, and `values` must be valid for reads of
 * `n_freqs`, `ndim`, and `prod(input_dims)` elements respectively.
 */

struct spir_pole_repr *spir_minipole_from_matsubara(double beta,
                                                    int n_freqs,
                                                    const int64_t *matsubara_indices,
                                                    int order,
                                                    int ndim,
                                                    const int *input_dims,
                                                    int target_dim,
                                                    const struct Complex64 *values,
                                                    int n0,
                                                    int n0_shift,
                                                    double err,
                                                    int err_type,
                                                    int n_poles,
                                                    bool symmetry,
                                                    bool g_symmetric,
                                                    bool compute_const,
                                                    int plane,
                                                    bool include_n0,
                                                    int k_max,
                                                    double ratio_max,
                                                    StatusCode *status);

/**
 * Gets the number of poles
 *
 * # Safety
 * `rep` must be NULL or a live `spir_pole_repr` handle, and `num_poles` must
 * be NULL or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_pole_repr_get_npoles(const struct spir_pole_repr *rep, int *num_poles);

/**
 * Gets the complex poles (array of length npoles), sorted by real part
 *
 * # Safety
 * `rep` must be NULL or a live `spir_pole_repr` handle, and `poles` must be
 * NULL or aligned and valid for writes of `npoles` `Complex64` elements.
 */
 StatusCode spir_pole_repr_get_poles(const struct spir_pole_repr *rep, struct Complex64 *poles);

/**
 * Gets the residues
 *
 * The output has the layout (order, dims) of the input passed at creation,
 * with `input_dims[target_dim]` replaced by the number of poles.
 *
 * # Safety
 * `rep` must be NULL or a live `spir_pole_repr` handle, and `residues` must be
 * NULL or aligned and valid for writes of the output residue array.
 */

StatusCode spir_pole_repr_get_residues(const struct spir_pole_repr *rep,
                                       struct Complex64 *residues);

/**
 * Gets the constant term `C`
 *
 * The output has the layout of the input passed at creation without the
 * target dimension (one value for scalar data). It is zero unless
 * `compute_const` was set.
 *
 * # Safety
 * `rep` must be NULL or a live `spir_pole_repr` handle, and `constant` must be
 * NULL or aligned and valid for writes of the constant output array.
 */

StatusCode spir_pole_repr_get_constant(const struct spir_pole_repr *rep,
                                       struct Complex64 *constant);

/**
 * Gets `n0`, the start of the contour (given or chosen from the data)
 *
 * # Safety
 * `rep` must be NULL or a live `spir_pole_repr` handle, and `n0` must be NULL
 * or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_pole_repr_get_n0(const struct spir_pole_repr *rep, int *n0);

/**
 * Gets the precision of the first approximation of the Matsubara data
 *
 * Available only for representations built by `spir_minipole_from_matsubara`;
 * otherwise returns `SPIR_NOT_SUPPORTED`.
 *
 * # Safety
 * `rep` must be NULL or a live `spir_pole_repr` handle, and `err_max` must be
 * NULL or aligned and valid for a write of one `f64`.
 */
 StatusCode spir_pole_repr_get_err_max(const struct spir_pole_repr *rep, double *err_max);

/**
 * Manual release function (replaces macro-generated one)
 *
 * # Safety
 * `sampling` must be NULL or an owned `spir_sampling` handle not yet released
 * and not used after this call.
 */
 void spir_sampling_release(struct spir_sampling *sampling);

/**
 * Manual clone function (replaces macro-generated one)
 *
 * # Safety
 * `src` must be NULL or a live `spir_sampling` handle. The returned handle
 * must be freed with `spir_sampling_release()`.
 */
 struct spir_sampling *spir_sampling_clone(const struct spir_sampling *src);

/**
 * Check if the sampling pointer is non-null.
 *
 * Note: This only performs a null check. It cannot detect dangling
 * pointers; dereferencing an arbitrary non-null pointer would be
 * undefined behaviour that `catch_unwind` cannot reliably catch.
 *
 * # Returns
 * 1 if the pointer is non-null, 0 otherwise
 *
 * # Safety
 * Only inspects `obj` for null; does not dereference it.
 */
 int32_t spir_sampling_is_assigned(const struct spir_sampling *obj);

/**
 * Creates a new tau sampling object for sparse sampling in imaginary time
 *
 * # Arguments
 * * `b` - Pointer to a finite temperature basis object
 * * `num_points` - Number of sampling points
 * * `points` - Array of `num_points` sampling points τ ∈ [-β, β], with β the
 *   inverse temperature of `b`; a negative τ is folded onto [0, β] as in
 *   `spir_funcs_eval`
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the newly created sampling object, or NULL if creation fails.
 * If `status` is non-NULL, `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `b` or `points` is NULL, `num_points` <= 0, or a
 *   point is NaN, infinite or outside [-β, β]
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * The points may be in any order, and the sampling object keeps it:
 * `spir_sampling_get_taus` returns `points` unchanged, and index i along the
 * sampling-point axis of the evaluate and fit functions refers to
 * `points[i]`.
 *
 * # Safety
 * Caller must ensure `b` is valid and `points` has `num_points` elements
 */

struct spir_sampling *spir_tau_sampling_new(const struct spir_basis *b,
                                            int num_points,
                                            const double *points,
                                            StatusCode *status);

/**
 * Creates a new Matsubara sampling object for sparse sampling in Matsubara frequencies
 *
 * # Arguments
 * * `b` - Pointer to a finite temperature basis object
 * * `positive_only` - If true, only non-negative frequencies are used; the IR
 *   coefficients are then real, i.e. G(-iν) = conj(G(iν)). This holds for
 *   any basis, with or without definite parity: the basis functions are
 *   real in τ.
 * * `num_points` - Number of sampling points
 * * `points` - Array of `num_points` reduced Matsubara frequencies n
 *   (iν = iπn/β): odd for a fermionic basis, even for a bosonic basis, and
 *   non-negative when `positive_only` is true
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the newly created sampling object, or NULL if creation fails.
 * If `status` is non-NULL, `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `b` or `points` is NULL, `num_points` <= 0, an
 *   index has the wrong parity for the statistics of `b`, or `positive_only`
 *   is true and an index is negative
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * The points may be in any order, and the sampling object keeps it: they
 * are not sorted, `spir_sampling_get_matsus` returns `points` unchanged, and
 * index i along the sampling-point axis of the evaluate and fit functions
 * refers to `points[i]`.
 *
 * # Safety
 * `b` must be NULL or a live `spir_basis` handle, `status` must be NULL or
 * aligned and valid for a write of one `StatusCode`, and `points` must be NULL
 * or aligned and valid for reads of `num_points` `i64`s.
 */

struct spir_sampling *spir_matsu_sampling_new(const struct spir_basis *b,
                                              bool positive_only,
                                              int num_points,
                                              const int64_t *points,
                                              StatusCode *status);

/**
 * Creates a new tau sampling object with custom sampling points and pre-computed matrix
 *
 * # Arguments
 * * `order` - Memory layout of `matrix` (SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR)
 * * `statistics` - Statistics type (SPIR_STATISTICS_FERMIONIC or SPIR_STATISTICS_BOSONIC)
 * * `basis_size` - Basis size (the number of columns of `matrix`)
 * * `num_points` - Number of sampling points (the number of rows of `matrix`)
 * * `points` - Array of `num_points` finite sampling points in imaginary time
 *   (τ), one per row of `matrix`. Without β the domain [-β, β] of
 *   `spir_tau_sampling_new` cannot be checked here: any finite value is
 *   accepted and reported back by `spir_sampling_get_taus`
 * * `matrix` - Pre-computed `num_points × basis_size` sampling matrix in
 *   `order`, with finite entries
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the newly created sampling object, or NULL if creation fails.
 * If `status` is non-NULL, `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `points` or `matrix` is NULL, `num_points` or
 *   `basis_size` <= 0, `order` or `statistics` is not one of the constants
 *   above, a point is NaN or infinite, or an entry of `matrix` is NaN or
 *   infinite
 * - SPIR_INVALID_DIMENSION if the matrix is too large to be addressed
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * The scalar arguments are validated before `points` or `matrix` is read.
 *
 * The points may be in any order, and the sampling object keeps it:
 * `spir_sampling_get_taus` returns `points` unchanged, and index i along the
 * sampling-point axis of the evaluate and fit functions refers to
 * `points[i]`, the point of row i of `matrix`.
 *
 * # Safety
 * Caller must ensure `points` and `matrix` have correct sizes
 */

struct spir_sampling *spir_tau_sampling_new_with_matrix(int order,
                                                        int statistics,
                                                        int basis_size,
                                                        int num_points,
                                                        const double *points,
                                                        const double *matrix,
                                                        StatusCode *status);

/**
 * Creates a new Matsubara sampling object with custom sampling points and pre-computed matrix
 *
 * # Arguments
 * * `order` - Memory layout of `matrix` (SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR)
 * * `statistics` - Statistics type (SPIR_STATISTICS_FERMIONIC or SPIR_STATISTICS_BOSONIC)
 * * `basis_size` - Basis size (the number of columns of `matrix`)
 * * `positive_only` - If true, only non-negative frequencies are used; the IR
 *   coefficients are then real, i.e. G(-iν) = conj(G(iν))
 * * `num_points` - Number of sampling points (the number of rows of `matrix`)
 * * `points` - Array of `num_points` reduced Matsubara frequencies n
 *   (iν = iπn/β): odd for fermionic, even for bosonic `statistics`, and
 *   non-negative when `positive_only` is true
 * * `matrix` - Pre-computed complex `num_points × basis_size` sampling matrix
 *   in `order`, with finite real and imaginary parts
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Pointer to the newly created sampling object, or NULL if creation fails.
 * If `status` is non-NULL, `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `points` or `matrix` is NULL, `num_points` or
 *   `basis_size` <= 0, `order` or `statistics` is not one of the constants
 *   above, an index has the wrong parity for `statistics`, `positive_only`
 *   is true and an index is negative, or an entry of `matrix` has a NaN or
 *   infinite part
 * - SPIR_INVALID_DIMENSION if the matrix is too large to be addressed
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * The scalar arguments are validated before `points` or `matrix` is read,
 * and the indices before `matrix` is read.
 *
 * The points may be in any order, and the sampling object keeps it:
 * `spir_sampling_get_matsus` returns `points` unchanged, and index i along
 * the sampling-point axis of the evaluate and fit functions refers to
 * `points[i]`, the point of row i of `matrix`.
 *
 * # Safety
 * Caller must ensure `points` and `matrix` have correct sizes
 */

struct spir_sampling *spir_matsu_sampling_new_with_matrix(int order,
                                                          int statistics,
                                                          int basis_size,
                                                          bool positive_only,
                                                          int num_points,
                                                          const int64_t *points,
                                                          const struct Complex64 *matrix,
                                                          StatusCode *status);

/**
 * Gets the number of sampling points in a sampling object.
 *
 * This function returns the number of sampling points used in the specified
 * sampling object. This number is needed to allocate arrays of the correct size
 * when retrieving the actual sampling points.
 *
 * # Arguments
 *
 * * `s` - Pointer to the sampling object.
 * * `num_points` - Pointer to store the number of sampling points.
 *
 * # Returns
 *
 * A status code:
 * - `0` ([`SPIR_COMPUTATION_SUCCESS`]) on success
 * - A non-zero error code on failure
 *
 * # See also
 *
 * - [`spir_sampling_get_taus`]
 * - [`spir_sampling_get_matsus`]
 *
 * # Safety
 * `s` must be NULL or a live `spir_sampling` handle, and `num_points` must be
 * NULL or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_sampling_get_npoints(const struct spir_sampling *s, int *num_points);

/**
 * Gets the imaginary time (τ) sampling points used in the specified sampling object.
 *
 * This function fills the provided array with the imaginary time (τ) sampling points used in the specified sampling object.
 * The array must be pre-allocated with sufficient size (use [`spir_sampling_get_npoints`] to determine the required size).
 *
 * # Arguments
 *
 * * `s` - Pointer to the sampling object.
 * * `points` - Pre-allocated array to store the τ sampling points.
 *
 * # Returns
 *
 * An integer status code:
 * - `0` ([`SPIR_COMPUTATION_SUCCESS`]) on success
 * - A non-zero error code on failure
 *
 * # Notes
 *
 * The array must be pre-allocated with size >= [`spir_sampling_get_npoints`](spir_sampling_get_npoints).
 *
 * # See also
 *
 * - [`spir_sampling_get_npoints`]
 *
 * # Safety
 * `s` must be NULL or a live `spir_sampling` handle, and `points` must be NULL
 * or aligned and valid for writes of `spir_sampling_get_npoints(s)` `f64`s.
 */

StatusCode spir_sampling_get_taus(const struct spir_sampling *s,
                                  double *points);

/**
 * Gets the Matsubara frequency sampling points
 *
 * Writes the reduced Matsubara frequencies n (iν = iπn/β) of the sampling
 * object `s` to `points`, in the order the sampling object keeps them (they
 * are not sorted; index i refers to the point of row i along the
 * sampling-point axis of the evaluate and fit functions).
 *
 * # Arguments
 *
 * * `s` - Pointer to the sampling object.
 * * `points` - Pre-allocated array to store the reduced Matsubara
 *   frequencies. It must hold at least as many elements as
 *   [`spir_sampling_get_npoints`] reports for the same `s`; this function
 *   takes no capacity and writes exactly that many elements.
 *
 * Call [`spir_sampling_get_npoints`] first and allocate the count it
 * returns. Do not size `points` by the basis size: `spir_matsu_sampling_new`
 * accepts an arbitrary number of sampling points (a sampling can use fewer
 * or more points than the basis has functions), and
 * `spir_matsu_sampling_new_with_matrix` likewise accepts any `num_points`.
 *
 * This function cannot detect an undersized buffer: it writes the whole
 * count without a capacity check and then returns
 * `SPIR_COMPUTATION_SUCCESS`, so a buffer holding fewer elements is silently
 * overrun. There is no capacity-taking variant of this getter; query the
 * count first.
 *
 * # Returns
 *
 * An integer status code:
 * - `0` ([`SPIR_COMPUTATION_SUCCESS`]) on success
 * - `SPIR_INVALID_ARGUMENT` (-6) if `s` or `points` is null; nothing is
 *   written
 * - `SPIR_NOT_SUPPORTED` (-5) if `s` is a τ sampling object: this getter
 *   only serves the Matsubara sampling types, and nothing is written
 * - `SPIR_INTERNAL_ERROR` (-7) if an internal panic occurs
 *
 * # See also
 *
 * - [`spir_sampling_get_npoints`]
 * - [`spir_sampling_get_taus`]
 *
 * # Safety
 * `s` must be NULL or a live `spir_sampling` handle, and `points` must be NULL
 * or aligned and valid for writes of `spir_sampling_get_npoints(s)` `i64`s.
 */
 StatusCode spir_sampling_get_matsus(const struct spir_sampling *s, int64_t *points);

/**
 * Gets the condition number of the least-squares problem that fitting solves.
 *
 * Stores in `*cond_num` the ratio σ_max / σ_min of the largest to the smallest
 * of the min(rows, columns) singular values of the matrix that the fit
 * functions (`spir_sampling_fit_dd`, `spir_sampling_fit_zz`,
 * `spir_sampling_fit_zd`) solve with. Let `A` be the `n_points × basis_size`
 * sampling matrix: `A[i, l]` is basis function `l` at sampling point `i`, or
 * `A` is the matrix passed to `spir_tau_sampling_new_with_matrix` or
 * `spir_matsu_sampling_new_with_matrix`. The matrix the fit solves with is:
 *
 * - τ sampling: the real matrix `A`.
 * - Matsubara sampling with `positive_only = false`: the complex matrix `A`.
 * - Matsubara sampling with `positive_only = true`: the real
 *   `2 n_points × basis_size` matrix `[Re A; Im A]` of the real least-squares
 *   problem `[Re A; Im A] x = [Re g; Im g]` that the fit solves for real
 *   coefficients `x`. This is not the condition number of the complex matrix
 *   `A`: with `n_points ≈ basis_size / 2`, `A` is wide, and its condition
 *   number can understate the error amplification of the fit by orders of
 *   magnitude.
 *
 * The value bounds how much fitting can amplify relative errors in the values.
 *
 * # Parameters
 * - `s`: Pointer to the sampling object.
 * - `cond_num`: Pointer to store the condition number.
 *
 * # Returns
 * An integer status code:
 * - 0 (`SPIR_COMPUTATION_SUCCESS`) on success
 * - `SPIR_INVALID_ARGUMENT` if `s` or `cond_num` is null; `*cond_num` is not
 *   written
 * - `SPIR_INTERNAL_ERROR` if an internal error occurs
 *
 * # Notes
 * - A large condition number indicates that the sampling problem is
 *   ill-conditioned, which may lead to numerical instability in fitting.
 * - `+inf` is stored if the smallest singular value is below 1e-15
 *   (numerically singular matrix).
 * - The singular value decomposition is the one the fit functions use: it is
 *   computed once per sampling object (shared with its clones), by the first
 *   call to this function or to a fit function, and then reused.
 *
 * # Safety
 * `s` must be NULL or a live `spir_sampling` handle, and `cond_num` must be
 * NULL or aligned and valid for a write of one `f64`.
 */
 StatusCode spir_sampling_get_cond_num(const struct spir_sampling *s, double *cond_num);

/**
 * Evaluates basis coefficients at sampling points (double to double version).
 *
 * Transforms basis coefficients to values at sampling points, where both input
 * and output are real (double precision) values. The operation can be performed
 * along any dimension of a multidimensional array.
 *
 * # Arguments
 *
 * * `s` - Pointer to the sampling object
 * * `order` - Memory layout order (`SPIR_ORDER_ROW_MAJOR` or `SPIR_ORDER_COLUMN_MAJOR`)
 * * `ndim` - Number of dimensions in the input/output arrays
 * * `input_dims` - Array of `ndim` dimension sizes, each of which must be positive
 * * `target_dim` - Target dimension for the transformation (0-based)
 * * `input` - Input array of basis coefficients
 * * `out` - Output array for the evaluated values at sampling points
 *
 * # Returns
 *
 * An integer status code:
 * - `0` (`SPIR_COMPUTATION_SUCCESS`) on success
 * - `SPIR_INVALID_ARGUMENT` if `s`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * - `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * - `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the basis size
 * - `SPIR_NOT_SUPPORTED` if the sampling type does not support this operation
 * - `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * All shape arguments are validated before `input` or `out` is accessed.
 *
 * `input` must not overlap `out` (in particular, they must not be the same
 * buffer): an overlapping call returns `SPIR_INVALID_ARGUMENT` and writes
 * nothing to `out`.
 *
 * # Notes
 *
 * - For optimal performance, the target dimension should be either the
 *   first (`0`) or the last (`ndim-1`) dimension to avoid large temporary array allocations
 * - The output array must be pre-allocated with the correct size
 * - The input and output arrays must be contiguous in memory
 * - The transformation is performed using a pre-computed sampling matrix
 *   that is factorized using SVD for efficiency
 *
 * # See also
 * - [`spir_sampling_eval_dz`]
 * - [`spir_sampling_eval_zz`]
 * # Note
 * Supports both row-major and column-major order. Zero-copy implementation.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed; the sampling transforms are well conditioned,
 * so the difference stays at rounding level (SpM-lab/sparse-ir-rs#327).
 *
 * # Safety
 * `s` must be NULL or a live `spir_sampling` handle; `backend` must be NULL or
 * a live `spir_gemm_backend` handle; `input_dims` must be aligned and valid
 * for reads of `ndim` `c_int`s; `input` and `out` must be disjoint, aligned,
 * and valid for the documented input and output tensor sizes.
 */

StatusCode spir_sampling_eval_dd(const struct spir_sampling *s,
                                 const struct spir_gemm_backend *backend,
                                 int order,
                                 int ndim,
                                 const int *input_dims,
                                 int target_dim,
                                 const double *input,
                                 double *out);

/**
 * Evaluate basis coefficients at sampling points (double → complex)
 *
 * For Matsubara sampling: transforms real IR coefficients to complex values.
 * Zero-copy implementation. Arguments are as for [`spir_sampling_eval_dd`].
 *
 * # Returns
 *
 * - `SPIR_COMPUTATION_SUCCESS` on success
 * - `SPIR_INVALID_ARGUMENT` if `s`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * - `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * - `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the basis size
 * - `SPIR_NOT_SUPPORTED` if the sampling type does not support this operation
 * - `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * All shape arguments are validated before `input` or `out` is accessed.
 *
 * `input` must not overlap `out` (in particular, they must not be the same
 * buffer): an overlapping call returns `SPIR_INVALID_ARGUMENT` and writes
 * nothing to `out`.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed; the sampling transforms are well conditioned,
 * so the difference stays at rounding level (SpM-lab/sparse-ir-rs#327).
 *
 * # Safety
 * Same pointer and buffer requirements as [`spir_sampling_eval_dd`].
 */

StatusCode spir_sampling_eval_dz(const struct spir_sampling *s,
                                 const struct spir_gemm_backend *backend,
                                 int order,
                                 int ndim,
                                 const int *input_dims,
                                 int target_dim,
                                 const double *input,
                                 struct Complex64 *out);

/**
 * Evaluate basis coefficients at sampling points (complex → complex)
 *
 * For Matsubara sampling: transforms complex coefficients to complex values.
 * Zero-copy implementation. Arguments are as for [`spir_sampling_eval_dd`].
 *
 * # Returns
 *
 * - `SPIR_COMPUTATION_SUCCESS` on success
 * - `SPIR_INVALID_ARGUMENT` if `s`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * - `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * - `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the basis size
 * - `SPIR_NOT_SUPPORTED` if the sampling type does not support this operation
 * - `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * All shape arguments are validated before `input` or `out` is accessed.
 *
 * `input` must not overlap `out` (in particular, they must not be the same
 * buffer): an overlapping call returns `SPIR_INVALID_ARGUMENT` and writes
 * nothing to `out`.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed; the sampling transforms are well conditioned,
 * so the difference stays at rounding level (SpM-lab/sparse-ir-rs#327).
 *
 * # Safety
 * Same pointer and buffer requirements as [`spir_sampling_eval_dd`].
 */

StatusCode spir_sampling_eval_zz(const struct spir_sampling *s,
                                 const struct spir_gemm_backend *backend,
                                 int order,
                                 int ndim,
                                 const int *input_dims,
                                 int target_dim,
                                 const struct Complex64 *input,
                                 struct Complex64 *out);

/**
 * Fits values at sampling points to basis coefficients (double to double version).
 *
 * Transforms values at sampling points back to basis coefficients, where both
 * input and output are real (double precision) values. The operation can be
 * performed along any dimension of a multidimensional array.
 *
 * # Arguments
 *
 * * `s` - Pointer to the sampling object
 * * `backend` - Pointer to the GEMM backend (can be null to use default)
 * * `order` - Memory layout order (SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR)
 * * `ndim` - Number of dimensions in the input/output arrays
 * * `input_dims` - Array of `ndim` dimension sizes, each of which must be positive
 * * `target_dim` - Target dimension for the transformation (0-based)
 * * `input` - Input array of values at sampling points
 * * `out` - Output array for the fitted basis coefficients
 *
 * # Returns
 *
 * An integer status code:
 * * `0` (SPIR_COMPUTATION_SUCCESS) on success
 * * `SPIR_INVALID_ARGUMENT` if `s`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * * `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * * `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the
 *   number of sampling points
 * * `SPIR_NOT_SUPPORTED` if the sampling type does not support this operation
 * * `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * All shape arguments are validated before `input` or `out` is accessed.
 *
 * `input` must not overlap `out` (in particular, they must not be the same
 * buffer): an overlapping call returns `SPIR_INVALID_ARGUMENT` and writes
 * nothing to `out`.
 *
 * # Notes
 *
 * * The output array must be pre-allocated with the correct size
 * * This function performs the inverse operation of `spir_sampling_eval_dd`
 * * The transformation is performed using a pre-computed sampling matrix
 *   that is factorized using SVD for efficiency
 * * Zero-copy implementation
 *
 * # See also
 *
 * * [`spir_sampling_eval_dd`]
 * * [`spir_sampling_fit_zz`]
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed; the sampling transforms are well conditioned,
 * so the difference stays at rounding level (SpM-lab/sparse-ir-rs#327).
 *
 * # Safety
 * `s` must be NULL or a live `spir_sampling` handle; `backend` must be NULL or
 * a live `spir_gemm_backend` handle; `input_dims` must be aligned and valid
 * for reads of `ndim` `c_int`s; `input` and `out` must be disjoint, aligned,
 * and valid for the documented input and output tensor sizes.
 */

StatusCode spir_sampling_fit_dd(const struct spir_sampling *s,
                                const struct spir_gemm_backend *backend,
                                int order,
                                int ndim,
                                const int *input_dims,
                                int target_dim,
                                const double *input,
                                double *out);

/**
 * Fits values at sampling points to basis coefficients (complex to complex version).
 *
 * For more details, see [`spir_sampling_fit_dd`]
 * Zero-copy implementation for Tau and Matsubara (full).
 * MatsubaraPositiveOnly requires intermediate storage for real→complex conversion.
 *
 * # Returns
 *
 * * `SPIR_COMPUTATION_SUCCESS` on success
 * * `SPIR_INVALID_ARGUMENT` if `s`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * * `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * * `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the
 *   number of sampling points
 * * `SPIR_NOT_SUPPORTED` if the sampling type does not support this operation
 * * `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * All shape arguments are validated before `input` or `out` is accessed.
 *
 * `input` must not overlap `out` (in particular, they must not be the same
 * buffer): an overlapping call returns `SPIR_INVALID_ARGUMENT` and writes
 * nothing to `out`.
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed; the sampling transforms are well conditioned,
 * so the difference stays at rounding level (SpM-lab/sparse-ir-rs#327).
 *
 * # Safety
 * Same pointer and buffer requirements as [`spir_sampling_fit_dd`].
 */

StatusCode spir_sampling_fit_zz(const struct spir_sampling *s,
                                const struct spir_gemm_backend *backend,
                                int order,
                                int ndim,
                                const int *input_dims,
                                int target_dim,
                                const struct Complex64 *input,
                                struct Complex64 *out);

/**
 * Fit basis coefficients from Matsubara sampling points (complex input, real output)
 *
 * This function fits basis coefficients from Matsubara sampling points
 * using complex input and real output.
 *
 * # Supported Sampling Types
 *
 * - **Matsubara (full)**: ✅ Supported
 * - **Matsubara (positive_only)**: ✅ Supported
 * - **Tau**: ❌ Not supported (use `spir_sampling_fit_dd` instead)
 *
 * # Notes
 *
 * The coefficients are the least-squares solution over real coefficients:
 * with the sampling matrix `A` and the values `y`, they are
 * `[Re A; Im A]⁺ [Re y; Im y]`. For points symmetric in ±n, such as the
 * default ones, this equals the real part of the complex fit
 * (`spir_sampling_fit_zz`); for other points the two differ.
 *
 * Zero-copy implementation.
 *
 * # Arguments
 *
 * * `s` - Pointer to the sampling object (must be Matsubara)
 * * `backend` - Pointer to the GEMM backend (can be null to use default)
 * * `order` - Memory layout order (SPIR_ORDER_COLUMN_MAJOR or SPIR_ORDER_ROW_MAJOR)
 * * `ndim` - Number of dimensions in the input/output arrays
 * * `input_dims` - Array of `ndim` dimension sizes, each of which must be positive
 * * `target_dim` - Target dimension for the transformation (0-based)
 * * `input` - Input array (complex)
 * * `out` - Output array (real)
 *
 * # Returns
 *
 * - `SPIR_COMPUTATION_SUCCESS` on success
 * - `SPIR_INVALID_ARGUMENT` if `s`, `input_dims`, `input` or `out` is null,
 *   `order` is invalid, `ndim < 1`, or `target_dim` is not in `[0, ndim)`
 * - `SPIR_INVALID_DIMENSION` if an element of `input_dims` is zero or negative,
 *   or the input or output array is too large to be addressed
 * - `SPIR_INPUT_DIMENSION_MISMATCH` if `input_dims[target_dim]` is not the
 *   number of sampling points
 * - `SPIR_NOT_SUPPORTED` if the sampling type doesn't support this operation
 * - `SPIR_INTERNAL_ERROR` if an internal panic occurs
 *
 * All shape arguments are validated before `input` or `out` is accessed.
 *
 * `input` must not overlap `out` (in particular, they must not be the same
 * buffer): an overlapping call returns `SPIR_INVALID_ARGUMENT` and writes
 * nothing to `out`.
 *
 * # See also
 *
 * * [`spir_sampling_fit_zz`]
 * * [`spir_sampling_fit_dd`]
 *
 * The mathematical transform does not depend on the axis placement or the
 * memory order of the arrays, but the floating-point result can: a different
 * `target_dim` selects a different contraction geometry, and the GEMM backend
 * decides how that geometry is blocked. Bitwise agreement across axis
 * placements is not guaranteed; the sampling transforms are well conditioned,
 * so the difference stays at rounding level (SpM-lab/sparse-ir-rs#327).
 *
 * # Safety
 * Same pointer and buffer requirements as [`spir_sampling_fit_dd`].
 */

StatusCode spir_sampling_fit_zd(const struct spir_sampling *s,
                                const struct spir_gemm_backend *backend,
                                int order,
                                int ndim,
                                const int *input_dims,
                                int target_dim,
                                const struct Complex64 *input,
                                double *out);

/**
 * Manual release function (replaces macro-generated one)
 *
 * # Safety
 * `sve` must be NULL or an owned `spir_sve_result` handle not yet released and
 * not used after this call.
 */
 void spir_sve_result_release(struct spir_sve_result *sve);

/**
 * Manual clone function (replaces macro-generated one)
 *
 * # Safety
 * `src` must be NULL or a live `spir_sve_result` handle. The returned handle
 * must be freed with `spir_sve_result_release()`.
 */
 struct spir_sve_result *spir_sve_result_clone(const struct spir_sve_result *src);

/**
 * Check if the SVE result pointer is non-null.
 *
 * Note: This only performs a null check. It cannot detect dangling
 * pointers; dereferencing an arbitrary non-null pointer would be
 * undefined behaviour that `catch_unwind` cannot reliably catch.
 *
 * # Returns
 * 1 if the pointer is non-null, 0 otherwise
 *
 * # Safety
 * Only inspects `obj` for null; does not dereference it.
 */
 int32_t spir_sve_result_is_assigned(const struct spir_sve_result *obj);

/**
 * Compute Singular Value Expansion (SVE) of a kernel (libsparseir compatible)
 *
 * # Arguments
 * * `k` - Kernel object
 * * `epsilon` - Accuracy target for the basis
 * * `lmax` - Maximum number of Legendre polynomials (currently ignored, auto-determined)
 * * `n_gauss` - Number of Gauss points for integration (currently ignored, auto-determined)
 * * `Twork` - Working precision: 0=Float64, 1=Float64x2, -1=Auto
 * * `status` - Pointer to store status code
 *
 * # Returns
 * * Pointer to SVE result, or NULL on failure
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `k` is NULL, `epsilon` is not
 *     positive and finite or is 1 or more, `Twork` is invalid, or the
 *     discretized kernel has a NaN or infinite entry (e.g. a
 *     `RegularizedBoseKernel` whose lambda is so small that 1/lambda
 *     overflows)
 *   - `SPIR_INTERNAL_ERROR` (-7) if an SVD does not converge or an internal
 *     panic occurs
 *
 * # Safety
 * The caller must ensure `status` is a valid pointer.
 *
 * # Note
 * Parameters `lmax` and `n_gauss` are accepted for libsparseir compatibility but
 * currently ignored. The Rust implementation automatically determines optimal values.
 * The singular value truncation cutoff is automatically set to 2 * machine epsilon
 * of the working precision (about 4.44e-16 for Float64 and 4.93e-32 for Float64x2),
 * as in libsparseir: singular values smaller than this cutoff times the largest
 * singular value are discarded.
 */

struct spir_sve_result *spir_sve_result_new(const struct spir_kernel *k,
                                            double epsilon,
                                            int _lmax,
                                            int _n_gauss,
                                            int twork,
                                            StatusCode *status);

/**
 * Compute Singular Value Expansion (SVE) of a kernel using a caller-owned thread pool
 *
 * Identical to `spir_sve_result_new`, except its parallel regions run on `pool`
 * with up to `num_threads` threads instead of running sequentially on the
 * calling thread. Every output value is computed by the same operations
 * regardless of thread count, so the result is bitwise identical to
 * `spir_sve_result_new`.
 *
 * # Arguments
 * * `k` - Kernel object
 * * `epsilon` - Accuracy target for the basis
 * * `_lmax` - Maximum number of Legendre polynomials (currently ignored, auto-determined)
 * * `_n_gauss` - Number of Gauss points for integration (currently ignored, auto-determined)
 * * `twork` - Working precision: 0=Float64, 1=Float64x2, -1=Auto
 * * `pool` - Thread pool handle created by `spir_threadpool_new` (must not be NULL)
 * * `num_threads` - Thread budget for this call (must be in `1..=1024`; budgets
 *   larger than the pool's worker count are clamped to the pool's width)
 * * `status` - Pointer to store status code
 *
 * # Returns
 * * Pointer to SVE result, or NULL on failure
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `k` or `pool` is NULL, `num_threads` is
 *     `<= 0` or `> 1024`, `epsilon` is not positive and finite or is 1 or more,
 *     `twork` is invalid, or the discretized kernel has a non-finite entry
 *   - `SPIR_INTERNAL_ERROR` (-7) if an SVD does not converge or an internal
 *     panic occurs
 *
 * # Safety
 * The caller must ensure `status` is a valid pointer and `pool` remains alive
 * for the duration of the call.
 */

struct spir_sve_result *spir_sve_result_new_threadpool(const struct spir_kernel *k,
                                                       double epsilon,
                                                       int _lmax,
                                                       int _n_gauss,
                                                       int twork,
                                                       const struct spir_threadpool *pool,
                                                       int num_threads,
                                                       StatusCode *status);

/**
 * Get the number of singular values in an SVE result
 *
 * # Arguments
 * * `sve` - SVE result object
 * * `size` - Pointer to store the size
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if sve or size is null
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `sve` must be NULL or a live `spir_sve_result` handle, and `size` must be
 * NULL or aligned and valid for a write of one `c_int`.
 */
 StatusCode spir_sve_result_get_size(const struct spir_sve_result *sve, int *size);

/**
 * Truncate an SVE result based on epsilon and max_size
 *
 * This function creates a new SVE result containing only the singular values
 * that are larger than `epsilon * s\[0\]`, where `s\[0\]` is the largest singular value.
 * The result can also be limited to a maximum size.
 *
 * # Arguments
 * * `sve` - Source SVE result object
 * * `epsilon` - Relative threshold for truncation (singular values < epsilon * s\[0\] are removed)
 * * `max_size` - Maximum number of singular values to keep (-1 for no limit)
 * * `status` - Pointer to store status code
 *
 * # Returns
 * * Pointer to new truncated SVE result, or NULL on failure
 * * Status code:
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `sve` is NULL, `epsilon` is not
 *     finite, negative or 1 or more (0 keeps every singular value), or
 *     `max_size` is 0
 *   - `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * The caller must ensure `status` is a valid pointer.
 * The returned pointer must be freed with `spir_sve_result_release()`.
 *
 * # Example (C)
 * ```c
 * spir_sve_result* sve = spir_sve_result_new(kernel, 1e-10, 0, 0, -1, &status);
 *
 * // Truncate to keep only singular values > 1e-8 * s[0], max 50 values
 * spir_sve_result* sve_truncated = spir_sve_result_truncate(sve, 1e-8, 50, &status);
 *
 * // Use truncated result...
 *
 * spir_sve_result_release(sve_truncated);
 * spir_sve_result_release(sve);
 * ```
 */

struct spir_sve_result *spir_sve_result_truncate(const struct spir_sve_result *sve,
                                                 double epsilon,
                                                 int max_size,
                                                 StatusCode *status);

/**
 * Get singular values from an SVE result
 *
 * # Arguments
 * * `sve` - SVE result object
 * * `svals` - Pre-allocated array to store singular values (size must be >= result size)
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if sve or svals is null
 * * `SPIR_INTERNAL_ERROR` (-7) if internal panic occurs
 *
 * # Safety
 * `sve` must be NULL or a live `spir_sve_result` handle, and `svals` must be
 * NULL or aligned and valid for writes of `spir_sve_result_get_size(sve)` `f64`s.
 */
 StatusCode spir_sve_result_get_svals(const struct spir_sve_result *sve, double *svals);

/**
 * Create a SVE result from a discretized kernel matrix
 *
 * This function performs singular value expansion (SVE) on a discretized kernel
 * matrix K. The matrix K should already be in the appropriate form (no weight
 * application needed). The function supports both double and DDouble precision
 * based on whether K_low is provided.
 *
 * # Arguments
 * * `K_high` - High part of the kernel matrix (required, size: nx * ny,
 *   finite entries)
 * * `K_low` - Low part of the kernel matrix (optional, nullptr for double
 *   precision; finite entries)
 * * `nx` - Number of rows in the matrix (must be `n_segments_x * n_gauss`,
 *   the number of Gauss points of the segments)
 * * `ny` - Number of columns in the matrix (must be `n_segments_y *
 *   n_gauss`, the number of Gauss points of the segments)
 * * `order` - Memory layout (SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR)
 * * `segments_x` - X-direction segments (array of boundary points, size:
 *   n_segments_x + 1, finite and strictly increasing)
 * * `n_segments_x` - Number of segments in x direction (boundary points - 1)
 * * `segments_y` - Y-direction segments (array of boundary points, size:
 *   n_segments_y + 1, finite and strictly increasing)
 * * `n_segments_y` - Number of segments in y direction (boundary points - 1)
 * * `n_gauss` - Number of Gauss points per segment
 * * `epsilon` - Target accuracy
 * * `status` - Pointer to store status code
 *
 * # Returns
 * Pointer to SVE result on success, nullptr on failure. If `status` is
 * non-NULL, `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `K_high`, `segments_x` or `segments_y` is NULL,
 *   a size is less than 1, `epsilon` is not positive and finite or is 1 or
 *   more, an entry of `K_high` or `K_low` is NaN or infinite or their sum
 *   overflows, `order` is not SPIR_ORDER_ROW_MAJOR or
 *   SPIR_ORDER_COLUMN_MAJOR, the segments are not finite and strictly
 *   increasing, a segment length is not finite or is subnormal, the sum of
 *   the ends of a segment overflows, `nx` is not `n_segments_x * n_gauss` or `ny` is not
 *   `n_segments_y * n_gauss`, or the matrix has rank 0
 * - SPIR_INVALID_DIMENSION if the matrix is too large to be addressed
 * - SPIR_INTERNAL_ERROR if the SVD fails (e.g. the QR of the matrix
 *   overflows) or an internal error occurs
 *
 * The arrays are validated before the SVE is computed.
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`.
 * `K_high` (and `K_low` when non-NULL) must be aligned and valid for reads of
 * `nx * ny` `f64`s; `segments_x` and `segments_y` must be aligned and valid
 * for reads of `n_segments_x + 1` and `n_segments_y + 1` `f64`s respectively.
 */

struct spir_sve_result *spir_sve_result_from_matrix(const double *K_high,
                                                    const double *K_low,
                                                    int nx,
                                                    int ny,
                                                    int order,
                                                    const double *segments_x,
                                                    int n_segments_x,
                                                    const double *segments_y,
                                                    int n_segments_y,
                                                    int n_gauss,
                                                    double epsilon,
                                                    StatusCode *status);

/**
 * Create a SVE result from centrosymmetric discretized kernel matrices
 *
 * This function performs singular value expansion (SVE) on centrosymmetric
 * discretized kernel matrices using even/odd symmetry decomposition. The matrices
 * K_even and K_odd should already be in the appropriate form (no weight
 * application needed). The function supports both double and DDouble precision
 * based on whether K_low is provided.
 *
 * # Arguments
 * * `K_even_high` - High part of the even-symmetry kernel matrix (required,
 *   size: nx * ny, finite entries)
 * * `K_even_low` - Low part of the even-symmetry kernel matrix (optional,
 *   nullptr for double precision; finite entries)
 * * `K_odd_high` - High part of the odd-symmetry kernel matrix (required,
 *   size: nx * ny, finite entries)
 * * `K_odd_low` - Low part of the odd-symmetry kernel matrix (optional,
 *   nullptr for double precision; finite entries)
 * * `nx` - Number of rows in the matrix (must be `n_segments_x * n_gauss`,
 *   the number of Gauss points of the segments on [0, xmax])
 * * `ny` - Number of columns in the matrix (must be `n_segments_y *
 *   n_gauss`, the number of Gauss points of the segments on [0, ymax])
 * * `order` - Memory layout (SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR)
 * * `segments_x` - X-direction segments on the half domain (array of
 *   boundary points, size: n_segments_x + 1, finite and strictly
 *   increasing, starting at 0)
 * * `n_segments_x` - Number of segments in x direction (boundary points - 1)
 * * `segments_y` - Y-direction segments on the half domain (array of
 *   boundary points, size: n_segments_y + 1, finite and strictly
 *   increasing, starting at 0)
 * * `n_segments_y` - Number of segments in y direction (boundary points - 1)
 * * `n_gauss` - Number of Gauss points per segment
 * * `epsilon` - Target accuracy
 * * `status` - Pointer to store status code
 *
 * # Returns
 * Pointer to SVE result on success, nullptr on failure. If `status` is
 * non-NULL, `*status` is set to:
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if `K_even_high`, `K_odd_high`, `segments_x` or
 *   `segments_y` is NULL, a size is less than 1, `epsilon` is not positive
 *   and finite or is 1 or more, an entry of a matrix that is read is NaN or
 *   infinite or the sum of a high and a low entry overflows, `order` is not
 *   SPIR_ORDER_ROW_MAJOR or SPIR_ORDER_COLUMN_MAJOR, the segments are not
 *   finite and strictly increasing, the segments do not start at 0,
 *   a segment length is not finite or is subnormal, the sum of the ends of
 *   a segment overflows, `nx` is not `n_segments_x * n_gauss` or `ny` is
 *   not `n_segments_y * n_gauss`, or both matrices have rank 0
 * - SPIR_INVALID_DIMENSION if the matrices are too large to be addressed
 * - SPIR_INTERNAL_ERROR if an SVD fails (e.g. the QR of a matrix overflows)
 *   or an internal error occurs
 *
 * The low parts are read only if both are non-NULL. The arrays are validated
 * before the SVE is computed.
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`.
 * `K_even_high` and `K_odd_high` (and `K_even_low`/`K_odd_low` when both are
 * non-NULL) must be aligned and valid for reads of `nx * ny` `f64`s;
 * `segments_x` and `segments_y` must be aligned and valid for reads of
 * `n_segments_x + 1` and `n_segments_y + 1` `f64`s respectively.
 */

struct spir_sve_result *spir_sve_result_from_matrix_centrosymmetric(const double *K_even_high,
                                                                    const double *K_even_low,
                                                                    const double *K_odd_high,
                                                                    const double *K_odd_low,
                                                                    int nx,
                                                                    int ny,
                                                                    int order,
                                                                    const double *segments_x,
                                                                    int n_segments_x,
                                                                    const double *segments_y,
                                                                    int n_segments_y,
                                                                    int n_gauss,
                                                                    double epsilon,
                                                                    StatusCode *status);

/**
 * Create a thread pool with an explicit number of worker threads
 *
 * # Arguments
 * * `num_threads` - Number of worker threads to create (must be in `1..=1024`)
 * * `status` - Pointer to store status code
 *
 * # Returns
 * * Pointer to a new `spir_threadpool` handle on success, or `NULL` on failure
 * * Status code (when `status` is non-NULL):
 *   - `SPIR_COMPUTATION_SUCCESS` (0) on success
 *   - `SPIR_INVALID_ARGUMENT` (-6) if `num_threads` is `<= 0` or `> 1024`
 *   - `SPIR_INTERNAL_ERROR` (-7) if the OS refuses to start the worker threads
 *     or an internal panic occurs
 *
 * # Safety
 * * If `status` is non-NULL, it must be aligned and valid for a write of one
 *   `StatusCode`. If `status` is NULL, this function returns `NULL` without
 *   creating a pool.
 * * The returned handle must be destroyed with `spir_threadpool_destroy` when
 *   no longer needed, after all calls using it have returned.
 */
 struct spir_threadpool *spir_threadpool_new(int num_threads, StatusCode *status);

/**
 * Destroy a thread pool created by `spir_threadpool_new`
 *
 * Passing `NULL` is a no-op.
 *
 * # Safety
 * * A non-NULL `pool` must have been returned by `spir_threadpool_new`, must
 *   not have been destroyed already, and must not be used concurrently by any
 *   other thread during or after this call.
 */
 void spir_threadpool_destroy(struct spir_threadpool *pool);

/**
 * Check if a thread pool pointer is non-null
 *
 * Note: This only performs a null check. It cannot detect dangling pointers.
 *
 * # Safety
 * Only inspects `obj` for null; does not dereference it.
 *
 * # Returns
 * `1` if `obj` is non-null, `0` otherwise.
 */
 int32_t spir_threadpool_is_assigned(const struct spir_threadpool *obj);

/**
 * Get the number of worker threads owned by a thread pool
 *
 * # Arguments
 * * `pool` - Thread pool handle
 * * `num_threads` - Pointer to store the worker thread count
 *
 * # Safety
 * `pool` must be NULL or a live `spir_threadpool` handle, and `num_threads`
 * must be NULL or aligned and valid for a write of one `c_int`.
 *
 * # Returns
 * * `SPIR_COMPUTATION_SUCCESS` (0) on success
 * * `SPIR_INVALID_ARGUMENT` (-6) if `pool` or `num_threads` is NULL
 * * `SPIR_INTERNAL_ERROR` (-7) if an internal error occurs
 */
 StatusCode spir_threadpool_get_num_threads(const struct spir_threadpool *pool, int *num_threads);

/**
 * Choose the working type (Twork) based on epsilon value
 *
 * Returns the working precision that SPIR_TWORK_AUTO selects for `epsilon`.
 * The selection is owned by the core SVE policy, so this helper and the SVE
 * cannot disagree:
 * - SPIR_TWORK_FLOAT64 if epsilon >= 1e-8
 * - SPIR_TWORK_FLOAT64X2 if epsilon < 1e-8
 *
 * # Arguments
 * * `epsilon` - Target accuracy, in (0, 1) like every SVE accepts
 *
 * # Returns
 * Working type constant:
 * - SPIR_TWORK_FLOAT64 (0): Use double precision (64-bit)
 * - SPIR_TWORK_FLOAT64X2 (1): Use extended precision (128-bit)
 *
 * or SPIR_INVALID_ARGUMENT if `epsilon` is not in (0, 1): NaN, zero,
 * negative, infinite, or 1 or more. No SVE accepts such an epsilon.
 *
 * # Safety
 * Takes no pointers and has no preconditions.
 */
 int spir_choose_working_type(double epsilon);

/**
 * Compute piecewise Gauss-Legendre quadrature rule (double precision)
 *
 * Generates a piecewise Gauss-Legendre quadrature rule with n points per segment.
 * The rule is concatenated across all segments, with points and weights properly
 * scaled for each segment interval.
 *
 * # Arguments
 * * `n` - Number of Gauss points per segment (must be >= 1)
 * * `segments` - Array of segment boundaries (n_segments + 1 elements):
 *   finite and strictly increasing, with finite segment lengths and a
 *   finite sum of the ends of each segment
 * * `n_segments` - Number of segments (must be >= 1)
 * * `x` - Output array for Gauss points (size n * n_segments). Must be pre-allocated.
 * * `w` - Output array for Gauss weights (size n * n_segments). Must be pre-allocated.
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Status code (also written to `*status`):
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if a pointer is NULL, `n` or `n_segments` < 1,
 *   or `segments` does not meet the conditions above
 * - SPIR_INVALID_DIMENSION if `n_segments + 1` or `n * n_segments` is not
 *   representable, or arrays of that many doubles are not addressable
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * The outputs are written only on success.
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`.
 * `segments` must be NULL or valid for reads of `n_segments + 1` `f64`s.
 * `x` and `w` must be NULL or valid for writes of `n * n_segments` `f64`s each.
 */

StatusCode spir_gauss_legendre_rule_piecewise_double(int n,
                                                     const double *segments,
                                                     int n_segments,
                                                     double *x,
                                                     double *w,
                                                     StatusCode *status);

/**
 * Compute piecewise Gauss-Legendre quadrature rule (DDouble precision)
 *
 * Generates a piecewise Gauss-Legendre quadrature rule with n points per segment,
 * computed using extended precision (DDouble). Returns high and low parts separately
 * for maximum precision.
 *
 * # Arguments
 * * `n` - Number of Gauss points per segment (must be >= 1)
 * * `segments` - Array of segment boundaries (n_segments + 1 elements):
 *   finite and strictly increasing, with finite segment lengths and a
 *   finite sum of the ends of each segment
 * * `n_segments` - Number of segments (must be >= 1)
 * * `x_high` - Output array for high part of Gauss points (size n * n_segments).
 *              Must be pre-allocated.
 * * `x_low` - Output array for low part of Gauss points (size n * n_segments).
 *             Must be pre-allocated.
 * * `w_high` - Output array for high part of Gauss weights (size n * n_segments).
 *              Must be pre-allocated.
 * * `w_low` - Output array for low part of Gauss weights (size n * n_segments).
 *            Must be pre-allocated.
 * * `status` - Pointer to store the status code
 *
 * # Returns
 * Status code (also written to `*status`):
 * - SPIR_COMPUTATION_SUCCESS (0) on success
 * - SPIR_INVALID_ARGUMENT if a pointer is NULL, `n` or `n_segments` < 1,
 *   or `segments` does not meet the conditions above
 * - SPIR_INVALID_DIMENSION if `n_segments + 1` or `n * n_segments` is not
 *   representable, or arrays of that many doubles are not addressable
 * - SPIR_INTERNAL_ERROR if an internal error occurs
 *
 * The outputs are written only on success.
 *
 * # Safety
 * `status` must be NULL or aligned and valid for a write of one `StatusCode`.
 * `segments` must be NULL or valid for reads of `n_segments + 1` `f64`s.
 * `x_high`, `x_low`, `w_high`, and `w_low` must be NULL or valid for writes of
 * `n * n_segments` `f64`s each.
 */

StatusCode spir_gauss_legendre_rule_piecewise_ddouble(int n,
                                                      const double *segments,
                                                      int n_segments,
                                                      double *x_high,
                                                      double *x_low,
                                                      double *w_high,
                                                      double *w_low,
                                                      StatusCode *status);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
