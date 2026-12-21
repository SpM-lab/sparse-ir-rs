# Changelog

User-visible changes of sparse-ir-rs (the Rust crates and the C API
`libsparseir`). The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- Crate family renamed to `sparse-gf*`.
- `Mat`/`Mat3`, `mat!`, the `require_*` checks, the base `Error`/`ErrorKind`,
  `fpu_check` and `parallel` moved from `sparse-gf-sve` to the new
  `sparse-gf-base` crate; `sparse-gf-sve::Error` re-exports the base error.

### Removed

- `sparse-gf-minipole` stays in the workspace with `publish = false`: it is
  no longer re-exported by `sparse-gf` and its C API symbols
  (`spir_minipole_*`, `spir_pole_repr_*`) are removed.

- Release builds no longer carry debug information: the workspace
  `[profile.release]` sets `debug = false` and `strip = "debuginfo"`. The Linux
  `libsparse_gf_capi.so` distributed by libsparseir_jll was 478.8 MB for that
  reason; the strip is done by Cargo itself, so it also holds for a build that
  sets `CARGO_PROFILE_RELEASE_DEBUG` (the Yggdrasil recipe did). Exported
  `spir_*` symbols are kept (#422).
- `SVEResult::from_discretized_matrix` (and `spir_sve_result_from_matrix` in
  the C API) now canonicalizes singular-function signs so that
  `u[l](xmax) >= 0`, matching `compute_sve` and
  `SVEResult::from_discretized_matrices_centrosymmetric`. Each pair
  `(u[l], v[l])` is flipped together so the kernel expansion is unchanged.
- `LogisticKernelWindowed::from_physical` now keeps `beta`, and
  `FiniteTempBasis::new` / `FiniteTempBasis::from_sve_result` return
  `Error::InvalidParameter` when given a different `beta` instead of silently
  rescaling the frequency window.
- MiniPole's oscillatory contour quadrature (`sparse-gf-minipole`) now returns
  `Error::DecompositionFailed` if doubling panels up to `MAX_PANELS` does not
  meet the target tolerance, instead of silently returning its last estimate.

### Fixed

- Least-squares fitters (`sparse-gf-core`) now drop exact-zero singular values
  and strip identically zero columns before the SVD, so fitting with a zero
  column or an all-zero matrix returns the finite minimum-norm solution
  (exact zero for zero columns) instead of `Inf`, `NaN`, or rounding-amplified
  garbage. Full-rank and ill-conditioned matrices without zero columns (such as
  DLR transforms) keep every positive singular value unchanged.
- Pair Gram–Schmidt Matsubara point selection (`pivoted_pair_gram_schmidt` and
  `pair_sampling_points`) now counts only the linearly independent directions
  actually contributed by each pair (testing each column's residual against the
  rank tolerance), skips oversampling when the greedy selection does not reach
  full column rank (avoiding inverting a singular Gram matrix), and reports
  `Error::DecompositionFailed` when the candidate rows are rank-deficient. Both
  the final one-vector step and the fallback when no pair spans two dimensions
  now rank pairs by the largest individual residual column norm. Default points
  of full-rank bases are unchanged for centrosymmetric bases and when the
  remaining number of directions selected in pairs from `uhat_full` is even; the
  final one-vector pair can change otherwise.

### Added in the C API

- The `bundled-libm` feature of `sparse-gf-capi`: the library computes the
  elementary functions it and its dependencies call (`exp`, `sin`, `cosh`,
  `expm1`, ...) with the pure-Rust `libm` crate instead of the system libm,
  and binds them with `-Bsymbolic` on ELF targets, so that the results of a
  build of `libsparse_gf_capi` no longer depend on the system libm. Without
  it the Matsubara transforms of the same library differ in the last bit
  between glibc 2.35 and 2.39. Off by default: in the static library the
  definitions would replace the math functions of the whole program.

### Changed in the C API

- `spir_funcs_eval_matsu` and `spir_funcs_batch_eval_matsu` evaluate the
  Matsubara functions of a basis with `PiecewiseLegendreFTVector::evaluate_at`,
  which computes the segment-wise factors of the transform once per frequency
  for all functions instead of once per function: about 30× faster below
  `n_asymp` (β = 100, ωmax = 10, ε = 1e-10, L = 52: 2.8 ms → 88 µs per
  frequency). The values are bitwise those of evaluating each function on its
  own, as before.
- Opaque C handle types and `unsafe` FFI exports (#416): the five handle
  structs `spir_kernel`, `spir_sve_result`, `spir_basis`, `spir_funcs`, and
  `spir_sampling` are now opaque in `sparseir.h` (the
  `{ const void *_private; }` struct bodies are gone, and `spir_funcs` also
  loses its `double beta` field), and all 108 exported `spir_*` functions are
  now `unsafe extern "C" fn` to reflect their raw-pointer preconditions.
  Breaking for C callers that apply `sizeof` to these structs, hold a handle
  by value, or read a field of one; C code that only passes handles by
  pointer compiles unchanged. Breaking for Rust callers of the
  `sparse-gf-capi` rlib: every `spir_*` function must now be called inside
  `unsafe` (from C nothing changes for calls). All function signatures,
  exported symbols, header path, and the function ABI are otherwise
  unchanged.
- `spir_dlr_get_npoles` and `spir_dlr_get_poles` now return
  `SPIR_NOT_SUPPORTED` (instead of `SPIR_INVALID_ARGUMENT`) when passed a
  non-DLR `spir_basis`, matching `spir_basis_get_v`,
  `spir_basis_get_uhat_full`, and the four IR↔DLR conversion functions.
- `spir_basis_new_from_sve_and_regularizer` now documents plainly that both
  `conv_radius` and `regularizer_funcs` are ignored (with `regularizer_funcs`
  still required to be non-NULL for ABI compatibility) and no longer evaluates
  `regularizer_funcs` at `omega_max / 2`.
- `spir_sve_result_from_matrix` now canonicalizes singular-function signs
  (`u[l](xmax) >= 0`), matching `spir_sve_result_new` and
  `spir_sve_result_from_matrix_centrosymmetric`; individual `u_l` and `v_l`
  outputs can change sign together.

## [0.16.1] - 2026-12-20

### Added

- Fitters, sampling, and IR–DLR transforms in `sparse-gf-core` and
  `sparse-gf-dlr` accept caller-supplied tenferro engines for SVD-based
  operations. The unpublished `sparse-gf-minipole` crate also accepts
  caller-supplied engines and `threadteam::Exec` for MiniPole/ESPRIT work.
  Existing entry points remain serial (#415).

### Changed

- Crate rename: `sparse-gf-ir-core` -> `sparse-gf-core` and
  `sparse-gf-ir-basis` -> `sparse-gf-ir`. The version stays `0.16.1`, the
  C ABI and header (`libsparseir`, `spir_*`, `sparseir.h`) are unchanged, and
  existing direct dependencies only had their dependency names replaced
  (#430).

- SVE computation, IR basis construction, and Fourier evaluation in
  `sparse-gf-sve` and `sparse-gf-ir` default to serial execution.
  To opt into parallelism, pass a caller-owned `threadteam::Exec` to the
  new explicit-execution methods instead of enabling the removed `parallel`
  Cargo feature (#410).

### Added in the C API

- `sparse-gf-capi` adds the `spir_threadpool` handle and the
  `spir_sve_result_new_threadpool` and `spir_basis_new_threadpool` constructors
  for caller-controlled parallelism. The original constructors remain serial
  (#414).

Note: the git tag `v0.16.1` (13ddd273) marks a version bump that was never published; the published 0.16.1 is `sparse-gf-v0.16.1` (b91a1b3e). From 0.17.0 on, release tags are `sparse-gf-vX.Y.Z`.

## [0.16.0] - 2026-11-16

### Added

- The `sparse-ir-sve` crate: the SVE of integral kernels K(x, y), with the
  ACA-accelerated truncated SVD, and the numerics it is built on (Gauss
  quadrature, piecewise Legendre polynomials, `Df64`, the dense containers,
  the error type, the FPU guard, the rayon pool), without the physics of the
  IR basis, for use with other kernels. `sparse-ir-basis` re-exports its
  modules under the previous paths (`sparse_ir::sve`, `sparse_ir::gauss`,
  `sparse_ir::poly`, ...). Its `parallel` feature is off by default and
  turned on by that of `sparse-ir-core`. Within `sparse-ir-sve`, the
  machinery of the SVE (its strategies, the kernel matrices, the truncated
  SVD, the FPU guard, the thread pool) is public only under
  `sparse_ir_sve::unstable`, outside the semver guarantees of that crate.
  It stays reachable as before through the `sparse_ir::` paths (for
  example `sparse_ir::sve::compute_sve_dense`, `sparse_ir::tsvd`,
  `sparse_ir::kernelmatrix`), which are under the semver of `sparse-ir`.
- `compute_sve_dense`: the SVE by the dense column-pivoted QR of the fully
  formed blocks (what `compute_sve` does in f64), in f64 and double-double,
  to check the ACA path on a new kernel.
- `SegmentHints`: SVE hints given by the segment boundaries on the domain
  of a kernel (`new`), or by a number of segments of equal length
  (`uniform`), for any kernel, so that a kernel defined outside the crates
  needs no hints type of its own. Also `sparse_ir::SegmentHints`.
- `sve_residual`: max |K − Σ s_l u_l v_l| / s₀ of an SVE at points next to
  the ends and at the midpoint of every segment, which shows whether the
  segments of the hints resolve the kernel (`compute_sve` does not check
  it). Limited from below by the rounding of the evaluation in f64.
- `compute_sve_with` and `SVEOptions`: the SVE with options set by name
  (accuracy, cutoff, maximum number of singular values, working precision,
  full-domain expansion of a centrosymmetric kernel). `compute_sve` is
  unchanged. It replaces `compute_sve_general` (see Removed).
- `sparse_ir_sve::Error::kind` and `ErrorKind`: the category of an error
  of the SVE (invalid argument, not supported, internal), stable when
  variants are added.
- `SVEResult::truncate`: the expansion truncated at a relative threshold
  (its accuracy) and a maximum size, as an `SVEResult`. It replaces
  `SVEResult::part`, which returned the parts as a tuple (see Removed).

- `LogisticKernelWindowed`: the logistic kernel on an asymmetric frequency
  window `[omega_min, omega_max]`, which need not contain 0 (e.g.
  `[0, omega_max]`), the first built-in kernel that is not
  centrosymmetric. Its SVE is taken over the full domain, and
  `FiniteTempBasis` works on the kernel's domain (`omega_min()`; the DLR
  rejects poles outside the window). Not yet available through the C API.
- Default Matsubara sampling points for bases whose functions have no
  definite parity (`LogisticKernelWindowed`, `compute_sve_general`,
  `spir_sve_result_from_matrix`): a set symmetric in ±n selected in pairs
  by an interpolative decomposition (pivoted QR of the rows, as Kaye, Chen
  and Parcollet do for the DLR); with `mitigate`, about 10% more
  frequencies that minimize the noise variance of the fit. They were
  `NotSupported` (#183).
- `MatsubaraPointMethod` (`SignChanges`, `PairSelection`) with
  `FiniteTempBasis::matsubara_sampling_points` and
  `matsubara_sampling_points_from_uhat`, to choose the method of the
  Matsubara points explicitly, e.g. the pair selection for a basis of a
  centrosymmetric kernel.
- `BasisKernel`: the kernels `compute_sve`, `FiniteTempBasis` and `IrBasis`
  accept. It is implemented for every `CentrosymmKernel` (plus
  `KernelProperties + Clone + 'static`), so every kernel accepted before
  still is, and for `LogisticKernelWindowed`.
- `SVEKernel::xmin()` and `ymin()`, defaulting to the symmetric domain.
- `SVEOptions::cutoff_from_epsilon` and `ACCURACY_CUTOFF_FACTOR`: an SVE
  that resolves only the singular values a basis for ε uses, down to
  `max(2·ε_work, 1e-10·ε)`; in double-double 1.5–2.3× faster than
  `compute_sve`, with about 20% fewer singular values. Opt-in: the default
  SVE is unchanged.

### Changed

- `DiscretizedKernel::new` checks that the matrix has one row per Gauss point
  of `gauss_x` and one column per Gauss point of `gauss_y`, and returns
  `Result<Self>` with `Error::ShapeMismatch` otherwise (#362). Breaking: add
  a `?` or `unwrap` at the call. `sparse_ir_sve::Error` gains the variant
  `ShapeMismatch` and `sparse_ir_sve::ArrayRole`, which
  `sparse_ir::ArrayRole` now re-exports.
- The kernel traits are split into the mathematics of the SVE, defined in
  `sparse-ir-sve`, and the physics of the basis. `AbstractKernel` (values),
  `SVEKernel` (domain and SVE hints, taken out of `KernelProperties`),
  `ReducedKernel` (`compute_reduced`, taken out of `CentrosymmKernel`) and
  `ExpandableKernel` (the kernels `compute_sve` expands, by their symmetry,
  taken out of `BasisKernel`) come
  from `sparse-ir-sve`; `KernelProperties` (`ypower`, `conv_radius`,
  `regularizer`), `CentrosymmKernel` (`lambda`) and `BasisKernel`
  (`kernel_lambda`) stay in `sparse-ir-basis`, each extending the trait it
  was split from. Code that bounds on these traits is unchanged; a kernel
  defined outside the crates implements `SVEKernel` next to
  `KernelProperties`, `ReducedKernel` next to `CentrosymmKernel`, and, if it
  is not centrosymmetric, `ExpandableKernel` next to `BasisKernel`. Calling
  `xmax()` or `sve_hints()` on a concrete kernel needs `SVEKernel` in scope.
- `SVEHints::segments_x` and `segments_y` return the segment boundaries of
  the full domain `[xmin, xmax]` for every kernel, the centrosymmetric ones
  included (`LogisticSVEHints` and `RegularizedBoseSVEHints` returned those
  of `[0, 1]`); the SVE of a centrosymmetric kernel takes their half itself
  (`sparse_ir::sve::half_domain_segments`). Breaking for code that
  implements `SVEHints`: hints that return the half domain `[0, xmax]`, as
  0.15 asked of a centrosymmetric kernel, must return the full domain. The
  SVE over the full domain (a kernel that is not centrosymmetric, or
  `SVEOptions::full_domain`) rejects segments that do not run from `xmin`
  to `xmax` with `InvalidParameter`, instead of expanding part of the
  kernel; that of a centrosymmetric kernel still accepts half-domain hints,
  with the same result. The SVE uses the symmetry of the kernels that
  implement `ReducedKernel` (`AbstractKernel::is_centrosymmetric` is
  removed, see Removed). `spir_kernel_get_sve_hints_segments_x` and `_y`
  of the C API are unchanged.
- The accessors of `PiecewiseLegendrePoly` and
  `PiecewiseLegendrePolyVector` drop their `get_` prefix (`knots()`,
  `delta_x()`, `data()`, `norms()`, `polyorder()`, `domain()`, `l()`,
  `polys()`, ...), and `PiecewiseLegendrePolyVector::size` is `len` (with
  `is_empty`). The former names are removed (see Removed).
- `CustomNumeric` is sealed (implemented for `f64` and `Df64` only) and
  requires `ComplexField<RealField = Self>`, so `abs()` returns `Self`.
  `abs_as_same_type` and `is_valid` are removed (see Removed).
- `Mat::into_typed` and `Mat::from_typed`, the conversions to and from
  tenferro matrices, are methods of the trait
  `sparse_ir::matrix::MatTyped`, which a caller imports: `Mat` lives in
  `sparse-ir-sve`, which does not depend on tenferro.
- The functions of the SVE, the quadrature and the polynomials return
  `sparse_ir_sve::Error` (also `sparse_ir::sve::Error`), which converts into
  `sparse_ir::Error` (`?`, `From`).

- The double-double SVE over the full domain (`compute_sve_with` with
  `SVEOptions::full_domain`, which replaces `compute_sve_general`) computes
  that of a kernel that is not centrosymmetric by ACA as well (for a
  centrosymmetric kernel it keeps the dense column-pivoted QR, whose single
  block holds nearly degenerate pairs of singular values).
- `FiniteTempBasis::from_sve_result` accepts an SVE without parity for a
  `LogisticKernel` (it was `NotSupported`).
- The default Matsubara points are computed once per basis.
- The default sampling points of bases of centrosymmetric kernels are
  unchanged (Matsubara exactly, tau to rounding).
- Real-coefficient fits of `MatsubaraSampling` (`fit_real`, `fit_nd_real`,
  `spir_sampling_fit_zd`) solve the real least-squares problem. For points
  symmetric in ±n, such as the default ones, the result is unchanged (up
  to rounding) for any data; for other points see Fixed.

### Changed in the C API

- `spir_basis_get_n_default_matsus`, `spir_basis_get_default_matsus` (and
  their `_ext` variants) and `spir_uhat_get_default_matsus` now return
  `SPIR_COMPUTATION_SUCCESS` with the pair-selected points for bases whose
  functions have no definite parity (from `spir_sve_result_from_matrix`),
  instead of `SPIR_NOT_SUPPORTED`.

### Removed

- The duplicate names of the Gauss–Legendre rule and of the methods of
  `Rule` are removed, with no deprecated alias. Breaking, for the next
  minor release; use the name on the right:
  - `legendre_custom::<T>(n)`, `legendre_generic::<f64>(n)` →
    `legendre::<T>(n)` (the same rule)
  - `legendre_twofloat(n)`, `legendre_generic::<Df64>(n)` →
    `legendre::<Df64>(n)`, which is Newton's method, not xprec's rule: the
    points and weights differ by up to 3e-28 relative
  - `Rule::from_vectors`, `Rule::new_custom`, `Rule::from_vectors_custom`,
    `Rule::new_twofloat`, `Rule::from_vectors_twofloat` → `Rule::new`
  - `Rule::reseat_custom`, `Rule::reseat_twofloat` → `Rule::reseat`
  - `Rule::scale_custom`, `Rule::scale_twofloat` → `Rule::scale`
  - `Rule::validate_custom`, `Rule::validate_twofloat` → `Rule::validate`
- The following items of 0.15.0 (exported under `sparse_ir::`) are removed,
  with no deprecated alias. Breaking, for the next minor release; use the
  name on the right:
  - `compute_sve_general(kernel, epsilon, cutoff, max_num_svals, twork)` →
    `compute_sve_with(kernel, &options)`, with
    `SVEOptions::new().full_domain(true)` and the same parameters set by
    name
  - `SVEResult::part(eps, max_size)`, which returned a tuple →
    `SVEResult::truncate(eps, max_size)`, which returns an `SVEResult`
    (`u()`, `s()`, `v()`)
  - `AbstractKernel::is_centrosymmetric` → implement `ReducedKernel`. An
    implementation of `AbstractKernel` that defines `is_centrosymmetric`
    no longer compiles; delete that method.
  - The accessors of `PiecewiseLegendrePoly` with the prefix `get_`
    (`get_xmin`, `get_xmax`, `get_l`, `get_domain`, `get_knots`,
    `get_delta_x`, `get_symm`, `get_data`, `get_norms`, `get_polyorder`) →
    the same names without `get_`
  - `PiecewiseLegendrePolyVector::size` → `len`; its `get_polys`,
    `get_knots`, `get_delta_x`, `get_polyorder`, `get_norms`, `get_symm`,
    `get_data` → the same names without `get_`
  - `CustomNumeric::abs_as_same_type` → `abs`; `CustomNumeric::is_valid` →
    `is_finite`
  - `DiscretizedKernel::new_legacy` → `DiscretizedKernel::new`, with the
    segment boundaries
  - `PiecewiseLegendrePoly::evaluate_legendre_polynomial` (a Legendre series
    that does not depend on the polynomial) and
    `DiscretizedKernel::remove_weights_from_sve`, internal helpers, with no
    replacement

### Fixed

- Real-coefficient fits of `MatsubaraSampling` (`fit_real`, `fit_nd_real`,
  `spir_sampling_fit_zd`) at points not symmetric in ±n returned the real
  part of the complex least-squares solution, which with fewer points than
  functions does not fit its own input: at the positive halves of the
  default points, ‖A x − y‖/‖y‖ was 0.50 for data that real coefficients
  reproduce; it is now at rounding level.
- The asymptotic Matsubara model of functions without definite parity
  (wrong values at |n| ≥ n_asymp).
- `CentrosymmSVE::new` (and so `compute_sve`) rejects a centrosymmetric
  kernel whose domain is not symmetric, instead of returning the SVE of
  another kernel.
- C API: `spir_funcs_get_n_knots` and `spir_funcs_get_knots` merged knots
  closer than 1e-14, so a function set with a shorter segment (accepted by
  `spir_funcs_from_piecewise_legendre`) reported fewer than
  `n_segments + 1` knots. They now report the segment boundaries as they are.
- `special_functions::spherical_bessel_j` returned `(-1)^n j_n(x)` for a
  negative order, which is not `j_{-n}(x)` (that is `(-1)^n y_{n-1}(x)`).
  It now panics for a negative order, as it does for a negative `x`; the
  library itself never asks for one.

## [0.15.0] - 2026-10-31

### Added

- Fortran: `check_cpu_fma` and `fma_combination_is_supported`. `init_ir`
  calls the check before its first numerical call, so a library built with
  FMA stops with a message naming the requirement and the
  `RUSTFLAGS="-C target-feature=-fma"` build, instead of dying with SIGILL on
  a CPU without FMA (#353).

### Fixed

- C API: `spir_sve_result_from_matrix_centrosymmetric` ran its SVD on the
  matrix narrowed to `f64`, so the double-double low parts `K_even_low` /
  `K_odd_low` never reached the decomposition: the function delivered f64
  accuracy while its documentation promised DDouble, and the two entry
  points disagreed on precision for the same input. The decomposition now
  runs in `Df64`, as the non-centrosymmetric `spir_sve_result_from_matrix`
  already did; with f64 inputs the result is unchanged (#293).

## [0.14.0] - 2026-10-29

### Added

- The `parallel` feature (opt-in, off by default): the SVE decomposes its
  blocks on the current rayon pool (`RAYON_NUM_THREADS` or
  `ThreadPool::install` bound it). The results do not depend on the number
  of threads. Without it, as before, the SVE runs on the calling thread;
  the C API never enables it and keeps the parallel regions of sparse-ir on
  the calling thread. The SVDs of the fitters and of MiniPole (tenferro's
  `CpuBackend`) are unchanged: as before, they use a thread pool of their
  own, sized by `RAYON_NUM_THREADS` or all cores (#344).
- `SVEStrategy::blocks` (provided method) and `KernelBlock`: the weighted
  kernel blocks of an SVE strategy, evaluated on demand.
- `TworkType::auto_for(epsilon)`: the working precision that
  `TworkType::Auto` selects, or `Error::InvalidParameter` for an epsilon
  outside (0, 1) (#345).
- C API: `spir_build_uses_fma()` and `spir_cpu_has_fma()`. A binding that
  finds `spir_build_uses_fma() && !spir_cpu_has_fma()` can raise a clear
  error at import instead of the process dying with SIGILL on the first FMA
  instruction. `pylibsparseir` does so (#332).

### Changed

- The double-double SVE of `compute_sve` (ε below about 1e-8) computes the
  SVDs of its even and odd blocks by adaptive cross approximation (ACA),
  evaluating the kernel lazily: 7–11× faster on one thread (logistic
  kernel, Λ = 10⁴ to 10⁶, ε = 10⁻¹⁵). Against the dense column-pivoted
  QR, the singular values agree to the working precision relative to s₀
  and to 1e-15 relative over those a basis uses; their number can differ
  by one at the noise floor (a value near 2·ε_work·s₀, about 5e-32·s₀,
  e.g. for Λ = 3·10⁵ and 10⁶), so the length of the `SVEResult` can
  differ, but not the bases. The f64 SVE and `compute_sve_general` are
  unchanged (bitwise those of the previous release).
- Requires xprec 0.2.3.

### Changed in the C API

- `spir_sve_result_from_matrix` and
  `spir_sve_result_from_matrix_centrosymmetric` normalize the double-double
  pairs `(K_high, K_low)` passed in, and return `SPIR_INVALID_ARGUMENT` if
  their sum overflows. Normalized pairs, such as those of a correctly
  rounded double-double value, give the same result as before.
- `spir_choose_working_type` returns `SPIR_INVALID_ARGUMENT` for an epsilon
  that no SVE accepts (NaN, zero, negative, infinite, or 1 or more) instead
  of a precision; it used to return `SPIR_TWORK_FLOAT64X2` for NaN, 0 and
  negative values. Valid epsilons give the same precision as before (#345).

### Fixed

- The fitters return an error, not zeros or NaN, if the SVD of the sampling
  matrix has non-finite singular values.
- C API: `spir_sve_result_from_matrix` and
  `spir_sve_result_from_matrix_centrosymmetric` return
  `SPIR_INVALID_ARGUMENT` for an `order` other than the two
  `SPIR_ORDER_*` constants; they read the matrix as row-major (#325).
- C API: `spir_gauss_legendre_rule_piecewise_double` and `_ddouble` return
  `SPIR_INVALID_DIMENSION`, before reading `segments`, when
  `n_segments + 1` or `n * n_segments` overflows, and write no output on
  any error (#292).
- C API: the documentation of `spir_basis_get_default_matsus` states the
  buffer size it needs, the count of `spir_basis_get_n_default_matsus`,
  which can exceed the basis size (#347).
- The Fortran C bindings and the Python ctypes declarations are checked
  against the header in CI (#294).
