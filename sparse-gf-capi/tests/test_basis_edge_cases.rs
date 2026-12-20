//! Basis construction at the edges of its valid input, through the C API.
//!
//! Each test states the status the library returned before the fix.

use sparse_gf_capi::*;
use std::ptr;

const BETA: f64 = 10.0;
const WMAX: f64 = 1.0;
const EPS: f64 = 1e-6;

const STATISTICS: [i32; 2] = [SPIR_STATISTICS_FERMIONIC, SPIR_STATISTICS_BOSONIC];

fn new_basis(statistics: i32, kernel: *const spir_kernel, max_size: i32) -> *mut spir_basis {
    let mut status = SPIR_INTERNAL_ERROR;
    let basis = unsafe {
        spir_basis_new(
            statistics,
            BETA,
            WMAX,
            EPS,
            kernel,
            ptr::null(),
            max_size,
            &mut status,
        )
    };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS, "max_size = {max_size}");
    assert!(!basis.is_null());
    basis
}

fn singular_values(basis: *const spir_basis) -> Vec<f64> {
    let mut size = 0;
    assert_eq!(
        unsafe { spir_basis_get_size(basis, &mut size) },
        SPIR_COMPUTATION_SUCCESS
    );
    let mut svals = vec![0.0; size as usize];
    assert_eq!(
        unsafe { spir_basis_get_svals(basis, svals.as_mut_ptr()) },
        SPIR_COMPUTATION_SUCCESS
    );
    svals
}

/// Until #285, `max_size = 1` truncated the SVE to its largest singular
/// value, which is even, so the odd block of the SVE was empty. The empty
/// block made the core panic and `spir_basis_new` returned
/// SPIR_INTERNAL_ERROR (-7) with a NULL basis. The SVE is now kept in full
/// and only the basis is truncated; the SVE truncation itself is tested in
/// the core (`compute_sve` with `max_num_svals = Some(1)`).
#[test]
fn basis_new_accepts_max_size_one() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let full = new_basis(statistics, kernel, -1);
        let full_svals = singular_values(full);
        assert!(full_svals.len() > 2);
        for max_size in [1, 2] {
            let basis = new_basis(statistics, kernel, max_size);
            // The same SVE computation, truncated: the leading values agree exactly.
            assert_eq!(
                singular_values(basis),
                full_svals[..max_size as usize].to_vec()
            );
            unsafe { spir_basis_release(basis) };
        }
        unsafe { spir_basis_release(full) };
    }
    unsafe { spir_kernel_release(kernel) };
}

// ---------------------------------------------------------------------------
// Default Matsubara points of a basis without parity (#183)
// ---------------------------------------------------------------------------

/// A sentinel that no status or point count takes
const UNTOUCHED: i32 = 12345;

/// Row-major full-domain discretization of the logistic kernel (Λ = β ωmax),
/// with its segments and Gauss order, in the form that
/// `spir_sve_result_from_matrix` takes
struct FullDomainMatrix {
    k_high: Vec<f64>,
    nx: usize,
    ny: usize,
    segs_x: Vec<f64>,
    segs_y: Vec<f64>,
    n_gauss: usize,
}

fn logistic_full_domain_matrix() -> FullDomainMatrix {
    use sparse_gf::gauss::legendre;
    use sparse_gf::kernel::{LogisticKernel, SVEHints, SVEKernel};
    use sparse_gf::kernelmatrix::matrix_from_gauss_noncentrosymmetric;

    let kernel = LogisticKernel::new(BETA * WMAX).unwrap();
    let hints = kernel.sve_hints::<f64>(EPS);
    let (segs_x, segs_y) = (hints.segments_x(), hints.segments_y());
    let rule = legendre::<f64>(hints.ngauss());
    let matrix = matrix_from_gauss_noncentrosymmetric(
        &kernel,
        &rule.piecewise(&segs_x).unwrap(),
        &rule.piecewise(&segs_y).unwrap(),
        &hints,
    )
    .apply_weights_for_sve();
    let (nx, ny) = *matrix.shape();
    let k_high: Vec<f64> = (0..nx * ny).map(|k| matrix[[k / ny, k % ny]]).collect();
    FullDomainMatrix {
        k_high,
        nx,
        ny,
        segs_x,
        segs_y,
        n_gauss: hints.ngauss(),
    }
}

/// `spir_sve_result_from_matrix` on the entries `k_high` with the segments of
/// `m` multiplied by `scale`
fn sve_from_matrix(
    m: &FullDomainMatrix,
    k_high: &[f64],
    scale: f64,
) -> (i32, *mut spir_sve_result) {
    let segs_x: Vec<f64> = m.segs_x.iter().map(|s| scale * s).collect();
    let segs_y: Vec<f64> = m.segs_y.iter().map(|s| scale * s).collect();
    let mut status = SPIR_INTERNAL_ERROR;
    let sve = unsafe {
        spir_sve_result_from_matrix(
            k_high.as_ptr(),
            ptr::null(),
            m.nx as i32,
            m.ny as i32,
            SPIR_ORDER_ROW_MAJOR,
            segs_x.as_ptr(),
            (segs_x.len() - 1) as i32,
            segs_y.as_ptr(),
            (segs_y.len() - 1) as i32,
            m.n_gauss as i32,
            EPS,
            &mut status,
        )
    };
    (status, sve)
}

/// SVE of the logistic kernel (Λ = β ωmax) computed by
/// `spir_sve_result_from_matrix` from its full-domain discretization. Its
/// singular functions carry no parity (`symm = 0`), unlike those of
/// `spir_sve_result_new` or the centrosymmetric variant.
fn sve_without_parity() -> *mut spir_sve_result {
    let m = logistic_full_domain_matrix();
    let (status, sve) = sve_from_matrix(&m, &m.k_high, 1.0);
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    assert!(!sve.is_null());
    sve
}

/// Status of each default-Matsubara getter for `basis`, and whether the
/// getter left its outputs untouched
fn default_matsus_statuses(basis: *const spir_basis) -> Vec<(&'static str, i32, bool)> {
    let mut rows = Vec::new();
    for positive_only in [false, true] {
        let mut n = UNTOUCHED;
        let status = unsafe { spir_basis_get_n_default_matsus(basis, positive_only, &mut n) };
        rows.push(("spir_basis_get_n_default_matsus", status, n == UNTOUCHED));

        let mut points = vec![i64::from(UNTOUCHED); 64];
        let status =
            unsafe { spir_basis_get_default_matsus(basis, positive_only, points.as_mut_ptr()) };
        let untouched = points.iter().all(|&p| p == i64::from(UNTOUCHED));
        rows.push(("spir_basis_get_default_matsus", status, untouched));

        for fence in [false, true] {
            let mut n = UNTOUCHED;
            let status = unsafe {
                spir_basis_get_n_default_matsus_ext(basis, positive_only, fence, 10, &mut n)
            };
            rows.push((
                "spir_basis_get_n_default_matsus_ext",
                status,
                n == UNTOUCHED,
            ));

            let (mut points, mut n) = (vec![i64::from(UNTOUCHED); 64], UNTOUCHED);
            let status = unsafe {
                spir_basis_get_default_matsus_ext(
                    basis,
                    positive_only,
                    fence,
                    10,
                    points.len() as i32,
                    points.as_mut_ptr(),
                    &mut n,
                )
            };
            let untouched = n == UNTOUCHED && points.iter().all(|&p| p == i64::from(UNTOUCHED));
            rows.push(("spir_basis_get_default_matsus_ext", status, untouched));

            for getter in [spir_basis_get_uhat, spir_basis_get_uhat_full] {
                let mut status = SPIR_INTERNAL_ERROR;
                let uhat = unsafe { getter(basis, &mut status) };
                assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                let (mut points, mut n) = (vec![i64::from(UNTOUCHED); 64], UNTOUCHED);
                let status = unsafe {
                    spir_uhat_get_default_matsus(
                        uhat,
                        positive_only,
                        fence,
                        10,
                        points.len() as i32,
                        points.as_mut_ptr(),
                        &mut n,
                    )
                };
                let untouched = n == UNTOUCHED && points.iter().all(|&p| p == i64::from(UNTOUCHED));
                rows.push(("spir_uhat_get_default_matsus", status, untouched));
                unsafe { spir_funcs_release(uhat) };
            }
        }
    }
    rows
}

/// The default Matsubara points are selected from the real and imaginary
/// parts of the basis functions, which needs no parity: a basis built on an
/// SVE without parity (`spir_sve_result_from_matrix`) has them too, and every
/// getter succeeds and writes them. They were SPIR_NOT_SUPPORTED, and before
/// that a core panic ("Cannot detect parity", SPIR_INTERNAL_ERROR).
#[test]
fn default_matsus_of_a_basis_without_parity_are_supported() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let sve = sve_without_parity();

    for statistics in STATISTICS {
        let basis =
            unsafe { spir_basis_new(statistics, BETA, WMAX, EPS, kernel, sve, -1, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        for (getter, status, untouched) in default_matsus_statuses(basis) {
            assert_eq!(
                status, SPIR_COMPUTATION_SUCCESS,
                "{getter}, statistics {statistics}"
            );
            assert!(!untouched, "{getter} wrote nothing");
        }

        // Neither do the default tau points
        let mut n_taus = 0;
        assert_eq!(
            unsafe { spir_basis_get_n_default_taus(basis, &mut n_taus) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert!(n_taus > 0);
        unsafe { spir_basis_release(basis) };
    }
    unsafe { spir_sve_result_release(sve) };
    unsafe { spir_kernel_release(kernel) };
}

/// The same getters succeed for a basis of the same kernel with parity
#[test]
fn default_matsus_of_a_basis_with_parity_are_supported() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    for statistics in STATISTICS {
        let basis = new_basis(statistics, kernel, -1);
        for (getter, status, untouched) in default_matsus_statuses(basis) {
            assert_eq!(
                status, SPIR_COMPUTATION_SUCCESS,
                "{getter}, statistics {statistics}"
            );
            assert!(!untouched, "{getter} wrote nothing");
        }
        unsafe { spir_basis_release(basis) };
    }
    unsafe { spir_kernel_release(kernel) };
}

// ---------------------------------------------------------------------------
// Invalid parameters of the basis constructors
// ---------------------------------------------------------------------------

/// Status and basis of `spir_basis_new` with the given parameters
fn try_basis_new(
    statistics: i32,
    kernel: *const spir_kernel,
    sve: *const spir_sve_result,
    epsilon: f64,
    max_size: i32,
) -> (i32, *mut spir_basis) {
    let mut status = SPIR_INTERNAL_ERROR;
    let basis = unsafe {
        spir_basis_new(
            statistics,
            BETA,
            WMAX,
            epsilon,
            kernel,
            sve,
            max_size,
            &mut status,
        )
    };
    (status, basis)
}

/// max_size = 0 was a core panic (SPIR_INTERNAL_ERROR, -7), and epsilon > 1
/// too; epsilon = 1 gave a basis of size 1. All are invalid arguments now,
/// with and without a precomputed SVE.
#[test]
fn basis_new_rejects_max_size_zero_and_epsilon_of_one_or_more() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let sve = unsafe { spir_sve_result_new(kernel, EPS, -1, -1, SPIR_TWORK_AUTO, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        for sve in [ptr::null(), sve as *const spir_sve_result] {
            for (epsilon, max_size) in [(EPS, 0), (1.0, -1), (2.0, -1)] {
                let (status, basis) = try_basis_new(statistics, kernel, sve, epsilon, max_size);
                assert_eq!(
                    status, SPIR_INVALID_ARGUMENT,
                    "statistics = {statistics}, sve = {sve:?}, epsilon = {epsilon}, max_size = {max_size}"
                );
                assert!(basis.is_null());
            }
        }
    }
    unsafe { spir_sve_result_release(sve) };
    unsafe { spir_kernel_release(kernel) };
}

/// An SVE on [-2, 2] × [-2, 2] made the Fourier transform of the basis
/// functions panic (SPIR_INTERNAL_ERROR, -7).
#[test]
fn basis_new_rejects_an_sve_on_another_domain() {
    let m = logistic_full_domain_matrix();
    let (status, sve) = sve_from_matrix(&m, &m.k_high, 2.0);
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let mut kernel_status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut kernel_status) };
    assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let (status, basis) = try_basis_new(statistics, kernel, sve, EPS, -1);
        assert_eq!(status, SPIR_INVALID_ARGUMENT, "statistics = {statistics}");
        assert!(basis.is_null());
    }
    unsafe { spir_kernel_release(kernel) };
    unsafe { spir_sve_result_release(sve) };
}

/// An SVE from spir_sve_result_from_matrix whose segments end 1e-13 inside
/// ±1 passes the domain check of spir_basis_new. Its Fourier transform then
/// evaluated the functions at x = 1 and panicked (SPIR_INTERNAL_ERROR, -7),
/// and its u functions ended inside [0, β]. The basis is built now, and its
/// u functions evaluate at τ = 0 and β.
#[test]
fn basis_new_accepts_an_sve_just_inside_the_unit_domain() {
    let m = logistic_full_domain_matrix();
    let (status, sve) = sve_from_matrix(&m, &m.k_high, 1.0 - 1e-13);
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let mut kernel_status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut kernel_status) };
    assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let (status, basis) = try_basis_new(statistics, kernel, sve, EPS, -1);
        assert_eq!(
            status, SPIR_COMPUTATION_SUCCESS,
            "statistics = {statistics}"
        );
        let mut size = 0;
        assert_eq!(
            unsafe { spir_basis_get_size(basis, &mut size) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut status = SPIR_INTERNAL_ERROR;
        let u = unsafe { spir_basis_get_u(basis, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut out = vec![0.0; size as usize];
        for tau in [0.0, BETA] {
            assert_eq!(
                unsafe { spir_funcs_eval(u, tau, out.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS,
                "statistics = {statistics}, tau = {tau}"
            );
            assert!(out.iter().all(|v| v.is_finite()));
        }
        unsafe { spir_funcs_release(u) };
        unsafe { spir_basis_release(basis) };
    }
    unsafe { spir_kernel_release(kernel) };
    unsafe { spir_sve_result_release(sve) };
}

// ---------------------------------------------------------------------------
// Invalid parameters of the SVE constructors
// ---------------------------------------------------------------------------

/// `spir_sve_result_new` with epsilon = 1 used to succeed and return an SVE
/// that failed later; epsilon >= 1 is an invalid argument now.
#[test]
fn sve_result_new_rejects_epsilon_of_one_or_more() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    for epsilon in [1.0, 2.0] {
        let mut status = SPIR_INTERNAL_ERROR;
        let sve =
            unsafe { spir_sve_result_new(kernel, epsilon, -1, -1, SPIR_TWORK_AUTO, &mut status) };
        assert_eq!(status, SPIR_INVALID_ARGUMENT, "epsilon = {epsilon}");
        assert!(sve.is_null());
    }
    unsafe { spir_kernel_release(kernel) };
}

/// `spir_sve_result_truncate` with max_size = 0 or epsilon > 1 was a core
/// panic (-7), and epsilon = 1 kept one value. epsilon = 0 keeps them all.
#[test]
fn sve_result_truncate_checks_its_parameters() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    let sve = unsafe { spir_sve_result_new(kernel, EPS, -1, -1, SPIR_TWORK_AUTO, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let mut n_full = 0;
    assert_eq!(
        unsafe { spir_sve_result_get_size(sve, &mut n_full) },
        SPIR_COMPUTATION_SUCCESS
    );

    for (epsilon, max_size) in [(1e-3, 0), (1.0, -1), (1.5, -1)] {
        let mut status = SPIR_INTERNAL_ERROR;
        let truncated = unsafe { spir_sve_result_truncate(sve, epsilon, max_size, &mut status) };
        assert_eq!(
            status, SPIR_INVALID_ARGUMENT,
            "epsilon = {epsilon}, max_size = {max_size}"
        );
        assert!(truncated.is_null());
    }
    let mut status = SPIR_INTERNAL_ERROR;
    let all = unsafe { spir_sve_result_truncate(sve, 0.0, -1, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let mut n_all = 0;
    assert_eq!(
        unsafe { spir_sve_result_get_size(all, &mut n_all) },
        SPIR_COMPUTATION_SUCCESS
    );
    assert_eq!(n_all, n_full);

    unsafe { spir_sve_result_release(all) };
    unsafe { spir_sve_result_release(sve) };
    unsafe { spir_kernel_release(kernel) };
}

/// A basis on an SVE truncated to 2 functions has no default tau sampling
/// points: they need the extrema of u_1, which has none. Indexing the empty
/// extrema panicked (SPIR_INTERNAL_ERROR, -7); the default points are not
/// supported now. Points that need only u_0 and u_1, and the default
/// real-frequency points, are still returned.
#[test]
fn default_taus_of_an_sve_truncated_to_two_functions_are_not_supported() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    let sve = unsafe { spir_sve_result_new(kernel, EPS, -1, -1, SPIR_TWORK_AUTO, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let truncated = unsafe { spir_sve_result_truncate(sve, 0.0, 2, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let (status, basis) = try_basis_new(statistics, kernel, truncated, EPS, -1);
        assert_eq!(
            status, SPIR_COMPUTATION_SUCCESS,
            "statistics = {statistics}"
        );

        let mut n = UNTOUCHED;
        assert_eq!(
            unsafe { spir_basis_get_n_default_taus(basis, &mut n) },
            SPIR_NOT_SUPPORTED
        );
        assert_eq!(n, UNTOUCHED);
        let mut points = vec![f64::NAN; 16];
        assert_eq!(
            unsafe { spir_basis_get_default_taus(basis, points.as_mut_ptr()) },
            SPIR_NOT_SUPPORTED
        );
        assert!(points.iter().all(|p| p.is_nan()));
        let mut returned = UNTOUCHED;
        assert_eq!(
            unsafe {
                spir_basis_get_default_taus_ext(basis, 5, points.as_mut_ptr(), &mut returned)
            },
            SPIR_NOT_SUPPORTED
        );
        assert_eq!(returned, UNTOUCHED);

        // One point: the root of u_1
        assert_eq!(
            unsafe {
                spir_basis_get_default_taus_ext(basis, 1, points.as_mut_ptr(), &mut returned)
            },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(returned, 1);
        let mut n_ws = 0;
        assert_eq!(
            unsafe { spir_basis_get_n_default_ws(basis, &mut n_ws) },
            SPIR_COMPUTATION_SUCCESS
        );
        assert!(n_ws > 0);
        unsafe { spir_basis_release(basis) };
    }
    unsafe { spir_sve_result_release(truncated) };
    unsafe { spir_sve_result_release(sve) };
    unsafe { spir_kernel_release(kernel) };
}

/// A matrix of rank 0 leaves no singular functions: the empty vector of
/// functions made the C API panic (SPIR_INTERNAL_ERROR, -7).
#[test]
fn sve_result_from_matrix_rejects_a_matrix_of_rank_zero() {
    let m = logistic_full_domain_matrix();
    let zeros = vec![0.0; m.k_high.len()];
    let (status, sve) = sve_from_matrix(&m, &zeros, 1.0);
    assert_eq!(status, SPIR_INVALID_ARGUMENT);
    assert!(sve.is_null());
}

/// epsilon >= 1 is rejected before the matrix is decomposed. The matrix has
/// one row more than its segments and Gauss points describe: if the SVD ran,
/// removing the Gauss weights would index past them and panic
/// (SPIR_INTERNAL_ERROR, -7), which is what happened before the check moved
/// ahead of the SVD.
#[test]
fn sve_result_from_matrix_rejects_epsilon_of_one_or_more_before_the_svd() {
    let m = logistic_full_domain_matrix();
    let mut k_high = m.k_high.clone();
    k_high.extend(std::iter::repeat_n(0.0, m.ny)); // one extra row
    for epsilon in [1.0, 2.0] {
        let mut status = SPIR_INTERNAL_ERROR;
        let sve = unsafe {
            spir_sve_result_from_matrix(
                k_high.as_ptr(),
                ptr::null(),
                (m.nx + 1) as i32,
                m.ny as i32,
                SPIR_ORDER_ROW_MAJOR,
                m.segs_x.as_ptr(),
                (m.segs_x.len() - 1) as i32,
                m.segs_y.as_ptr(),
                (m.segs_y.len() - 1) as i32,
                m.n_gauss as i32,
                epsilon,
                &mut status,
            )
        };
        assert_eq!(status, SPIR_INVALID_ARGUMENT, "epsilon = {epsilon}");
        assert!(sve.is_null());
    }
}

/// Positive-only Matsubara sampling on a basis without parity (#298).
///
/// The functions u_l(τ) are real whether or not they have a parity, so
/// û_l(-iν) = conj(û_l(iν)) and a real G(τ) has real coefficients: the
/// positive-only fit, which solves for real coefficients, is exact for it.
/// Parity only makes each û_l purely real or imaginary. The round trip
/// coefficients → G(iν) → coefficients must recover real coefficients.
#[test]
fn positive_only_matsubara_sampling_of_a_basis_without_parity_is_exact() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    let sve = sve_without_parity();

    for statistics in STATISTICS {
        let basis =
            unsafe { spir_basis_new(statistics, BETA, WMAX, EPS, kernel, sve, -1, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut size = 0;
        assert_eq!(
            unsafe { spir_basis_get_size(basis, &mut size) },
            SPIR_COMPUTATION_SUCCESS
        );

        // Non-negative frequencies of the matching kind, twice as many as
        // the basis size so that the real fit is overdetermined
        let first = if statistics == SPIR_STATISTICS_FERMIONIC {
            1
        } else {
            0
        };
        let points: Vec<i64> = (0..2 * i64::from(size))
            .map(|k| first + 2 * k * k)
            .collect();
        let sampling = unsafe {
            spir_matsu_sampling_new(
                basis,
                true,
                points.len() as i32,
                points.as_ptr(),
                &mut status,
            )
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let coeffs: Vec<f64> = (0..size)
            .map(|l| (0.7 * f64::from(l) + 0.3).sin() * 0.9_f64.powi(l))
            .collect();
        let mut giv = vec![num_complex::Complex64::new(0.0, 0.0); points.len()];
        let dims = [size];
        assert_eq!(
            unsafe {
                spir_sampling_eval_dz(
                    sampling,
                    ptr::null(),
                    SPIR_ORDER_COLUMN_MAJOR,
                    1,
                    dims.as_ptr(),
                    0,
                    coeffs.as_ptr(),
                    giv.as_mut_ptr(),
                )
            },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut fitted = vec![0.0; coeffs.len()];
        let dims = [points.len() as i32];
        assert_eq!(
            unsafe {
                spir_sampling_fit_zd(
                    sampling,
                    ptr::null(),
                    SPIR_ORDER_COLUMN_MAJOR,
                    1,
                    dims.as_ptr(),
                    0,
                    giv.as_ptr(),
                    fitted.as_mut_ptr(),
                )
            },
            SPIR_COMPUTATION_SUCCESS
        );
        let err = coeffs
            .iter()
            .zip(&fitted)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!("statistics {statistics}: size {size}, max |Δc| = {err:e}");
        assert!(err < 1e-8, "statistics {statistics}: max |Δc| = {err:e}");

        unsafe { spir_sampling_release(sampling) };
        unsafe { spir_basis_release(basis) };
    }
    unsafe { spir_sve_result_release(sve) };
    unsafe { spir_kernel_release(kernel) };
}

/// The capacity-limited tau getter must agree with the count and unrestricted
/// getters for a DLR, not silently return zero nodes (#359).
#[test]
fn dlr_default_taus_ext_matches_the_unrestricted_getters() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let ir = new_basis(statistics, kernel, -1);
        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = unsafe { spir_dlr_new_independent(statistics, BETA, WMAX, EPS, &mut dlr_status) };
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        for (label, basis) in [("IR", ir), ("DLR", dlr)] {
            let mut n = UNTOUCHED;
            assert_eq!(
                unsafe { spir_basis_get_n_default_taus(basis, &mut n) },
                SPIR_COMPUTATION_SUCCESS,
                "{label}, statistics {statistics}"
            );
            assert!(n > 0, "{label}, statistics {statistics}");

            let mut unrestricted = vec![f64::NAN; n as usize];
            assert_eq!(
                unsafe { spir_basis_get_default_taus(basis, unrestricted.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );

            let mut returned = UNTOUCHED;
            let mut extended = vec![f64::NAN; n as usize];
            assert_eq!(
                unsafe {
                    spir_basis_get_default_taus_ext(basis, n, extended.as_mut_ptr(), &mut returned)
                },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(returned, n, "{label}, statistics {statistics}: _ext count");
            assert_eq!(
                extended, unrestricted,
                "{label}, statistics {statistics}: _ext nodes"
            );
        }

        // A DLR has a fixed node set one per pole: a larger request is
        // capped at it, while the old _ext path returned zero nodes.
        let mut n = 0;
        assert_eq!(
            unsafe { spir_basis_get_n_default_taus(dlr, &mut n) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut unrestricted = vec![0.0; n as usize];
        assert_eq!(
            unsafe { spir_basis_get_default_taus(dlr, unrestricted.as_mut_ptr()) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut extended = vec![f64::NAN; n as usize + 3];
        let mut returned = UNTOUCHED;
        assert_eq!(
            unsafe {
                spir_basis_get_default_taus_ext(dlr, n + 3, extended.as_mut_ptr(), &mut returned)
            },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(returned, n, "statistics {statistics}");
        assert_eq!(
            &extended[..n as usize],
            unrestricted.as_slice(),
            "statistics {statistics}"
        );

        // A smaller request truncates the fixed set in the same order.
        let mut truncated = vec![f64::NAN; (n - 1) as usize];
        let mut returned = UNTOUCHED;
        assert_eq!(
            unsafe {
                spir_basis_get_default_taus_ext(dlr, n - 1, truncated.as_mut_ptr(), &mut returned)
            },
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(returned, n - 1, "statistics {statistics}");
        assert_eq!(
            truncated.as_slice(),
            &unrestricted[..(n - 1) as usize],
            "statistics {statistics}"
        );

        // The error path is unchanged for DLR too: a NULL buffer or a
        // negative request is rejected before any dispatch.
        let mut returned = UNTOUCHED;
        assert_eq!(
            unsafe { spir_basis_get_default_taus_ext(dlr, 1, ptr::null_mut(), &mut returned) },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(returned, UNTOUCHED);
        assert_eq!(
            unsafe {
                spir_basis_get_default_taus_ext(dlr, -1, extended.as_mut_ptr(), &mut returned)
            },
            SPIR_INVALID_ARGUMENT
        );
        assert_eq!(returned, UNTOUCHED);

        unsafe { spir_basis_release(dlr) };
        unsafe { spir_basis_release(ir) };
    }
    unsafe { spir_kernel_release(kernel) };
}

/// The same stale DLR arm affected the capacity-limited Matsubara getters;
/// they must now expose the same interpolation nodes as the unrestricted
/// getters (#359).
#[test]
fn dlr_default_matsus_ext_match_the_unrestricted_getters() {
    let mut status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut status) };
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let ir = new_basis(statistics, kernel, -1);
        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = unsafe { spir_dlr_new_independent(statistics, BETA, WMAX, EPS, &mut dlr_status) };
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        let mut ir_size = 0;
        assert_eq!(
            unsafe { spir_basis_get_size(ir, &mut ir_size) },
            SPIR_COMPUTATION_SUCCESS
        );
        let mut dlr_size = 0;
        assert_eq!(
            unsafe { spir_basis_get_size(dlr, &mut dlr_size) },
            SPIR_COMPUTATION_SUCCESS
        );

        for positive_only in [false, true] {
            // With fence = false and basis_size = ir_size, the IR _ext getters
            // select the same points as the unrestricted getters.
            let mut n_ir = UNTOUCHED;
            assert_eq!(
                unsafe { spir_basis_get_n_default_matsus(ir, positive_only, &mut n_ir) },
                SPIR_COMPUTATION_SUCCESS
            );
            let mut ir_points = vec![i64::from(UNTOUCHED); n_ir as usize];
            assert_eq!(
                unsafe { spir_basis_get_default_matsus(ir, positive_only, ir_points.as_mut_ptr()) },
                SPIR_COMPUTATION_SUCCESS
            );
            let mut n_total = UNTOUCHED;
            assert_eq!(
                unsafe {
                    spir_basis_get_n_default_matsus_ext(
                        ir,
                        positive_only,
                        false,
                        ir_size,
                        &mut n_total,
                    )
                },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(n_total, n_ir, "IR, statistics {statistics}");
            let mut ext_points = vec![i64::from(UNTOUCHED); n_total as usize];
            let mut returned = UNTOUCHED;
            assert_eq!(
                unsafe {
                    spir_basis_get_default_matsus_ext(
                        ir,
                        positive_only,
                        false,
                        ir_size,
                        n_total,
                        ext_points.as_mut_ptr(),
                        &mut returned,
                    )
                },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(returned, n_total, "IR, statistics {statistics}");
            assert_eq!(ext_points, ir_points, "IR, statistics {statistics}");

            let mut n_dlr = UNTOUCHED;
            assert_eq!(
                unsafe { spir_basis_get_n_default_matsus(dlr, positive_only, &mut n_dlr) },
                SPIR_COMPUTATION_SUCCESS
            );
            assert!(n_dlr > 0, "statistics {statistics}");
            let mut dlr_points = vec![i64::from(UNTOUCHED); n_dlr as usize];
            assert_eq!(
                unsafe {
                    spir_basis_get_default_matsus(dlr, positive_only, dlr_points.as_mut_ptr())
                },
                SPIR_COMPUTATION_SUCCESS
            );

            // DLR nodes are fixed by its poles: fence does not change them.
            for fence in [false, true] {
                let mut n_total = UNTOUCHED;
                assert_eq!(
                    unsafe {
                        spir_basis_get_n_default_matsus_ext(
                            dlr,
                            positive_only,
                            fence,
                            dlr_size,
                            &mut n_total,
                        )
                    },
                    SPIR_COMPUTATION_SUCCESS
                );
                assert_eq!(
                    n_total, n_dlr,
                    "DLR, statistics {statistics}, fence {fence}"
                );

                let mut ext_points = vec![i64::from(UNTOUCHED); n_total as usize];
                let mut returned = UNTOUCHED;
                assert_eq!(
                    unsafe {
                        spir_basis_get_default_matsus_ext(
                            dlr,
                            positive_only,
                            fence,
                            dlr_size,
                            n_total,
                            ext_points.as_mut_ptr(),
                            &mut returned,
                        )
                    },
                    SPIR_COMPUTATION_SUCCESS
                );
                assert_eq!(
                    returned, n_total,
                    "DLR, statistics {statistics}, fence {fence}"
                );
                assert_eq!(
                    ext_points, dlr_points,
                    "DLR, statistics {statistics}, fence {fence}"
                );
            }

            // Count-only query and the too-small-capacity error path are
            // unchanged (the function reports the required count).
            let mut n_total = UNTOUCHED;
            assert_eq!(
                unsafe {
                    spir_basis_get_default_matsus_ext(
                        dlr,
                        positive_only,
                        false,
                        dlr_size,
                        0,
                        ptr::null_mut(),
                        &mut n_total,
                    )
                },
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(n_total, n_dlr);
            let mut sentinel = vec![i64::from(UNTOUCHED); n_dlr as usize];
            let mut returned = UNTOUCHED;
            assert_eq!(
                unsafe {
                    spir_basis_get_default_matsus_ext(
                        dlr,
                        positive_only,
                        false,
                        dlr_size,
                        n_dlr - 1,
                        sentinel.as_mut_ptr(),
                        &mut returned,
                    )
                },
                SPIR_INVALID_ARGUMENT
            );
            assert_eq!(returned, n_dlr);
            assert!(sentinel.iter().all(|&p| p == i64::from(UNTOUCHED)));
        }

        unsafe { spir_basis_release(dlr) };
        unsafe { spir_basis_release(ir) };
    }
    unsafe { spir_kernel_release(kernel) };
}

/// A DLR has no continuous real-frequency functions, so `spir_basis_get_v`
/// must report SPIR_NOT_SUPPORTED (-5) and return NULL instead of the
/// SPIR_INTERNAL_ERROR (-7) it reported before #363. The IR basis built from
/// the same kernel still has v.
#[test]
fn dlr_get_v_is_not_supported() {
    let mut kernel_status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut kernel_status) };
    assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let ir = new_basis(statistics, kernel, -1);
        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = unsafe { spir_dlr_new(ir, &mut dlr_status) };
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        let mut ir_status = SPIR_INTERNAL_ERROR;
        let v_ir = unsafe { spir_basis_get_v(ir, &mut ir_status) };
        assert_eq!(
            ir_status, SPIR_COMPUTATION_SUCCESS,
            "IR, statistics {statistics}"
        );
        assert!(!v_ir.is_null(), "IR, statistics {statistics}");
        unsafe { spir_funcs_release(v_ir) };

        let mut v_status = SPIR_INTERNAL_ERROR;
        let v_dlr = unsafe { spir_basis_get_v(dlr, &mut v_status) };
        assert_eq!(v_status, SPIR_NOT_SUPPORTED, "DLR, statistics {statistics}");
        assert!(v_dlr.is_null(), "DLR, statistics {statistics}");

        unsafe { spir_basis_release(dlr) };
        unsafe { spir_basis_release(ir) };
    }
    unsafe { spir_kernel_release(kernel) };
}

/// Every DLR / not-a-DLR mismatch reports `SPIR_NOT_SUPPORTED` (-5) and leaves
/// caller output buffers untouched (#369 item 4):
/// - DLR basis: `spir_basis_get_v`, `spir_basis_get_uhat_full`
/// - IR (non-DLR) basis: `spir_dlr_get_npoles`, `spir_dlr_get_poles`,
///   `spir_ir2dlr_dd`, `spir_ir2dlr_zz`, `spir_dlr2ir_dd`, `spir_dlr2ir_zz`
#[test]
fn dlr_and_non_dlr_unsupported_operations_return_not_supported() {
    use num_complex::Complex64;

    let mut kernel_status = SPIR_INTERNAL_ERROR;
    let kernel = unsafe { spir_logistic_kernel_new(BETA * WMAX, &mut kernel_status) };
    assert_eq!(kernel_status, SPIR_COMPUTATION_SUCCESS);

    for statistics in STATISTICS {
        let ir = new_basis(statistics, kernel, -1);
        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = unsafe { spir_dlr_new(ir, &mut dlr_status) };
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        // DLR basis: get_v and get_uhat_full are not supported
        let mut st = SPIR_INTERNAL_ERROR;
        let v_dlr = unsafe { spir_basis_get_v(dlr, &mut st) };
        assert_eq!(st, SPIR_NOT_SUPPORTED, "get_v on DLR, stat {statistics}");
        assert!(v_dlr.is_null());

        let mut st = SPIR_INTERNAL_ERROR;
        let uhat_full_dlr = unsafe { spir_basis_get_uhat_full(dlr, &mut st) };
        assert_eq!(
            st, SPIR_NOT_SUPPORTED,
            "get_uhat_full on DLR, stat {statistics}"
        );
        assert!(uhat_full_dlr.is_null());

        // Non-DLR (IR) basis: dlr_get_npoles and dlr_get_poles are not supported
        let mut npoles = -77;
        assert_eq!(
            unsafe { spir_dlr_get_npoles(ir, &mut npoles) },
            SPIR_NOT_SUPPORTED,
            "dlr_get_npoles on IR, stat {statistics}"
        );
        assert_eq!(npoles, -77);

        let mut poles = [-99.0; 4];
        assert_eq!(
            unsafe { spir_dlr_get_poles(ir, poles.as_mut_ptr()) },
            SPIR_NOT_SUPPORTED,
            "dlr_get_poles on IR, stat {statistics}"
        );
        assert_eq!(poles, [-99.0; 4]);

        // Non-DLR (IR) basis: the four IR <-> DLR conversions are not supported
        let mut ir_size = 0;
        assert_eq!(
            unsafe { spir_basis_get_size(ir, &mut ir_size) },
            SPIR_COMPUTATION_SUCCESS
        );
        let dims = [ir_size];
        let in_d = vec![1.0_f64; ir_size as usize];
        let mut out_d = vec![-42.0_f64; ir_size as usize];
        let in_z = vec![Complex64::new(1.0, 2.0); ir_size as usize];
        let mut out_z = vec![Complex64::new(-42.0, 7.0); ir_size as usize];

        assert_eq!(
            unsafe {
                spir_ir2dlr_dd(
                    ir,
                    ptr::null(),
                    SPIR_ORDER_COLUMN_MAJOR,
                    1,
                    dims.as_ptr(),
                    0,
                    in_d.as_ptr(),
                    out_d.as_mut_ptr(),
                )
            },
            SPIR_NOT_SUPPORTED,
            "ir2dlr_dd on IR, stat {statistics}"
        );
        assert!(out_d.iter().all(|&x| x == -42.0));

        assert_eq!(
            unsafe {
                spir_ir2dlr_zz(
                    ir,
                    ptr::null(),
                    SPIR_ORDER_COLUMN_MAJOR,
                    1,
                    dims.as_ptr(),
                    0,
                    in_z.as_ptr(),
                    out_z.as_mut_ptr(),
                )
            },
            SPIR_NOT_SUPPORTED,
            "ir2dlr_zz on IR, stat {statistics}"
        );
        assert!(out_z.iter().all(|&x| x == Complex64::new(-42.0, 7.0)));

        assert_eq!(
            unsafe {
                spir_dlr2ir_dd(
                    ir,
                    ptr::null(),
                    SPIR_ORDER_COLUMN_MAJOR,
                    1,
                    dims.as_ptr(),
                    0,
                    in_d.as_ptr(),
                    out_d.as_mut_ptr(),
                )
            },
            SPIR_NOT_SUPPORTED,
            "dlr2ir_dd on IR, stat {statistics}"
        );
        assert!(out_d.iter().all(|&x| x == -42.0));

        assert_eq!(
            unsafe {
                spir_dlr2ir_zz(
                    ir,
                    ptr::null(),
                    SPIR_ORDER_COLUMN_MAJOR,
                    1,
                    dims.as_ptr(),
                    0,
                    in_z.as_ptr(),
                    out_z.as_mut_ptr(),
                )
            },
            SPIR_NOT_SUPPORTED,
            "dlr2ir_zz on IR, stat {statistics}"
        );
        assert!(out_z.iter().all(|&x| x == Complex64::new(-42.0, 7.0)));

        unsafe { spir_basis_release(dlr) };
        unsafe { spir_basis_release(ir) };
    }
    unsafe { spir_kernel_release(kernel) };
}
