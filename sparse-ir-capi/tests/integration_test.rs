//! Integration tests for sparseir-capi
//!
//! Port of libsparseir's cinterface_integration.cxx
//! Tests the complete workflow: IR basis → sampling → DLR

use num_complex::Complex64;
use rstest::rstest;
use sparse_ir::DlrFromIr;
use sparse_ir::matrix::Mat;
use sparse_ir::tsvd::compute_svd_dtensor;
use sparse_ir::{CustomNumeric, Df64};
use sparse_ir_capi::{
    SPIR_COMPUTATION_SUCCESS, SPIR_INPUT_DIMENSION_MISMATCH, SPIR_INTERNAL_ERROR,
    SPIR_INVALID_ARGUMENT, SPIR_INVALID_DIMENSION, SPIR_ORDER_COLUMN_MAJOR, SPIR_ORDER_ROW_MAJOR,
    SPIR_STATISTICS_BOSONIC, SPIR_STATISTICS_FERMIONIC, StatusCode, spir_basis,
    spir_basis_get_default_matsus, spir_basis_get_default_matsus_ext, spir_basis_get_default_taus,
    spir_basis_get_n_default_matsus, spir_basis_get_n_default_matsus_ext,
    spir_basis_get_n_default_taus, spir_basis_get_size, spir_basis_get_svals, spir_basis_get_u,
    spir_basis_get_uhat, spir_basis_new, spir_basis_release, spir_dlr_get_npoles,
    spir_dlr_get_poles, spir_dlr_new, spir_dlr_new_with_poles, spir_dlr2ir_dd, spir_dlr2ir_zz,
    spir_funcs_batch_eval, spir_funcs_batch_eval_matsu, spir_funcs_eval, spir_funcs_eval_matsu,
    spir_funcs_get_size, spir_funcs_get_slice, spir_funcs_release, spir_ir2dlr_dd, spir_ir2dlr_zz,
    spir_kernel, spir_kernel_release, spir_logistic_kernel_new, spir_matsu_sampling_new,
    spir_matsu_sampling_new_with_matrix, spir_reg_bose_kernel_new, spir_sampling,
    spir_sampling_eval_dd, spir_sampling_eval_dz, spir_sampling_eval_zz, spir_sampling_fit_dd,
    spir_sampling_fit_zd, spir_sampling_fit_zz, spir_sampling_get_cond_num, spir_sampling_release,
    spir_sve_result, spir_sve_result_get_size, spir_sve_result_get_svals, spir_sve_result_new,
    spir_sve_result_release, spir_tau_sampling_new,
};
use std::sync::{Arc, Barrier};
use std::thread;

// ============================================================================
// Helper Functions
// ============================================================================

/// Create a logistic kernel
fn create_logistic_kernel(lambda: f64) -> *mut spir_kernel {
    unsafe {
        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = spir_logistic_kernel_new(lambda, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());
        kernel
    }
}

/// Create an IR basis
fn create_ir_basis(
    statistics: i32,
    beta: f64,
    wmax: f64,
    epsilon: f64,
) -> (*mut spir_kernel, *mut spir_sve_result, *mut spir_basis) {
    unsafe {
        let kernel = create_logistic_kernel(beta * wmax);

        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = spir_sve_result_new(kernel, epsilon, 0, -1, -1, &mut sve_status);
        assert_eq!(sve_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve.is_null());

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = spir_basis_new(
            statistics,
            beta,
            wmax,
            epsilon,
            kernel,
            sve,
            -1,
            &mut basis_status,
        );
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());

        (kernel, sve, basis)
    }
}

/// Create a regularized-bose IR basis
fn create_regularized_bose_ir_basis(
    statistics: i32,
    beta: f64,
    wmax: f64,
    epsilon: f64,
) -> (*mut spir_kernel, *mut spir_sve_result, *mut spir_basis) {
    unsafe {
        let mut status = SPIR_INTERNAL_ERROR;
        let kernel = spir_reg_bose_kernel_new(beta * wmax, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!kernel.is_null());

        let mut sve_status = SPIR_INTERNAL_ERROR;
        let sve = spir_sve_result_new(kernel, epsilon, -1, -1, 0, &mut sve_status);
        assert_eq!(sve_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sve.is_null());

        let mut basis_status = SPIR_INTERNAL_ERROR;
        let basis = spir_basis_new(
            statistics,
            beta,
            wmax,
            epsilon,
            kernel,
            sve,
            -1,
            &mut basis_status,
        );
        assert_eq!(basis_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!basis.is_null());

        (kernel, sve, basis)
    }
}

/// Get basis size
fn get_basis_size(basis: *const spir_basis) -> i32 {
    unsafe {
        let mut size = 0;
        let status = spir_basis_get_size(basis, &mut size);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        size
    }
}

/// Get default tau sampling points
fn get_default_tau_points(basis: *const spir_basis) -> Vec<f64> {
    unsafe {
        let mut num_points = 0;
        let status = spir_basis_get_n_default_taus(basis, &mut num_points);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut points = vec![0.0; num_points as usize];
        let status = spir_basis_get_default_taus(basis, points.as_mut_ptr());
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        points
    }
}

/// Get default Matsubara sampling points
fn get_default_matsubara_points(basis: *const spir_basis, positive_only: bool) -> Vec<i64> {
    unsafe {
        let mut num_points = 0;
        let status = spir_basis_get_n_default_matsus(basis, positive_only, &mut num_points);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut points = vec![0; num_points as usize];
        let status = spir_basis_get_default_matsus(basis, positive_only, points.as_mut_ptr());
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        points
    }
}

// ============================================================================
// Tests
// ============================================================================

#[rstest]
#[case(1e-6)]
#[case(1e-9)]
fn test_integration_1d_fermionic(#[case] epsilon: f64) {
    let beta = 100.0;
    let wmax = 2.0;
    let tol = 10.0 * epsilon;

    unsafe {
        // Create IR basis (Fermionic)
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis);
        println!("IR basis size: {}", basis_size);

        // Get tau sampling points
        let tau_points = get_default_tau_points(basis);
        let num_tau = tau_points.len() as i32;
        println!("Tau sampling: {} points", num_tau);

        // Create tau sampling
        let mut status = SPIR_INTERNAL_ERROR;
        let tau_sampling = spir_tau_sampling_new(basis, num_tau, tau_points.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!tau_sampling.is_null());

        // Get Matsubara sampling points
        let matsu_points = get_default_matsubara_points(basis, false);
        let num_matsu = matsu_points.len() as i32;
        println!("Matsubara sampling: {} points", num_matsu);

        // Create Matsubara sampling
        let mut status = SPIR_INTERNAL_ERROR;
        let matsu_sampling =
            spir_matsu_sampling_new(basis, false, num_matsu, matsu_points.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!matsu_sampling.is_null());

        // Create test coefficients (simple case: all ones)
        let coeffs = vec![1.0; basis_size as usize];

        // Test tau sampling: evaluate
        let mut gtau = vec![0.0; num_tau as usize];
        let dims = [basis_size];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            gtau.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!("✓ Tau evaluate succeeded");

        // Test tau sampling: fit (roundtrip)
        let mut coeffs_fit = vec![0.0; basis_size as usize];
        let dims_tau = [num_tau];
        let status = spir_sampling_fit_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims_tau.as_ptr(),
            0,
            gtau.as_ptr(),
            coeffs_fit.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Check roundtrip error
        let max_error: f64 = coeffs
            .iter()
            .zip(&coeffs_fit)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0, f64::max);
        println!("✓ Tau fit roundtrip error: {:.2e}", max_error);
        assert!(max_error < tol);

        // Test Matsubara sampling: evaluate
        let mut giw = vec![Complex64::new(0.0, 0.0); num_matsu as usize];
        let status = spir_sampling_eval_dz(
            matsu_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            giw.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!("✓ Matsubara evaluate succeeded");

        // Test Matsubara sampling: fit (roundtrip)
        let mut coeffs_fit_matsu = vec![0.0; basis_size as usize];
        let dims_matsu = [num_matsu];
        let status = spir_sampling_fit_zd(
            matsu_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims_matsu.as_ptr(),
            0,
            giw.as_ptr(),
            coeffs_fit_matsu.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Check roundtrip error (real part only for fit_zd)
        let max_error_matsu: f64 = coeffs
            .iter()
            .zip(&coeffs_fit_matsu)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0, f64::max);
        println!("✓ Matsubara fit roundtrip error: {:.2e}", max_error_matsu);
        assert!(max_error_matsu < tol);

        // Cleanup
        spir_sampling_release(matsu_sampling);
        spir_sampling_release(tau_sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[rstest]
#[case(1e-6)]
#[case(1e-9)]
fn test_dlr_conversion_1d(#[case] epsilon: f64) {
    let beta = 100.0;
    let wmax = 2.0;
    let tol = 10.0 * epsilon;

    unsafe {
        // Create IR basis (Fermionic)
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis);

        // Create DLR
        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new(basis, &mut dlr_status);
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr.is_null());

        // Get number of poles
        let mut npoles = 0;
        let status = spir_dlr_get_npoles(dlr, &mut npoles);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!("DLR has {} poles (IR basis size: {})", npoles, basis_size);
        assert!(npoles >= basis_size);

        // Get poles
        let mut poles = vec![0.0; npoles as usize];
        let status = spir_dlr_get_poles(dlr, poles.as_mut_ptr());
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Generate random DLR coefficients
        let dlr_coeffs: Vec<f64> = (0..npoles)
            .map(|i| {
                let pole: f64 = poles[i as usize];
                (i as f64 * 0.1) * pole.abs().sqrt()
            })
            .collect();

        // Test DLR → IR conversion
        let mut ir_coeffs = vec![0.0; basis_size as usize];
        let dlr_dims = [npoles];
        let status = spir_dlr2ir_dd(
            dlr,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dlr_dims.as_ptr(),
            0,
            dlr_coeffs.as_ptr(),
            ir_coeffs.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!("✓ DLR → IR conversion succeeded");

        // Test IR → DLR conversion (roundtrip)
        let mut dlr_coeffs_reconst = vec![0.0; npoles as usize];
        let ir_dims = [basis_size];
        let status = spir_ir2dlr_dd(
            dlr,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            ir_dims.as_ptr(),
            0,
            ir_coeffs.as_ptr(),
            dlr_coeffs_reconst.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Check roundtrip error
        let max_error = dlr_coeffs
            .iter()
            .zip(&dlr_coeffs_reconst)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        println!("✓ DLR roundtrip error: {:.2e}", max_error);
        assert!(max_error < tol);

        // Test DLR funcs evaluation
        let mut u_status = SPIR_INTERNAL_ERROR;
        let dlr_u = spir_basis_get_u(dlr, &mut u_status);
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr_u.is_null());

        let mut uhat_status = SPIR_INTERNAL_ERROR;
        let dlr_uhat = spir_basis_get_uhat(dlr, &mut uhat_status);
        assert_eq!(uhat_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr_uhat.is_null());

        // Evaluate DLR u at tau=0.5
        let tau = 0.5;
        let mut u_values = vec![0.0; npoles as usize];
        let status = spir_funcs_eval(dlr_u, tau, u_values.as_mut_ptr());
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!(
            "✓ DLR u evaluation at τ={}: first value = {:.6e}",
            tau, u_values[0]
        );

        // Evaluate DLR uhat at n=1
        let n = 1i64;
        let mut uhat_values = vec![Complex64::new(0.0, 0.0); npoles as usize];
        let status = spir_funcs_eval_matsu(dlr_uhat, n, uhat_values.as_mut_ptr());
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!(
            "✓ DLR uhat evaluation at n={}: first value = {:.6e}",
            n,
            uhat_values[0].norm()
        );

        // Cleanup
        spir_funcs_release(dlr_uhat);
        spir_funcs_release(dlr_u);
        spir_basis_release(dlr);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[rstest]
#[case(1e-6)]
#[case(1e-9)]
fn test_dlr_sampling_integration(#[case] epsilon: f64) {
    let beta = 1000.0; // Match C++ test
    let wmax = 2.0;

    unsafe {
        // Create IR basis (Fermionic)
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis);

        // Get tau points
        let tau_points = get_default_tau_points(basis);
        let num_tau = tau_points.len() as i32;

        // Create DLR
        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new(basis, &mut dlr_status);
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        let mut npoles = 0;
        spir_dlr_get_npoles(dlr, &mut npoles);

        // Get poles
        let mut poles = vec![0.0; npoles as usize];
        spir_dlr_get_poles(dlr, poles.as_mut_ptr());

        // Get DLR u funcs
        let mut dlr_u_status = SPIR_INTERNAL_ERROR;
        let dlr_u = spir_basis_get_u(dlr, &mut dlr_u_status);
        assert_eq!(dlr_u_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr_u.is_null());

        // Get IR u funcs
        let mut ir_u_status = SPIR_INTERNAL_ERROR;
        let ir_u = spir_basis_get_u(basis, &mut ir_u_status);
        assert_eq!(ir_u_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!ir_u.is_null());

        // Create DLR coefficients
        let dlr_coeffs: Vec<f64> = (0..npoles).map(|i| (i as f64 + 1.0) * 0.1).collect();

        // DLR → IR
        let mut ir_coeffs = vec![0.0; basis_size as usize];
        let dlr_dims = [npoles];
        let status = spir_dlr2ir_dd(
            dlr,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dlr_dims.as_ptr(),
            0,
            dlr_coeffs.as_ptr(),
            ir_coeffs.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Evaluate DLR coeffs using DLR u funcs
        let mut gtau_from_dlr = vec![0.0; num_tau as usize];
        for (i, &tau) in tau_points.iter().enumerate() {
            let mut u_values = vec![0.0; npoles as usize];
            let status = spir_funcs_eval(dlr_u, tau, u_values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

            // g(tau) = sum_l coeffs[l] * u[l](tau)
            gtau_from_dlr[i] = dlr_coeffs.iter().zip(&u_values).map(|(c, u)| c * u).sum();
        }

        // Evaluate IR coeffs using IR u funcs
        let mut gtau_from_ir = vec![0.0; num_tau as usize];
        for (i, &tau) in tau_points.iter().enumerate() {
            let mut u_values = vec![0.0; basis_size as usize];
            let status = spir_funcs_eval(ir_u, tau, u_values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

            gtau_from_ir[i] = ir_coeffs.iter().zip(&u_values).map(|(c, u)| c * u).sum();
        }

        // Compare results (DLR and IR should give same Green's function)
        let max_diff: f64 = gtau_from_dlr
            .iter()
            .zip(&gtau_from_ir)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0, f64::max);
        println!(
            "✓ Max difference between DLR and IR evaluation: {:.2e}",
            max_diff
        );
        assert!(max_diff < 1e-4, "DLR and IR should give similar results");

        // Cleanup
        spir_funcs_release(ir_u);
        spir_funcs_release(dlr_u);
        spir_basis_release(dlr);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_fermionic_dlr_tau_sampling_matches_dlr_funcs() {
    let beta = 1000.0;
    let wmax = 2.0;
    let epsilon = 1e-8;

    unsafe {
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let tau_points = get_default_tau_points(basis);
        let num_tau = tau_points.len() as i32;

        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new(basis, &mut dlr_status);
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        let mut npoles = 0;
        spir_dlr_get_npoles(dlr, &mut npoles);
        assert!(npoles > 0);

        let mut sampling_status = SPIR_INTERNAL_ERROR;
        let tau_sampling =
            spir_tau_sampling_new(dlr, num_tau, tau_points.as_ptr(), &mut sampling_status);
        assert_eq!(sampling_status, SPIR_COMPUTATION_SUCCESS);

        let mut u_status = SPIR_INTERNAL_ERROR;
        let dlr_u = spir_basis_get_u(dlr, &mut u_status);
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr_u.is_null());

        let coeffs: Vec<f64> = (0..npoles).map(|i| (i as f64 + 1.0) * 0.1).collect();

        let mut gtau_from_funcs = vec![0.0; num_tau as usize];
        for (i, &tau) in tau_points.iter().enumerate() {
            let mut u_values = vec![0.0; npoles as usize];
            let status = spir_funcs_eval(dlr_u, tau, u_values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            gtau_from_funcs[i] = coeffs.iter().zip(&u_values).map(|(c, u)| c * u).sum();
        }

        let mut gtau_from_sampling = vec![0.0; num_tau as usize];
        let dims = [npoles];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            gtau_from_sampling.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let max_diff = gtau_from_funcs
            .iter()
            .zip(&gtau_from_sampling)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-8,
            "Fermionic DLR tau funcs and tau sampling should match, max diff = {:.3e}",
            max_diff
        );

        spir_funcs_release(dlr_u);
        spir_sampling_release(tau_sampling);
        spir_basis_release(dlr);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_bosonic_dlr_tau_sampling_matches_dlr_funcs() {
    let beta = 100.0;
    let wmax = 2.0;
    let epsilon = 1e-7;

    unsafe {
        let (kernel, sve, basis) = create_regularized_bose_ir_basis(0, beta, wmax, epsilon);
        let tau_points = get_default_tau_points(basis);
        let num_tau = tau_points.len() as i32;

        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new(basis, &mut dlr_status);
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        let mut npoles = 0;
        spir_dlr_get_npoles(dlr, &mut npoles);
        assert!(npoles > 0);

        let mut sampling_status = SPIR_INTERNAL_ERROR;
        let tau_sampling =
            spir_tau_sampling_new(dlr, num_tau, tau_points.as_ptr(), &mut sampling_status);
        assert_eq!(sampling_status, SPIR_COMPUTATION_SUCCESS);

        let mut u_status = SPIR_INTERNAL_ERROR;
        let dlr_u = spir_basis_get_u(dlr, &mut u_status);
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr_u.is_null());

        let coeffs: Vec<f64> = (0..npoles).map(|i| (i as f64 + 1.0) * 0.1).collect();

        let mut gtau_from_funcs = vec![0.0; num_tau as usize];
        for (i, &tau) in tau_points.iter().enumerate() {
            let mut u_values = vec![0.0; npoles as usize];
            let status = spir_funcs_eval(dlr_u, tau, u_values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            gtau_from_funcs[i] = coeffs.iter().zip(&u_values).map(|(c, u)| c * u).sum();
        }

        let mut gtau_from_sampling = vec![0.0; num_tau as usize];
        let dims = [npoles];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            gtau_from_sampling.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let max_diff = gtau_from_funcs
            .iter()
            .zip(&gtau_from_sampling)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-8,
            "DLR tau funcs and tau sampling should match, max diff = {:.3e}",
            max_diff
        );

        spir_funcs_release(dlr_u);
        spir_sampling_release(tau_sampling);
        spir_basis_release(dlr);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_bosonic_logistic_dlr_tau_sampling_matches_dlr_funcs() {
    let beta = 1000.0;
    let wmax = 2.0;
    let epsilon = 1e-8;

    unsafe {
        let (kernel, sve, basis) = create_ir_basis(0, beta, wmax, epsilon);
        let tau_points = get_default_tau_points(basis);
        let num_tau = tau_points.len() as i32;

        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new(basis, &mut dlr_status);
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        let mut npoles = 0;
        spir_dlr_get_npoles(dlr, &mut npoles);
        assert!(npoles > 0);

        let mut sampling_status = SPIR_INTERNAL_ERROR;
        let tau_sampling =
            spir_tau_sampling_new(dlr, num_tau, tau_points.as_ptr(), &mut sampling_status);
        assert_eq!(sampling_status, SPIR_COMPUTATION_SUCCESS);

        let mut u_status = SPIR_INTERNAL_ERROR;
        let dlr_u = spir_basis_get_u(dlr, &mut u_status);
        assert_eq!(u_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr_u.is_null());

        let coeffs: Vec<f64> = (0..npoles).map(|i| (i as f64 + 1.0) * 0.1).collect();

        let mut gtau_from_funcs = vec![0.0; num_tau as usize];
        for (i, &tau) in tau_points.iter().enumerate() {
            let mut u_values = vec![0.0; npoles as usize];
            let status = spir_funcs_eval(dlr_u, tau, u_values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            assert!(
                u_values.iter().all(|value| value.is_finite()),
                "DLR tau funcs must stay finite at tau = {}",
                tau
            );
            gtau_from_funcs[i] = coeffs.iter().zip(&u_values).map(|(c, u)| c * u).sum();
            assert!(
                gtau_from_funcs[i].is_finite(),
                "DLR tau funcs produced non-finite sampled value at tau = {}",
                tau
            );
        }

        let mut gtau_from_sampling = vec![0.0; num_tau as usize];
        let dims = [npoles];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            gtau_from_sampling.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(
            gtau_from_sampling.iter().all(|value| value.is_finite()),
            "DLR tau sampling must stay finite for logistic bosons"
        );

        let max_diff = gtau_from_funcs
            .iter()
            .zip(&gtau_from_sampling)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-8,
            "Logistic bosonic DLR tau funcs and tau sampling should match, max diff = {:.3e}",
            max_diff
        );

        spir_funcs_release(dlr_u);
        spir_sampling_release(tau_sampling);
        spir_basis_release(dlr);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_bosonic_dlr_matsubara_sampling_matches_dlr_funcs() {
    let beta = 100.0;
    let wmax = 2.0;
    let epsilon = 1e-7;

    unsafe {
        let (kernel, sve, basis) = create_regularized_bose_ir_basis(0, beta, wmax, epsilon);
        let matsu_points = get_default_matsubara_points(basis, false);
        let num_matsu = matsu_points.len() as i32;

        let mut dlr_status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new(basis, &mut dlr_status);
        assert_eq!(dlr_status, SPIR_COMPUTATION_SUCCESS);

        let mut npoles = 0;
        spir_dlr_get_npoles(dlr, &mut npoles);
        assert!(npoles > 0);

        let mut sampling_status = SPIR_INTERNAL_ERROR;
        let matsu_sampling = spir_matsu_sampling_new(
            dlr,
            false,
            num_matsu,
            matsu_points.as_ptr(),
            &mut sampling_status,
        );
        assert_eq!(sampling_status, SPIR_COMPUTATION_SUCCESS);

        let mut uhat_status = SPIR_INTERNAL_ERROR;
        let dlr_uhat = spir_basis_get_uhat(dlr, &mut uhat_status);
        assert_eq!(uhat_status, SPIR_COMPUTATION_SUCCESS);
        assert!(!dlr_uhat.is_null());

        let coeffs: Vec<f64> = (0..npoles).map(|i| (i as f64 + 1.0) * 0.1).collect();

        let mut giw_from_funcs = vec![Complex64::new(0.0, 0.0); num_matsu as usize];
        for (i, &n) in matsu_points.iter().enumerate() {
            let mut uhat_values = vec![Complex64::new(0.0, 0.0); npoles as usize];
            let status = spir_funcs_eval_matsu(dlr_uhat, n, uhat_values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            giw_from_funcs[i] = coeffs.iter().zip(&uhat_values).map(|(c, u)| *c * *u).sum();
        }

        let mut giw_from_sampling = vec![Complex64::new(0.0, 0.0); num_matsu as usize];
        let dims = [npoles];
        let status = spir_sampling_eval_dz(
            matsu_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            giw_from_sampling.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let max_diff = giw_from_funcs
            .iter()
            .zip(&giw_from_sampling)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-8,
            "DLR Matsubara funcs and Matsubara sampling should match, max diff = {:.3e}",
            max_diff
        );

        spir_funcs_release(dlr_uhat);
        spir_sampling_release(matsu_sampling);
        spir_basis_release(dlr);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_regularized_bose_svals_and_dlr_funcs_match_physical_kernel() {
    // RegularizedBoseKernel is K^B(τ, ω) = ω e^{-τω}/(1 - e^{-βω}) in physical
    // units (irbasis paper, Chikano et al., CPC 240, 181 (2019),
    // arXiv:1807.05237, Eq. (3)), so S_l = sqrt(β wmax³/2) s_l (Eq. (25)), the
    // DLR τ functions are -K^B(τ, ω_p) and the Matsubara functions are
    // ω_p/(iν - ω_p) (Eq. (16)); the ω_p = 0 limits are -1/β and -δ_{n,0}.
    // wmax ≠ 1 exposes any extra power of wmax.
    let beta = 10.0;
    let wmax = 2.0;
    let epsilon = 1e-10;
    let poles = [-1.5, 0.0, 1.8];
    let k_b = |tau: f64, w: f64| -> f64 {
        if w == 0.0 {
            1.0 / beta
        } else {
            w * (-tau * w).exp() / (1.0 - (-beta * w).exp())
        }
    };

    unsafe {
        let (kernel, sve, basis) = create_regularized_bose_ir_basis(0, beta, wmax, epsilon);

        let size = get_basis_size(basis) as usize;
        let mut basis_svals = vec![0.0; size];
        let status = spir_basis_get_svals(basis, basis_svals.as_mut_ptr());
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut n_sve = 0;
        let status = spir_sve_result_get_size(sve, &mut n_sve);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut sve_svals = vec![0.0; n_sve as usize];
        let status = spir_sve_result_get_svals(sve, sve_svals.as_mut_ptr());
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let scale = (beta * wmax.powi(3) / 2.0).sqrt();
        for l in 0..size {
            let expected = scale * sve_svals[l];
            assert!(
                (basis_svals[l] - expected).abs() <= 1e-14 * expected,
                "l={l}: S_l = {}, sqrt(beta wmax^3/2) s_l = {expected}",
                basis_svals[l]
            );
        }

        let mut status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new_with_poles(basis, poles.len() as i32, poles.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut status = SPIR_INTERNAL_ERROR;
        let dlr_u = spir_basis_get_u(dlr, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut status = SPIR_INTERNAL_ERROR;
        let dlr_uhat = spir_basis_get_uhat(dlr, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        for &tau in &[0.25, 3.7, 8.9] {
            let mut values = vec![0.0; poles.len()];
            let status = spir_funcs_eval(dlr_u, tau, values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            for (p, &pole) in poles.iter().enumerate() {
                let exact = -k_b(tau, pole);
                assert!(
                    (values[p] - exact).abs() <= 1e-13 * exact.abs().max(1.0),
                    "tau={tau}, pole={pole}: u_p = {}, -K^B = {exact}",
                    values[p]
                );
            }
        }

        for n in [0_i64, 2, -6] {
            let mut values = vec![Complex64::new(0.0, 0.0); poles.len()];
            let status = spir_funcs_eval_matsu(dlr_uhat, n, values.as_mut_ptr());
            assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
            let iv = Complex64::new(0.0, n as f64 * std::f64::consts::PI / beta);
            for (p, &pole) in poles.iter().enumerate() {
                let exact = if pole == 0.0 {
                    Complex64::new(if n == 0 { -1.0 } else { 0.0 }, 0.0)
                } else {
                    Complex64::new(pole, 0.0) / (iv - pole)
                };
                assert!(
                    (values[p] - exact).norm() <= 1e-13 * exact.norm().max(1.0),
                    "n={n}, pole={pole}: uhat_p = {}, pole/(iν - pole) = {exact}",
                    values[p]
                );
            }
        }

        spir_funcs_release(dlr_uhat);
        spir_funcs_release(dlr_u);
        spir_basis_release(dlr);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[rstest]
#[case(1e-6)]
#[case(1e-9)]
fn test_column_major_order(#[case] epsilon: f64) {
    let beta = 50.0;
    let wmax = 2.0;

    unsafe {
        // Create IR basis (Fermionic)
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis);

        // Get tau sampling points
        let tau_points = get_default_tau_points(basis);
        let num_tau = tau_points.len() as i32;

        // Create tau sampling
        let mut status = SPIR_INTERNAL_ERROR;
        let tau_sampling = spir_tau_sampling_new(basis, num_tau, tau_points.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Test coefficients
        let coeffs: Vec<f64> = (0..basis_size).map(|i| (i as f64 + 1.0) * 0.1).collect();

        // Evaluate with row-major
        let mut gtau_row = vec![0.0; num_tau as usize];
        let dims = [basis_size];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            gtau_row.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Evaluate with column-major
        let mut gtau_col = vec![0.0; num_tau as usize];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_COLUMN_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            gtau_col.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Results should be identical for 1D
        let max_diff: f64 = gtau_row
            .iter()
            .zip(&gtau_col)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0, f64::max);
        println!("✓ Row vs Column-major difference (1D): {:.2e}", max_diff);
        assert!(max_diff < 1e-14);

        // Cleanup
        spir_sampling_release(tau_sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[rstest]
#[case(1e-6)]
#[case(1e-9)]
fn test_2d_tensor_operations(#[case] epsilon: f64) {
    let beta = 50.0;
    let wmax = 2.0;

    unsafe {
        // Create IR basis (Fermionic)
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis) as usize;

        // Get tau sampling points
        let tau_points = get_default_tau_points(basis);
        let num_tau = tau_points.len();

        // Create tau sampling
        let mut status = SPIR_INTERNAL_ERROR;
        let tau_sampling =
            spir_tau_sampling_new(basis, num_tau as i32, tau_points.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Test 2D array (batch_size=3, target_dim=0)
        let batch_size = 3;
        let total_size = basis_size * batch_size;

        // Create 2D coefficients: [basis_size, batch_size]
        let coeffs_2d: Vec<f64> = (0..total_size).map(|i| (i as f64 + 1.0) * 0.1).collect();

        // Evaluate with row-major (dims = [basis_size, batch_size], target_dim=0)
        let mut gtau_2d = vec![0.0; num_tau * batch_size];
        let dims = [basis_size as i32, batch_size as i32];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            2,
            dims.as_ptr(),
            0,
            coeffs_2d.as_ptr(),
            gtau_2d.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!("✓ 2D evaluation succeeded (row-major)");

        // Fit back
        let mut coeffs_fit_2d = vec![0.0; total_size];
        let dims_tau = [num_tau as i32, batch_size as i32];
        let status = spir_sampling_fit_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            2,
            dims_tau.as_ptr(),
            0,
            gtau_2d.as_ptr(),
            coeffs_fit_2d.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Check roundtrip
        let max_error = coeffs_2d
            .iter()
            .zip(&coeffs_fit_2d)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        println!("✓ 2D roundtrip error: {:.2e}", max_error);
        assert!(max_error < 1e-10);

        // Test with target_dim=1
        let dims_swapped = [batch_size as i32, basis_size as i32];

        // Need to transpose input data for target_dim=1
        let mut coeffs_2d_transposed = vec![0.0; total_size];
        for i in 0..basis_size {
            for j in 0..batch_size {
                coeffs_2d_transposed[j * basis_size + i] = coeffs_2d[i * batch_size + j];
            }
        }

        let mut gtau_2d_t1 = vec![0.0; num_tau * batch_size];
        let status = spir_sampling_eval_dd(
            tau_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            2,
            dims_swapped.as_ptr(),
            1,
            coeffs_2d_transposed.as_ptr(),
            gtau_2d_t1.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!("✓ 2D evaluation with target_dim=1 succeeded");

        // Cleanup
        spir_sampling_release(tau_sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[rstest]
#[case(1e-6)]
#[case(1e-9)]
fn test_complex_coefficients(#[case] epsilon: f64) {
    let beta = 50.0;
    let wmax = 2.0;

    unsafe {
        // Create IR basis (Fermionic)
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis) as usize;

        // Get Matsubara points
        let matsu_points = get_default_matsubara_points(basis, false);
        let num_matsu = matsu_points.len();

        // Create Matsubara sampling
        let mut status = SPIR_INTERNAL_ERROR;
        let matsu_sampling = spir_matsu_sampling_new(
            basis,
            false,
            num_matsu as i32,
            matsu_points.as_ptr(),
            &mut status,
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Complex coefficients
        let coeffs: Vec<Complex64> = (0..basis_size)
            .map(|i| Complex64::new((i as f64 + 1.0) * 0.1, (i as f64 + 1.0) * 0.05))
            .collect();

        // Evaluate
        let mut giw = vec![Complex64::new(0.0, 0.0); num_matsu];
        let dims = [basis_size as i32];
        let status = spir_sampling_eval_zz(
            matsu_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            giw.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        println!("✓ Complex evaluation succeeded");

        // Fit
        let mut coeffs_fit = vec![Complex64::new(0.0, 0.0); basis_size];
        let dims_matsu = [num_matsu as i32];
        let status = spir_sampling_fit_zz(
            matsu_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims_matsu.as_ptr(),
            0,
            giw.as_ptr(),
            coeffs_fit.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        // Check roundtrip
        let max_error = coeffs
            .iter()
            .zip(&coeffs_fit)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        println!("✓ Complex roundtrip error: {:.2e}", max_error);
        assert!(max_error < 1e-10);

        // Cleanup
        spir_sampling_release(matsu_sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_concurrent_matsubara_fit_zz_is_thread_safe() {
    let beta = 0.7;
    let wmax = 8.0;
    let epsilon = 1e-2;

    unsafe {
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis) as usize;
        let matsu_points = get_default_matsubara_points(basis, false);
        let num_matsu = matsu_points.len();

        let mut status = SPIR_INTERNAL_ERROR;
        let matsu_sampling = spir_matsu_sampling_new(
            basis,
            false,
            num_matsu as i32,
            matsu_points.as_ptr(),
            &mut status,
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!matsu_sampling.is_null());

        let coeffs: Vec<Complex64> = (0..basis_size)
            .map(|i| Complex64::new((i as f64 + 1.0) * 0.1, (i as f64 + 1.0) * 0.05))
            .collect();

        let mut giw = vec![Complex64::new(0.0, 0.0); num_matsu];
        let dims = [basis_size as i32];
        let status = spir_sampling_eval_zz(
            matsu_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            giw.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let barrier = Arc::new(Barrier::new(8));
        let sampling_addr = matsu_sampling as usize;
        let giw = Arc::new(giw);

        thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let barrier = Arc::clone(&barrier);
                let giw = Arc::clone(&giw);
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..20 {
                        let mut coeffs_fit = vec![Complex64::new(0.0, 0.0); basis_size];
                        let dims_matsu = [num_matsu as i32];
                        let status = unsafe {
                            spir_sampling_fit_zz(
                                sampling_addr as *const _,
                                std::ptr::null(),
                                SPIR_ORDER_ROW_MAJOR,
                                1,
                                dims_matsu.as_ptr(),
                                0,
                                giw.as_ptr(),
                                coeffs_fit.as_mut_ptr(),
                            )
                        };
                        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                    }
                }));
            }

            for handle in handles {
                handle.join().unwrap();
            }
        });

        spir_sampling_release(matsu_sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_concurrent_matsubara_fit_zd_positive_only_is_thread_safe() {
    let beta = 0.7;
    let wmax = 8.0;
    let epsilon = 1e-2;

    unsafe {
        let (kernel, sve, basis) = create_ir_basis(1, beta, wmax, epsilon);
        let basis_size = get_basis_size(basis) as usize;
        let matsu_points = get_default_matsubara_points(basis, true);
        let num_matsu = matsu_points.len();

        let mut status = SPIR_INTERNAL_ERROR;
        let matsu_sampling = spir_matsu_sampling_new(
            basis,
            true,
            num_matsu as i32,
            matsu_points.as_ptr(),
            &mut status,
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!matsu_sampling.is_null());

        let coeffs: Vec<f64> = (0..basis_size).map(|i| (i as f64 + 1.0) * 0.25).collect();

        let mut giw = vec![Complex64::new(0.0, 0.0); num_matsu];
        let dims = [basis_size as i32];
        let status = spir_sampling_eval_dz(
            matsu_sampling,
            std::ptr::null(),
            SPIR_ORDER_ROW_MAJOR,
            1,
            dims.as_ptr(),
            0,
            coeffs.as_ptr(),
            giw.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let barrier = Arc::new(Barrier::new(8));
        let sampling_addr = matsu_sampling as usize;
        let giw = Arc::new(giw);

        thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let barrier = Arc::clone(&barrier);
                let giw = Arc::clone(&giw);
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..20 {
                        let mut coeffs_fit = vec![0.0; basis_size];
                        let dims_matsu = [num_matsu as i32];
                        let status = unsafe {
                            spir_sampling_fit_zd(
                                sampling_addr as *const _,
                                std::ptr::null(),
                                SPIR_ORDER_ROW_MAJOR,
                                1,
                                dims_matsu.as_ptr(),
                                0,
                                giw.as_ptr(),
                                coeffs_fit.as_mut_ptr(),
                            )
                        };
                        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                    }
                }));
            }

            for handle in handles {
                handle.join().unwrap();
            }
        });

        spir_sampling_release(matsu_sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

// ============================================================================
// spir_sampling_get_cond_num (SpM-lab/sparse-ir-rs#270)
// ============================================================================
//
// The reported condition number must be that of the matrix the fit functions
// solve the least-squares problem with:
// - tau sampling: the real n x L matrix A[i, l] = u_l(tau_i);
// - full-set Matsubara sampling: the complex n x L matrix A[i, l] = uhat_l(iv_i);
// - positive-only Matsubara sampling: the real 2n x L matrix [Re A; Im A] of the
//   real least-squares problem [Re A; Im A] x = [Re g; Im g].
//
// Oracle: A is rebuilt independently of the sampling object, from the basis
// functions (spir_basis_get_u / spir_basis_get_uhat) or from the matrix passed
// at construction, and its singular values are computed in double-double
// precision by the nalgebra-based `sparse_ir::tsvd::compute_svd_dtensor`, which
// shares no code with the faer SVD that the sampling fitters use.

/// sigma_max / sigma_min of a real row-major `rows x cols` matrix (oracle).
fn oracle_cond(rows: usize, cols: usize, a: &[f64]) -> f64 {
    assert_eq!(a.len(), rows * cols);
    let m = Mat::<Df64>::from_fn([rows, cols], |idx| Df64::from(a[idx[0] * cols + idx[1]]));
    let (_, s, _) = compute_svd_dtensor(&m).unwrap();
    // compute_svd_dtensor truncates below 2 eps_Df64 * sigma_max; it must not
    // have dropped a singular value, or s_min below would not be sigma_min.
    assert_eq!(
        s.len(),
        rows.min(cols),
        "oracle SVD dropped a singular value"
    );
    let (mut s_max, mut s_min) = (s[0], s[0]);
    for &x in &s[1..] {
        if x > s_max {
            s_max = x;
        }
        if x < s_min {
            s_min = x;
        }
    }
    (s_max / s_min).to_f64()
}

/// `[Re A; Im A]` (row-major, 2n x L) of a row-major complex n x L matrix `A`.
fn stack_re_im(a: &[Complex64]) -> Vec<f64> {
    a.iter()
        .map(|z| z.re)
        .chain(a.iter().map(|z| z.im))
        .collect()
}

/// Real embedding `[[Re A, -Im A], [Im A, Re A]]` (row-major, 2n x 2L) of a
/// row-major complex n x L matrix `A`. Its singular values are those of `A`,
/// each twice, so its condition number is that of `A`.
fn realify(n: usize, l: usize, a: &[Complex64]) -> Vec<f64> {
    assert_eq!(a.len(), n * l);
    let mut out = vec![0.0; 4 * n * l];
    for i in 0..n {
        for j in 0..l {
            let z = a[i * l + j];
            out[i * 2 * l + j] = z.re;
            out[i * 2 * l + l + j] = -z.im;
            out[(n + i) * 2 * l + j] = z.im;
            out[(n + i) * 2 * l + l + j] = z.re;
        }
    }
    out
}

/// `uhat_l(iv_n)` for every basis function at the reduced Matsubara indices
/// `ns`, row-major `ns.len() x L`, evaluated through the C API.
///
/// # Safety
/// `basis` must be a live basis handle.
unsafe fn eval_uhat_rows(basis: *const spir_basis, ns: &[i64]) -> Vec<Complex64> {
    unsafe {
        let mut status = SPIR_INTERNAL_ERROR;
        let uhat = spir_basis_get_uhat(basis, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!uhat.is_null());
        let mut n_funcs = 0;
        assert_eq!(
            spir_funcs_get_size(uhat, &mut n_funcs),
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(n_funcs, get_basis_size(basis));
        let mut out = vec![Complex64::new(0.0, 0.0); ns.len() * n_funcs as usize];
        let status = spir_funcs_batch_eval_matsu(
            uhat,
            SPIR_ORDER_ROW_MAJOR,
            ns.len() as i32,
            ns.as_ptr(),
            out.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        spir_funcs_release(uhat);
        out
    }
}

/// `u_l(tau)` for every basis function at `taus`, row-major `taus.len() x L`,
/// evaluated through the C API.
///
/// # Safety
/// `basis` must be a live basis handle.
unsafe fn eval_u_rows(basis: *const spir_basis, taus: &[f64]) -> Vec<f64> {
    unsafe {
        let mut status = SPIR_INTERNAL_ERROR;
        let u = spir_basis_get_u(basis, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!u.is_null());
        let mut n_funcs = 0;
        assert_eq!(
            spir_funcs_get_size(u, &mut n_funcs),
            SPIR_COMPUTATION_SUCCESS
        );
        assert_eq!(n_funcs, get_basis_size(basis));
        let mut out = vec![0.0; taus.len() * n_funcs as usize];
        let status = spir_funcs_batch_eval(
            u,
            SPIR_ORDER_ROW_MAJOR,
            taus.len() as i32,
            taus.as_ptr(),
            out.as_mut_ptr(),
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        spir_funcs_release(u);
        out
    }
}

fn new_matsu_sampling(
    basis: *const spir_basis,
    positive_only: bool,
    points: &[i64],
) -> *mut spir_sampling {
    let mut status = SPIR_INTERNAL_ERROR;
    let sampling = spir_matsu_sampling_new(
        basis,
        positive_only,
        points.len() as i32,
        points.as_ptr(),
        &mut status,
    );
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    assert!(!sampling.is_null());
    sampling
}

fn get_cond_num(sampling: *const spir_sampling) -> f64 {
    let mut cond = f64::NAN;
    let status = spir_sampling_get_cond_num(sampling, &mut cond);
    assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
    cond
}

/// Assert that a reported condition number equals the oracle.
///
/// Tolerance: a backward-stable SVD returns every singular value with an
/// absolute error O(eps_mach * sigma_max), so sigma_min, and with it
/// kappa = sigma_max / sigma_min, carries a relative error O(eps_mach * kappa).
/// The factor 100 covers the dimension-dependent constant of the f64 SVD
/// behind the reported value (the double-double oracle is exact at this
/// level); the 1e-12 floor covers kappa = O(1). The values #270 reports for
/// positive-only samplings differ from the correct ones by at least 1%
/// (4.79 vs 4.84 for the fermionic beta = 10 basis), far outside this bound.
fn assert_cond_close(label: &str, reported: f64, oracle: f64) {
    let rtol = (100.0 * f64::EPSILON * oracle).max(1e-12);
    let rel_err = (reported - oracle).abs() / oracle;
    println!("{label}: relative error {rel_err:.3e} (bound {rtol:.3e})");
    assert!(
        rel_err <= rtol,
        "{label}: spir_sampling_get_cond_num = {reported:.6e}, oracle = {oracle:.6e}, \
         relative error {rel_err:.3e} > {rtol:.3e}"
    );
}

/// Positive-only samplings must report the condition number of the stacked
/// real matrix `[Re A; Im A]` that the fit solves, not that of the complex
/// n x L matrix `A` (#270); full-set samplings keep reporting that of `A`.
#[rstest]
#[case::fermionic_beta10(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6)]
#[case::bosonic_beta10(SPIR_STATISTICS_BOSONIC, 10.0, 1.0, 1e-6)]
#[case::bosonic_beta1000(SPIR_STATISTICS_BOSONIC, 1000.0, 1.0, 1e-10)]
fn test_sampling_cond_num_matsubara_is_fit_matrix_cond(
    #[case] statistics: i32,
    #[case] beta: f64,
    #[case] wmax: f64,
    #[case] epsilon: f64,
) {
    unsafe {
        let (kernel, sve, basis) = create_ir_basis(statistics, beta, wmax, epsilon);
        let l = get_basis_size(basis) as usize;
        let label =
            format!("statistics={statistics}, beta={beta}, wmax={wmax}, eps={epsilon:e}, L={l}");

        let pos_points = get_default_matsubara_points(basis, true);
        let pos_sampling = new_matsu_sampling(basis, true, &pos_points);
        let pos_reported = get_cond_num(pos_sampling);
        let a_pos = eval_uhat_rows(basis, &pos_points);
        let n_pos = pos_points.len();
        let pos_oracle = oracle_cond(2 * n_pos, l, &stack_re_im(&a_pos));
        let pos_complex = oracle_cond(2 * n_pos, 2 * l, &realify(n_pos, l, &a_pos));

        let full_points = get_default_matsubara_points(basis, false);
        let full_sampling = new_matsu_sampling(basis, false, &full_points);
        let full_reported = get_cond_num(full_sampling);
        let n_full = full_points.len();
        let full_oracle = oracle_cond(
            2 * n_full,
            2 * l,
            &realify(n_full, l, &eval_uhat_rows(basis, &full_points)),
        );

        println!(
            "{label}: positive-only (n={n_pos}) reported {pos_reported:.6e}, \
             [Re A; Im A] {pos_oracle:.6e}, complex A {pos_complex:.6e}; \
             full-set (n={n_full}) reported {full_reported:.6e}, oracle {full_oracle:.6e}"
        );
        assert_cond_close(&format!("{label}, positive-only"), pos_reported, pos_oracle);
        assert_cond_close(&format!("{label}, full-set"), full_reported, full_oracle);

        spir_sampling_release(pos_sampling);
        spir_sampling_release(full_sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

/// Fourier transform of the bosonic `TauConst` augmentation,
/// `1/sqrt(beta)` on [0, beta], at the (even) reduced Matsubara index `n`:
/// `sqrt(beta)` at n = 0 and zero elsewhere.
fn tau_const_hat(beta: f64, n: i64) -> Complex64 {
    if n == 0 {
        Complex64::new(beta.sqrt(), 0.0)
    } else {
        Complex64::new(0.0, 0.0)
    }
}

/// Fourier transform of the bosonic `TauLinear` augmentation,
/// `sqrt(3/beta) (2 tau/beta - 1)` on [0, beta], at the (even) reduced
/// Matsubara index `n`: `2 sqrt(3/beta) / (i nu_n)` with `nu_n = pi n / beta`,
/// and zero at n = 0.
fn tau_linear_hat(beta: f64, n: i64) -> Complex64 {
    if n == 0 {
        Complex64::new(0.0, 0.0)
    } else {
        let nu = std::f64::consts::PI * n as f64 / beta;
        Complex64::new(0.0, -2.0 * (3.0 / beta).sqrt() / nu)
    }
}

/// Samplings created from a user-supplied matrix follow the same rule, for
/// both memory orders. The matrix is that of #270's ill-conditioned example:
/// a bosonic basis augmented with `TauConst` and `TauLinear` (columns
/// `[TauConst, TauLinear, uhat_0, ..., uhat_{L-1}]`), sampled at the default
/// Matsubara points of the underlying basis for L + 2 functions, of which the
/// positive-only sampling keeps n >= 0. The augmentations, column order and
/// point selection are convention-matched with Python sparse-ir
/// (`src/sparse_ir/augment.py`: `TauConst.hat`, `TauLinear.hat`,
/// `AugmentedBasis.default_matsubara_sampling_points`; SpM-lab/sparse-ir at
/// 2a42227), which the #270 report used to build this matrix.
#[test]
fn test_sampling_cond_num_custom_matrix_is_fit_matrix_cond() {
    let (beta, wmax, epsilon) = (10.0, 1.0, 1e-6);
    unsafe {
        let (kernel, sve, basis) = create_ir_basis(SPIR_STATISTICS_BOSONIC, beta, wmax, epsilon);
        let l = get_basis_size(basis) as usize;
        let l_aug = l + 2;

        let mut n_total = 0;
        let status =
            spir_basis_get_n_default_matsus_ext(basis, false, false, l_aug as i32, &mut n_total);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut full_points = vec![0i64; n_total as usize];
        let mut n_written = 0;
        let status = spir_basis_get_default_matsus_ext(
            basis,
            false,
            false,
            l_aug as i32,
            n_total,
            full_points.as_mut_ptr(),
            &mut n_written,
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert_eq!(n_written, n_total);
        full_points.sort_unstable();
        let pos_points: Vec<i64> = full_points.iter().copied().filter(|&n| n >= 0).collect();

        for (positive_only, points) in [(true, &pos_points), (false, &full_points)] {
            let n = points.len();
            let uhat = eval_uhat_rows(basis, points);
            let mut a_row = Vec::with_capacity(n * l_aug);
            for (i, &freq) in points.iter().enumerate() {
                a_row.push(tau_const_hat(beta, freq));
                a_row.push(tau_linear_hat(beta, freq));
                a_row.extend_from_slice(&uhat[i * l..(i + 1) * l]);
            }
            let mut a_col = vec![Complex64::new(0.0, 0.0); n * l_aug];
            for i in 0..n {
                for j in 0..l_aug {
                    a_col[j * n + i] = a_row[i * l_aug + j];
                }
            }
            let oracle = if positive_only {
                oracle_cond(2 * n, l_aug, &stack_re_im(&a_row))
            } else {
                oracle_cond(2 * n, 2 * l_aug, &realify(n, l_aug, &a_row))
            };

            for (order, matrix) in [
                (SPIR_ORDER_ROW_MAJOR, &a_row),
                (SPIR_ORDER_COLUMN_MAJOR, &a_col),
            ] {
                let mut status = SPIR_INTERNAL_ERROR;
                let sampling = spir_matsu_sampling_new_with_matrix(
                    order,
                    SPIR_STATISTICS_BOSONIC,
                    l_aug as i32,
                    positive_only,
                    n as i32,
                    points.as_ptr(),
                    matrix.as_ptr(),
                    &mut status,
                );
                assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                assert!(!sampling.is_null());
                let reported = get_cond_num(sampling);
                let label = format!(
                    "TauConst+TauLinear augmented bosonic basis (L+2={l_aug}), \
                     positive_only={positive_only} (n={n}), order={order}"
                );
                println!("{label}: reported {reported:.6e}, oracle {oracle:.6e}");
                assert_cond_close(&label, reported, oracle);
                spir_sampling_release(sampling);
            }
        }

        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

/// Tau samplings report the condition number of their real n x L matrix.
#[rstest]
#[case::fermionic(SPIR_STATISTICS_FERMIONIC)]
#[case::bosonic(SPIR_STATISTICS_BOSONIC)]
fn test_sampling_cond_num_tau_is_sampling_matrix_cond(#[case] statistics: i32) {
    let (beta, wmax, epsilon) = (10.0, 1.0, 1e-6);
    unsafe {
        let (kernel, sve, basis) = create_ir_basis(statistics, beta, wmax, epsilon);
        let l = get_basis_size(basis) as usize;
        let taus = get_default_tau_points(basis);
        let mut status = SPIR_INTERNAL_ERROR;
        let sampling = spir_tau_sampling_new(basis, taus.len() as i32, taus.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        assert!(!sampling.is_null());

        let reported = get_cond_num(sampling);
        let oracle = oracle_cond(taus.len(), l, &eval_u_rows(basis, &taus));
        let label = format!(
            "tau sampling, statistics={statistics}, L={l}, n={}",
            taus.len()
        );
        println!("{label}: reported {reported:.6e}, oracle {oracle:.6e}");
        assert_cond_close(&label, reported, oracle);

        spir_sampling_release(sampling);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

#[test]
fn test_sampling_cond_num_rejects_null_arguments() {
    let (kernel, sve, basis) = create_ir_basis(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6);
    let points = get_default_matsubara_points(basis, true);
    let sampling = new_matsu_sampling(basis, true, &points);

    let mut cond = -1.0;
    let status = spir_sampling_get_cond_num(std::ptr::null(), &mut cond);
    assert_eq!(status, SPIR_INVALID_ARGUMENT);
    assert_eq!(cond, -1.0, "cond_num must be left untouched on failure");
    let status = spir_sampling_get_cond_num(sampling, std::ptr::null_mut());
    assert_eq!(status, SPIR_INVALID_ARGUMENT);

    spir_sampling_release(sampling);
    spir_basis_release(basis);
    spir_sve_result_release(sve);
    spir_kernel_release(kernel);
}

// Validation of `input_dims` (SpM-lab/sparse-ir-rs#245)
// ============================================================================

/// Written to output buffers before each call and checked afterwards.
const OUT_SENTINEL: f64 = -12345.0;

/// Output elements past a valid result; they must never be written.
const OUT_SLACK: usize = 64;

/// Malformed `(input_dims, target_dim, order)` triples for an entry point whose
/// target axis must hold `n_in` elements. Each must be rejected with
/// `SPIR_INVALID_DIMENSION` before `input` is read or `out` is written. Before
/// the fix these crashed the process (SIGSEGV, or an allocation-failure abort)
/// or returned `SPIR_INTERNAL_ERROR` / `SPIR_INPUT_DIMENSION_MISMATCH`.
fn malformed_input_dims(n_in: i32) -> Vec<(Vec<i32>, i32, i32)> {
    let rm = SPIR_ORDER_ROW_MAJOR;
    let cm = SPIR_ORDER_COLUMN_MAJOR;
    vec![
        // Negative extent on a non-target axis, in both memory orders.
        (vec![n_in, -1], 0, rm),
        (vec![n_in, -1], 0, cm),
        (vec![3, n_in, -2], 1, rm),
        (vec![n_in, i32::MIN], 0, rm),
        // Negative extent on the target axis.
        (vec![-1, 2], 0, rm),
        (vec![2, -1], 1, cm),
        // Zero-length axes, on non-target and target axes.
        (vec![n_in, 0], 0, rm),
        (vec![n_in, 0], 0, cm),
        (vec![0, n_in, 3], 1, rm),
        (vec![0, 2], 0, rm),
        // The element count overflows `usize`.
        (vec![n_in, i32::MAX, i32::MAX, i32::MAX], 0, rm),
        // The element count fits in `usize`, but the array would span more than
        // `isize::MAX` bytes.
        (vec![n_in, 1 << 30, (3 << 29) / n_in], 0, rm),
    ]
}

/// Check that an `input_dims` entry point rejects every malformed shape with
/// `SPIR_INVALID_DIMENSION` and leaves `out` untouched, returns
/// `SPIR_INPUT_DIMENSION_MISMATCH` for a well-formed shape with the wrong target
/// extent (when `check_mismatch`), and still accepts well-formed batched shapes
/// in both memory orders, writing exactly the result elements.
///
/// `call(input_dims, target_dim, order, out)` must pass an input buffer holding
/// at least `2 * n_in` elements; `out` holds `2 * n_out + OUT_SLACK` elements.
fn check_input_dims_validation<T: Copy + PartialEq + std::fmt::Debug>(
    name: &str,
    n_in: i32,
    n_out: i32,
    sentinel: T,
    check_mismatch: bool,
    call: impl Fn(&[i32], i32, i32, &mut [T]) -> i32,
) {
    let n_result = 2 * n_out as usize;
    let out_len = n_result + OUT_SLACK;

    for (dims, target_dim, order) in malformed_input_dims(n_in) {
        let mut out = vec![sentinel; out_len];
        let status = call(&dims, target_dim, order, &mut out);
        assert_eq!(
            status, SPIR_INVALID_DIMENSION,
            "{name}: input_dims={dims:?}, target_dim={target_dim}, order={order}"
        );
        assert!(
            out.iter().all(|&x| x == sentinel),
            "{name}: output written for rejected input_dims={dims:?}"
        );
    }

    if check_mismatch {
        let dims = vec![n_in + 1, 2];
        let mut out = vec![sentinel; out_len];
        let status = call(&dims, 0, SPIR_ORDER_ROW_MAJOR, &mut out);
        assert_eq!(
            status, SPIR_INPUT_DIMENSION_MISMATCH,
            "{name}: input_dims={dims:?}"
        );
        assert!(
            out.iter().all(|&x| x == sentinel),
            "{name}: output written for mismatched input_dims={dims:?}"
        );
    }

    for (dims, target_dim, order) in [
        (vec![n_in, 2], 0, SPIR_ORDER_ROW_MAJOR),
        (vec![2, n_in], 1, SPIR_ORDER_ROW_MAJOR),
        (vec![n_in, 2], 0, SPIR_ORDER_COLUMN_MAJOR),
        (vec![2, n_in], 1, SPIR_ORDER_COLUMN_MAJOR),
    ] {
        let mut out = vec![sentinel; out_len];
        let status = call(&dims, target_dim, order, &mut out);
        assert_eq!(
            status, SPIR_COMPUTATION_SUCCESS,
            "{name}: input_dims={dims:?}, target_dim={target_dim}, order={order}"
        );
        assert!(
            out[..n_result].iter().all(|&x| x != sentinel),
            "{name}: result not fully written for input_dims={dims:?}"
        );
        assert!(
            out[n_result..].iter().all(|&x| x == sentinel),
            "{name}: wrote past the result for input_dims={dims:?}"
        );
    }
}

/// A fermionic IR basis with default tau and Matsubara samplings and a DLR.
struct InputDimsFixture {
    kernel: *mut spir_kernel,
    sve: *mut spir_sve_result,
    basis: *mut spir_basis,
    tau: *mut spir_sampling,
    matsu: *mut spir_sampling,
    dlr: *mut spir_basis,
    basis_size: i32,
    n_tau: i32,
    n_matsu: i32,
    n_poles: i32,
}

impl InputDimsFixture {
    fn new() -> Self {
        let (kernel, sve, basis) = create_ir_basis(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6);
        let basis_size = get_basis_size(basis);

        let taus = get_default_tau_points(basis);
        let mut status = SPIR_INTERNAL_ERROR;
        let tau = spir_tau_sampling_new(basis, taus.len() as i32, taus.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let matsus = get_default_matsubara_points(basis, false);
        let mut status = SPIR_INTERNAL_ERROR;
        let matsu = spir_matsu_sampling_new(
            basis,
            false,
            matsus.len() as i32,
            matsus.as_ptr(),
            &mut status,
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let mut status = SPIR_INTERNAL_ERROR;
        let dlr = spir_dlr_new(basis, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut n_poles = 0;
        assert_eq!(
            spir_dlr_get_npoles(dlr, &mut n_poles),
            SPIR_COMPUTATION_SUCCESS
        );

        Self {
            kernel,
            sve,
            basis,
            tau,
            matsu,
            dlr,
            basis_size,
            n_tau: taus.len() as i32,
            n_matsu: matsus.len() as i32,
            n_poles,
        }
    }
}

impl Drop for InputDimsFixture {
    fn drop(&mut self) {
        spir_basis_release(self.dlr);
        spir_sampling_release(self.matsu);
        spir_sampling_release(self.tau);
        spir_basis_release(self.basis);
        spir_sve_result_release(self.sve);
        spir_kernel_release(self.kernel);
    }
}

fn complex_sentinel() -> Complex64 {
    Complex64::new(OUT_SENTINEL, OUT_SENTINEL)
}

#[test]
fn test_sampling_eval_dd_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![1.0; 2 * fx.basis_size as usize];
    check_input_dims_validation(
        "spir_sampling_eval_dd",
        fx.basis_size,
        fx.n_tau,
        OUT_SENTINEL,
        true,
        |dims, target_dim, order, out| {
            spir_sampling_eval_dd(
                fx.tau,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_sampling_eval_dz_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![1.0; 2 * fx.basis_size as usize];
    check_input_dims_validation(
        "spir_sampling_eval_dz",
        fx.basis_size,
        fx.n_matsu,
        complex_sentinel(),
        true,
        |dims, target_dim, order, out| {
            spir_sampling_eval_dz(
                fx.matsu,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_sampling_eval_zz_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![Complex64::new(1.0, 0.5); 2 * fx.basis_size as usize];
    check_input_dims_validation(
        "spir_sampling_eval_zz",
        fx.basis_size,
        fx.n_matsu,
        complex_sentinel(),
        true,
        |dims, target_dim, order, out| {
            spir_sampling_eval_zz(
                fx.matsu,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_sampling_fit_dd_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![1.0; 2 * fx.n_tau as usize];
    check_input_dims_validation(
        "spir_sampling_fit_dd",
        fx.n_tau,
        fx.basis_size,
        OUT_SENTINEL,
        true,
        |dims, target_dim, order, out| {
            spir_sampling_fit_dd(
                fx.tau,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_sampling_fit_zz_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![Complex64::new(1.0, 0.5); 2 * fx.n_matsu as usize];
    check_input_dims_validation(
        "spir_sampling_fit_zz",
        fx.n_matsu,
        fx.basis_size,
        complex_sentinel(),
        true,
        |dims, target_dim, order, out| {
            spir_sampling_fit_zz(
                fx.matsu,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_sampling_fit_zd_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![Complex64::new(1.0, 0.5); 2 * fx.n_matsu as usize];
    check_input_dims_validation(
        "spir_sampling_fit_zd",
        fx.n_matsu,
        fx.basis_size,
        OUT_SENTINEL,
        true,
        |dims, target_dim, order, out| {
            spir_sampling_fit_zd(
                fx.matsu,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_ir2dlr_dd_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![1.0; 2 * fx.basis_size as usize];
    check_input_dims_validation(
        "spir_ir2dlr_dd",
        fx.basis_size,
        fx.n_poles,
        OUT_SENTINEL,
        true,
        |dims, target_dim, order, out| {
            spir_ir2dlr_dd(
                fx.dlr,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_ir2dlr_zz_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![Complex64::new(1.0, 0.5); 2 * fx.basis_size as usize];
    check_input_dims_validation(
        "spir_ir2dlr_zz",
        fx.basis_size,
        fx.n_poles,
        complex_sentinel(),
        true,
        |dims, target_dim, order, out| {
            spir_ir2dlr_zz(
                fx.dlr,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_dlr2ir_dd_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![1.0; 2 * fx.n_poles as usize];
    check_input_dims_validation(
        "spir_dlr2ir_dd",
        fx.n_poles,
        fx.basis_size,
        OUT_SENTINEL,
        true,
        |dims, target_dim, order, out| {
            spir_dlr2ir_dd(
                fx.dlr,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

#[test]
fn test_dlr2ir_zz_validates_input_dims() {
    let fx = InputDimsFixture::new();
    let input = vec![Complex64::new(1.0, 0.5); 2 * fx.n_poles as usize];
    check_input_dims_validation(
        "spir_dlr2ir_zz",
        fx.n_poles,
        fx.basis_size,
        complex_sentinel(),
        true,
        |dims, target_dim, order, out| {
            spir_dlr2ir_zz(
                fx.dlr,
                std::ptr::null(),
                order,
                dims.len() as i32,
                dims.as_ptr(),
                target_dim,
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        },
    );
}

/// The DLR functions of the C API give the values of the core DLR bit for
/// bit, for every pole and for a reordered selection of poles
/// (spir_funcs_get_slice), including the limit of a bosonic pole at 0.
#[test]
fn test_dlr_funcs_equal_the_core_dlr_bit_for_bit() {
    use sparse_ir::basis_trait::Basis;
    use sparse_ir::dlr::DiscreteLehmannRepresentation;
    use sparse_ir::freq::MatsubaraFreq;
    use sparse_ir::traits::{Bosonic, Fermionic, StatisticsType};
    use sparse_ir::{FiniteTempBasis, LogisticKernel, RegularizedBoseKernel};

    let (beta, wmax, eps) = (10.0, 1.0, 1e-8);

    fn check<S: StatisticsType + 'static>(
        name: &str,
        c_dlr: *const spir_basis,
        dlr: &DiscreteLehmannRepresentation<S>,
        beta: f64,
    ) {
        let n_poles = dlr.poles().len();
        let mut status = SPIR_INTERNAL_ERROR;
        let u = unsafe { spir_basis_get_u(c_dlr, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let uhat = unsafe { spir_basis_get_uhat(c_dlr, &mut status) };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        // A reordered selection of poles: the last, the first and the second
        let selection = [n_poles as i32 - 1, 0, 1];
        let u_slice = spir_funcs_get_slice(u, 3, selection.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let uhat_slice = spir_funcs_get_slice(uhat, 3, selection.as_ptr(), &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        let taus: Vec<f64> = (0..=1000)
            .map(|i| -beta + 2.0 * beta * f64::from(i) / 1000.0)
            .chain([0.0, -0.0, beta, -beta])
            .collect();
        let core_tau = dlr.evaluate_tau(&taus).unwrap();
        let odd = i64::from(S::STATISTICS == sparse_ir::traits::Statistics::Fermionic);
        let ns: Vec<i64> = (-500..=500).map(|k| 2 * k + odd).collect();
        let freqs: Vec<MatsubaraFreq<S>> =
            ns.iter().map(|&n| MatsubaraFreq::new(n).unwrap()).collect();
        let core_matsu = dlr.evaluate_matsubara(&freqs).unwrap();

        for (funcs, poles) in [
            (u, (0..n_poles).collect::<Vec<_>>()),
            (u_slice, selection.iter().map(|&i| i as usize).collect()),
        ] {
            let mut out = vec![0.0; poles.len()];
            for (j, &tau) in taus.iter().enumerate() {
                assert_eq!(spir_funcs_eval(funcs, tau, out.as_mut_ptr()), 0);
                for (k, &i) in poles.iter().enumerate() {
                    assert_eq!(
                        out[k].to_bits(),
                        (*core_tau.get(&[j, i]).unwrap()).to_bits(),
                        "{name}: u_{i}({tau})"
                    );
                }
            }
            let mut batch = vec![0.0; poles.len() * taus.len()];
            assert_eq!(
                spir_funcs_batch_eval(
                    funcs,
                    SPIR_ORDER_ROW_MAJOR,
                    taus.len() as i32,
                    taus.as_ptr(),
                    batch.as_mut_ptr()
                ),
                0
            );
            for j in 0..taus.len() {
                for (k, &i) in poles.iter().enumerate() {
                    assert_eq!(
                        batch[j * poles.len() + k].to_bits(),
                        (*core_tau.get(&[j, i]).unwrap()).to_bits()
                    );
                }
            }
        }
        for (funcs, poles) in [
            (uhat, (0..n_poles).collect::<Vec<_>>()),
            (uhat_slice, selection.iter().map(|&i| i as usize).collect()),
        ] {
            let mut out = vec![num_complex::Complex64::new(0.0, 0.0); poles.len()];
            for (j, &n) in ns.iter().enumerate() {
                assert_eq!(spir_funcs_eval_matsu(funcs, n, out.as_mut_ptr()), 0);
                for (k, &i) in poles.iter().enumerate() {
                    let (c, r) = (out[k], (*core_matsu.get(&[j, i]).unwrap()));
                    assert_eq!(
                        (c.re.to_bits(), c.im.to_bits()),
                        (r.re.to_bits(), r.im.to_bits()),
                        "{name}: uhat_{i}({n})"
                    );
                }
            }
        }
        for funcs in [u, uhat, u_slice, uhat_slice] {
            spir_funcs_release(funcs);
        }
    }

    // (kernel, statistics) of the C bases and the same core bases
    let mut status = SPIR_INTERNAL_ERROR;
    for (kernel_name, statistics) in [
        ("logistic", SPIR_STATISTICS_FERMIONIC),
        ("logistic", SPIR_STATISTICS_BOSONIC),
        ("regularized bose", SPIR_STATISTICS_BOSONIC),
    ] {
        let kernel = if kernel_name == "logistic" {
            spir_logistic_kernel_new(beta * wmax, &mut status)
        } else {
            spir_reg_bose_kernel_new(beta * wmax, &mut status)
        };
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let c_basis = spir_basis_new(
            statistics,
            beta,
            wmax,
            eps,
            kernel,
            std::ptr::null(),
            -1,
            &mut status,
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let c_dlr = spir_dlr_new(c_basis, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let mut n_poles = 0;
        assert_eq!(spir_dlr_get_npoles(c_dlr, &mut n_poles), 0);
        let mut poles = vec![0.0; n_poles as usize];
        assert_eq!(spir_dlr_get_poles(c_dlr, poles.as_mut_ptr()), 0);
        // The default poles, and the default poles with one at 0
        let mut with_zero = poles.clone();
        with_zero.push(0.0);
        let c_dlr_zero = spir_dlr_new_with_poles(
            c_basis,
            with_zero.len() as i32,
            with_zero.as_ptr(),
            &mut status,
        );
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);

        macro_rules! compare {
            ($kernel:expr, $S:ty) => {{
                let basis = FiniteTempBasis::<_, $S>::new($kernel, beta, Some(eps), None).unwrap();
                let dlr = DiscreteLehmannRepresentation::from_ir_with_poles(&basis, poles.clone())
                    .unwrap();
                check(&format!("{kernel_name} {statistics}"), c_dlr, &dlr, beta);
                let dlr =
                    DiscreteLehmannRepresentation::from_ir_with_poles(&basis, with_zero.clone())
                        .unwrap();
                check(
                    &format!("{kernel_name} {statistics} with 0"),
                    c_dlr_zero,
                    &dlr,
                    beta,
                );
            }};
        }
        match (kernel_name, statistics) {
            ("logistic", SPIR_STATISTICS_FERMIONIC) => {
                compare!(LogisticKernel::new(beta * wmax).unwrap(), Fermionic)
            }
            ("logistic", _) => compare!(LogisticKernel::new(beta * wmax).unwrap(), Bosonic),
            _ => {
                #[allow(deprecated)]
                let kernel = RegularizedBoseKernel::new(beta * wmax).unwrap();
                compare!(kernel, Bosonic)
            }
        }
        spir_basis_release(c_dlr_zero);
        spir_basis_release(c_dlr);
        spir_basis_release(c_basis);
        spir_kernel_release(kernel);
    }
}

/// `spir_funcs_eval_matsu` and `spir_funcs_batch_eval_matsu` evaluate all
/// functions of `uhat` at once, sharing the segment-wise factors; each value is
/// bitwise that of the single-function slice, for both statistics, below and
/// above `n_asymp`
#[rstest]
#[case::fermionic(SPIR_STATISTICS_FERMIONIC, [1, -3, 51, 999, 100_001])]
#[case::bosonic(SPIR_STATISTICS_BOSONIC, [0, -2, 50, 1000, 100_000])]
fn test_eval_matsu_all_functions_match_each_slice(#[case] statistics: i32, #[case] ns: [i64; 5]) {
    unsafe {
        let (kernel, sve, basis) = create_ir_basis(statistics, 10.0, 10.0, 1e-10);
        let mut status = SPIR_INTERNAL_ERROR;
        let uhat = spir_basis_get_uhat(basis, &mut status);
        assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
        let n_funcs = get_basis_size(basis) as usize;
        let batch = eval_uhat_rows(basis, &ns);
        for (i, &n) in ns.iter().enumerate() {
            let mut all = vec![Complex64::new(0.0, 0.0); n_funcs];
            assert_eq!(
                spir_funcs_eval_matsu(uhat, n, all.as_mut_ptr()),
                SPIR_COMPUTATION_SUCCESS
            );
            assert_eq!(all[..], batch[i * n_funcs..(i + 1) * n_funcs], "n = {n}");
            for (l, &value) in all.iter().enumerate() {
                let index = l as i32;
                let one = spir_funcs_get_slice(uhat, 1, &index, &mut status);
                assert_eq!(status, SPIR_COMPUTATION_SUCCESS);
                let mut alone = Complex64::new(0.0, 0.0);
                assert_eq!(
                    spir_funcs_eval_matsu(one, n, &mut alone),
                    SPIR_COMPUTATION_SUCCESS
                );
                assert_eq!(value, alone, "n = {n}, l = {l}");
                spir_funcs_release(one);
            }
        }
        spir_funcs_release(uhat);
        spir_basis_release(basis);
        spir_sve_result_release(sve);
        spir_kernel_release(kernel);
    }
}

// ---------------------------------------------------------------------------
// The input and output buffers of a zero-copy transform must be disjoint (#366)
// ---------------------------------------------------------------------------

/// A transform of the C ABI that reads one input array and writes one output
/// array in the same call.
struct Transform {
    name: &'static str,
    /// Bytes of the input array
    input_bytes: usize,
    /// Bytes of the output array
    out_bytes: usize,
    /// Runs the transform over the two buffers, whose arrays have the
    /// lengths above
    call: Box<dyn Fn(*const u8, *mut u8) -> StatusCode>,
}

/// The ten exported transforms with one input and one output buffer: the six
/// sampling eval/fit functions of #366 and the four DLR conversions of #326
/// and #327, which have the same in/out shape.
///
/// Each call transforms a rank-2 row-major array along its first axis, so
/// both arrays hold two elements of their type per extent of that axis.
fn transforms(fx: &InputDimsFixture) -> Vec<Transform> {
    let (tau, matsu, dlr) = (fx.tau, fx.matsu, fx.dlr);
    let (basis_size, n_tau, n_matsu, n_poles) = (
        fx.basis_size as usize,
        fx.n_tau as usize,
        fx.n_matsu as usize,
        fx.n_poles as usize,
    );

    // `$dims` is the shape of the input array: `$n_in` elements of the input
    // type along the transformed axis 0, two more along the other one
    macro_rules! transform {
        ($name:literal, $n_in:expr, $n_out:expr, $tin:ty, $tout:ty,
         |$input:ident, $out:ident, $dims:ident| $body:expr) => {{
            let (n_in, n_out): (usize, usize) = ($n_in, $n_out);
            Transform {
                name: $name,
                input_bytes: 2 * n_in * std::mem::size_of::<$tin>(),
                out_bytes: 2 * n_out * std::mem::size_of::<$tout>(),
                call: Box::new(move |input: *const u8, out: *mut u8| {
                    let $dims: [i32; 2] = [n_in as i32, 2];
                    let $input = input as *const $tin;
                    let $out = out as *mut $tout;
                    $body
                }),
            }
        }};
    }

    vec![
        transform!(
            "spir_sampling_eval_dd",
            basis_size,
            n_tau,
            f64,
            f64,
            |input, out, dims| spir_sampling_eval_dd(
                tau,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_sampling_fit_dd",
            n_tau,
            basis_size,
            f64,
            f64,
            |input, out, dims| spir_sampling_fit_dd(
                tau,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_sampling_eval_dz",
            basis_size,
            n_matsu,
            f64,
            Complex64,
            |input, out, dims| spir_sampling_eval_dz(
                matsu,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_sampling_eval_zz",
            basis_size,
            n_matsu,
            Complex64,
            Complex64,
            |input, out, dims| spir_sampling_eval_zz(
                matsu,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_sampling_fit_zz",
            n_matsu,
            basis_size,
            Complex64,
            Complex64,
            |input, out, dims| spir_sampling_fit_zz(
                matsu,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_sampling_fit_zd",
            n_matsu,
            basis_size,
            Complex64,
            f64,
            |input, out, dims| spir_sampling_fit_zd(
                matsu,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_ir2dlr_dd",
            basis_size,
            n_poles,
            f64,
            f64,
            |input, out, dims| spir_ir2dlr_dd(
                dlr,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_dlr2ir_dd",
            n_poles,
            basis_size,
            f64,
            f64,
            |input, out, dims| spir_dlr2ir_dd(
                dlr,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_ir2dlr_zz",
            basis_size,
            n_poles,
            Complex64,
            Complex64,
            |input, out, dims| spir_ir2dlr_zz(
                dlr,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
        transform!(
            "spir_dlr2ir_zz",
            n_poles,
            basis_size,
            Complex64,
            Complex64,
            |input, out, dims| spir_dlr2ir_zz(
                dlr,
                std::ptr::null(),
                SPIR_ORDER_ROW_MAJOR,
                2,
                dims.as_ptr(),
                0,
                input,
                out,
            )
        ),
    ]
}

/// A buffer of `len` bytes, aligned for both element types of a transform.
///
/// The fill pattern makes an output that a rejected call writes easy to spot:
/// every byte differs from the `0x11` of an input.
fn buffer(len: usize) -> Vec<u64> {
    vec![0x1111_1111_1111_1111u64; len.div_ceil(std::mem::size_of::<u64>()) + 1]
}

/// Before the fix, each of these calls built a shared and a mutable slice
/// over the same memory: undefined behavior, whatever the numeric result.
/// They are invalid arguments now, and the buffer is untouched.
#[test]
fn transforms_reject_an_aliased_input_and_output() {
    let fx = InputDimsFixture::new();
    for t in transforms(&fx) {
        let len = t.input_bytes + t.out_bytes;
        let mut buf = buffer(len);
        let before = buf.clone();
        // The input starts at the buffer, the output at the same address
        let base = buf.as_mut_ptr().cast::<u8>();
        let status = (t.call)(base.cast_const(), base);
        assert_eq!(status, SPIR_INVALID_ARGUMENT, "{}: aliased", t.name);
        assert_eq!(buf, before, "{}: the rejected call wrote", t.name);
    }
}

/// A partial overlap, where the output starts inside the input array, is
/// rejected too: the byte ranges intersect without the arrays being equal.
#[test]
fn transforms_reject_a_partially_overlapping_input_and_output() {
    let fx = InputDimsFixture::new();
    for t in transforms(&fx) {
        // One `f64` into the input array, a range that no array of a
        // transform can fit between the two starts
        let offset = std::mem::size_of::<f64>();
        assert!(offset < t.input_bytes, "{}: input is one element", t.name);
        let len = offset + t.input_bytes + t.out_bytes;
        let mut buf = buffer(len);
        let before = buf.clone();
        let base = buf.as_mut_ptr().cast::<u8>();
        // SAFETY: the buffer holds `input_bytes + offset` bytes from `base`
        // and `out_bytes` more from `base + offset`.
        let status = (t.call)(base.cast_const(), unsafe { base.add(offset) });
        assert_eq!(
            status, SPIR_INVALID_ARGUMENT,
            "{}: output one element after the input",
            t.name
        );
        assert_eq!(buf, before, "{}: the rejected call wrote", t.name);
    }
}
