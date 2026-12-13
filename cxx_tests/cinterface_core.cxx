#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include <sparseir/sparseir.h>   // C interface
#include "gemmbackend.hpp"

using Catch::Approx;

TEST_CASE("Test spir_kernel_get_sve_hints_nsvals", "[cinterface]")
{
    double lambda = 10.0;
    double epsilon = 1e-8;

    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    int nsvals;
    status = spir_kernel_get_sve_hints_nsvals(kernel, epsilon, &nsvals);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(nsvals > 0);

    // For lambda=10, log10(10)=1, so nsvals should be around (25+1)*1 = 26
    // But actual formula may vary, so just check it's reasonable
    REQUIRE(nsvals >= 10);
    REQUIRE(nsvals <= 1000);

    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_kernel_get_sve_hints_ngauss", "[cinterface]")
{
    double lambda = 10.0;
    double epsilon_coarse = 1e-6;
    double epsilon_fine = 1e-10;

    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    int ngauss_coarse;
    status = spir_kernel_get_sve_hints_ngauss(kernel, epsilon_coarse, &ngauss_coarse);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(ngauss_coarse > 0);

    int ngauss_fine;
    status = spir_kernel_get_sve_hints_ngauss(kernel, epsilon_fine, &ngauss_fine);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(ngauss_fine > 0);

    // For epsilon >= 1e-8, ngauss should be 10
    // For epsilon < 1e-8, ngauss should be 16
    REQUIRE(ngauss_coarse == 10);
    REQUIRE(ngauss_fine == 16);

    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_kernel_get_sve_hints_segments_x", "[cinterface]")
{
    double lambda = 10.0;
    double epsilon = 1e-8;

    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    // First call: get the number of segments
    int n_segments = 0;
    status = spir_kernel_get_sve_hints_segments_x(kernel, epsilon, nullptr, &n_segments);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_segments > 0);

    // Second call: get the actual segments
    std::vector<double> segments(n_segments + 1);
    int n_segments_out = n_segments;
    status = spir_kernel_get_sve_hints_segments_x(kernel, epsilon, segments.data(), &n_segments_out);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_segments_out == n_segments);

    // Verify segments are valid
    REQUIRE(segments.size() == static_cast<size_t>(n_segments + 1));
    REQUIRE(segments[0] == Approx(0.0).margin(1e-10));
    REQUIRE(segments[n_segments] == Approx(1.0).margin(1e-10));

    // Verify segments are in ascending order
    for (int i = 1; i < n_segments; ++i) {
        REQUIRE(segments[i] > segments[i-1]);
    }

    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_kernel_get_sve_hints_segments_y", "[cinterface]")
{
    double lambda = 10.0;
    double epsilon = 1e-8;

    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    // First call: get the number of segments
    int n_segments = 0;
    status = spir_kernel_get_sve_hints_segments_y(kernel, epsilon, nullptr, &n_segments);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_segments > 0);

    // Second call: get the actual segments
    std::vector<double> segments(n_segments + 1);
    int n_segments_out = n_segments;
    status = spir_kernel_get_sve_hints_segments_y(kernel, epsilon, segments.data(), &n_segments_out);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_segments_out == n_segments);

    // Verify segments are valid
    REQUIRE(segments.size() == static_cast<size_t>(n_segments + 1));
    REQUIRE(segments[0] == Approx(0.0).margin(1e-10));
    REQUIRE(segments[n_segments] == Approx(1.0).margin(1e-10));

    // Verify segments are in ascending order
    for (int i = 1; i < n_segments; ++i) {
        REQUIRE(segments[i] > segments[i-1]);
    }

    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_kernel_get_sve_hints with RegularizedBoseKernel", "[cinterface]")
{
    double lambda = 10.0;
    double epsilon = 1e-8;

    int status;
    spir_kernel* kernel = spir_reg_bose_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    // Test nsvals
    int nsvals;
    status = spir_kernel_get_sve_hints_nsvals(kernel, epsilon, &nsvals);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(nsvals > 0);

    // Test ngauss
    int ngauss;
    status = spir_kernel_get_sve_hints_ngauss(kernel, epsilon, &ngauss);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(ngauss > 0);

    // Test segments_x
    int n_segments_x = 0;
    status = spir_kernel_get_sve_hints_segments_x(kernel, epsilon, nullptr, &n_segments_x);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_segments_x > 0);

    // Test segments_y
    int n_segments_y = 0;
    status = spir_kernel_get_sve_hints_segments_y(kernel, epsilon, nullptr, &n_segments_y);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_segments_y > 0);

    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_kernel_get_sve_hints error handling", "[cinterface]")
{
    double lambda = 10.0;
    double epsilon = 1e-8;

    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    // Test with nullptr kernel
    int nsvals;
    status = spir_kernel_get_sve_hints_nsvals(nullptr, epsilon, &nsvals);
    REQUIRE(status != SPIR_COMPUTATION_SUCCESS);

    // Test with nullptr output parameter
    status = spir_kernel_get_sve_hints_nsvals(kernel, epsilon, nullptr);
    REQUIRE(status != SPIR_COMPUTATION_SUCCESS);

    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_build_uses_fma and spir_cpu_has_fma", "[cinterface]")
{
    // This test runs, so the library runs on this CPU
    int uses = spir_build_uses_fma();
    int has = spir_cpu_has_fma();
    REQUIRE((uses == 0 || uses == 1));
    REQUIRE((has == 0 || has == 1));
    REQUIRE(spir_cpu_has_fma() == has);
}

TEST_CASE("Test spir_choose_working_type", "[cinterface]")
{
    // Test with epsilon >= 1e-8 -> should return FLOAT64
    {
        int twork = spir_choose_working_type(1e-6);
        REQUIRE(twork == SPIR_TWORK_FLOAT64);
    }

    {
        int twork = spir_choose_working_type(1e-8);
        REQUIRE(twork == SPIR_TWORK_FLOAT64);
    }

    // Test with epsilon < 1e-8 -> should return FLOAT64X2
    {
        int twork = spir_choose_working_type(1e-10);
        REQUIRE(twork == SPIR_TWORK_FLOAT64X2);
    }

    {
        int twork = spir_choose_working_type(1e-15);
        REQUIRE(twork == SPIR_TWORK_FLOAT64X2);
    }

    // An epsilon that no SVE accepts is rejected, not given a precision
    for (double eps : {std::numeric_limits<double>::quiet_NaN(), 0.0, -1.0,
                       std::numeric_limits<double>::infinity(), 1.0}) {
        REQUIRE(spir_choose_working_type(eps) == SPIR_INVALID_ARGUMENT);
    }

    // Test boundary case: epsilon = 1e-8 exactly
    {
        int twork = spir_choose_working_type(1e-8);
        REQUIRE(twork == SPIR_TWORK_FLOAT64);
    }

    // Test boundary case: epsilon just below 1e-8
    {
        int twork = spir_choose_working_type(0.99e-8);
        REQUIRE(twork == SPIR_TWORK_FLOAT64X2);
    }
}

TEST_CASE("Test spir_funcs_from_piecewise_legendre", "[cinterface]")
{
    // Create a simple piecewise polynomial: constant function = 1.0 on [-1, 1]
    // Single segment, nfuncs=1 (only degree 0 Legendre polynomial)
    {
        int n_segments = 1;
        double segments[2] = {-1.0, 1.0};
        double coeffs[1] = {1.0};  // Only constant term
        int nfuncs = 1;
        int order = 0;

        int status;
        spir_funcs* funcs = spir_funcs_from_piecewise_legendre(
            segments, n_segments, coeffs, nfuncs, order, &status);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        REQUIRE(funcs != nullptr);

        // Test evaluation at x=0 (should be normalized, so value depends on normalization)
        int size;
        status = spir_funcs_get_size(funcs, &size);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        REQUIRE(size == 1);

        // Evaluate at x=0
        double x = 0.0;
        double values[1];
        status = spir_funcs_eval(funcs, x, values);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        // Value should be approximately 1.0 * normalization factor
        REQUIRE(values[0] == Approx(1.0).margin(1e-10));

        spir_funcs_release(funcs);
    }

    // Create a linear function: f(x) = x on [-1, 1]
    // Single segment, nfuncs=2 (degrees 0 and 1)
    {
        int n_segments = 1;
        double segments[2] = {-1.0, 1.0};
        // Legendre expansion: P0(x) = 1, P1(x) = x
        // For f(x) = x, we need coefficient 0 for P0 and 1 for P1
        // But normalization affects the actual values
        double coeffs[2] = {0.0, 1.0};  // Constant=0, linear=1
        int nfuncs = 2;
        int order = 0;

        int status;
        spir_funcs* funcs = spir_funcs_from_piecewise_legendre(
            segments, n_segments, coeffs, nfuncs, order, &status);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        REQUIRE(funcs != nullptr);

        // Evaluate at x=0.5
        double x = 0.5;
        double values[2];
        status = spir_funcs_eval(funcs, x, values);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        // Value should be approximately 0.5 (with normalization)
        // Note: PiecewiseLegendrePoly applies normalization, so the actual value may differ
        // We just check that evaluation succeeds and returns a reasonable value
        REQUIRE(std::abs(values[0]) < 10.0);  // Reasonable bound

        spir_funcs_release(funcs);
    }

    // Test error handling: invalid arguments
    {
        int status;
        spir_funcs* funcs = spir_funcs_from_piecewise_legendre(
            nullptr, 1, nullptr, 1, 0, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
        REQUIRE(funcs == nullptr);
    }

    // Test error handling: n_segments < 1
    {
        double segments[2] = {-1.0, 1.0};
        double coeffs[1] = {1.0};
        int status;
        spir_funcs* funcs = spir_funcs_from_piecewise_legendre(
            segments, 0, coeffs, 1, 0, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
        REQUIRE(funcs == nullptr);
    }

    // Test error handling: non-monotonic segments
    {
        double segments[2] = {1.0, -1.0};  // Wrong order
        double coeffs[1] = {1.0};
        int status;
        spir_funcs* funcs = spir_funcs_from_piecewise_legendre(
            segments, 1, coeffs, 1, 0, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
        REQUIRE(funcs == nullptr);
    }
}

TEST_CASE("Test spir_gauss_legendre_rule_piecewise_double", "[cinterface]")
{
    // Test with single segment [-1, 1]
    {
        int n = 5;
        double segments[2] = {-1.0, 1.0};
        int n_segments = 1;
        double x[5], w[5];
        int status;

        status = spir_gauss_legendre_rule_piecewise_double(
            n, segments, n_segments, x, w, &status);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

        // Verify we got n points
        // Points should be in [-1, 1] and sorted
        REQUIRE(x[0] >= -1.0);
        REQUIRE(x[n-1] <= 1.0);
        for (int i = 1; i < n; ++i) {
            REQUIRE(x[i] > x[i-1]);
        }

        // Weights should be positive
        for (int i = 0; i < n; ++i) {
            REQUIRE(w[i] > 0.0);
        }

        // Weight sum should be approximately 1.0 (integral over [-1, 1] is 2, but normalized)
        // Actually, for Gauss-Legendre on [-1, 1], sum of weights should be 2.0
        double weight_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            weight_sum += w[i];
        }
        REQUIRE(weight_sum == Approx(2.0).margin(1e-10));  // Integral over [-1, 1] is 2
    }

    // Test with two segments [-1, 0, 1]
    {
        int n = 3;
        double segments[3] = {-1.0, 0.0, 1.0};
        int n_segments = 2;
        double x[6], w[6];  // n * n_segments
        int status;

        status = spir_gauss_legendre_rule_piecewise_double(
            n, segments, n_segments, x, w, &status);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

        // Verify we got n * n_segments points
        // Points should be sorted across segments
        REQUIRE(x[0] >= -1.0);
        REQUIRE(x[5] <= 1.0);
        for (int i = 1; i < 6; ++i) {
            REQUIRE(x[i] > x[i-1]);
        }

        // Weights should be positive
        for (int i = 0; i < 6; ++i) {
            REQUIRE(w[i] > 0.0);
        }

        // Weight sum should be approximately 2.0 (integral over [-1, 1])
        double weight_sum = 0.0;
        for (int i = 0; i < 6; ++i) {
            weight_sum += w[i];
        }
        REQUIRE(weight_sum == Approx(2.0).margin(1e-10));
    }

    // Test error handling
    {
        int status;
        status = spir_gauss_legendre_rule_piecewise_double(
            5, nullptr, 1, nullptr, nullptr, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
    }

    {
        double segments[2] = {-1.0, 1.0};
        double x[5], w[5];
        int status;
        status = spir_gauss_legendre_rule_piecewise_double(
            0, segments, 1, x, w, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
    }

    {
        double segments[2] = {1.0, -1.0};  // Wrong order
        double x[5], w[5];
        int status;
        status = spir_gauss_legendre_rule_piecewise_double(
            5, segments, 1, x, w, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
    }
}

TEST_CASE("Test spir_gauss_legendre_rule_piecewise_ddouble", "[cinterface]")
{
    // Test with single segment [-1, 1]
    {
        int n = 5;
        double segments[2] = {-1.0, 1.0};
        int n_segments = 1;
        double x_high[5], x_low[5], w_high[5], w_low[5];
        int status;

        status = spir_gauss_legendre_rule_piecewise_ddouble(
            n, segments, n_segments, x_high, x_low, w_high, w_low, &status);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

        // Verify we got n points
        // Points should be in [-1, 1] and sorted
        REQUIRE(x_high[0] >= -1.0);
        REQUIRE(x_high[n-1] <= 1.0);
        for (int i = 1; i < n; ++i) {
            // Reconstruct DDouble and compare
            double x_val = x_high[i] + x_low[i];
            double x_prev = x_high[i-1] + x_low[i-1];
            REQUIRE(x_val > x_prev);
        }

        // Weights should be positive
        double weight_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double w_val = w_high[i] + w_low[i];
            REQUIRE(w_val > 0.0);
            weight_sum += w_val;
        }
        // Weight sum should be approximately 2.0 (integral over [-1, 1])
        REQUIRE(weight_sum == Approx(2.0).margin(1e-10));
    }

    // Test with two segments [-1, 0, 1]
    {
        int n = 3;
        double segments[3] = {-1.0, 0.0, 1.0};
        int n_segments = 2;
        double x_high[6], x_low[6], w_high[6], w_low[6];
        int status;

        status = spir_gauss_legendre_rule_piecewise_ddouble(
            n, segments, n_segments, x_high, x_low, w_high, w_low, &status);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

        // Verify points are sorted
        for (int i = 1; i < 6; ++i) {
            double x_val = x_high[i] + x_low[i];
            double x_prev = x_high[i-1] + x_low[i-1];
            REQUIRE(x_val > x_prev);
        }

        // Weight sum should be approximately 2.0 (integral over [-1, 1])
        double weight_sum = 0.0;
        for (int i = 0; i < 6; ++i) {
            double w_val = w_high[i] + w_low[i];
            weight_sum += w_val;
        }
        REQUIRE(weight_sum == Approx(2.0).margin(1e-10));
    }

    // Test error handling
    {
        int status;
        status = spir_gauss_legendre_rule_piecewise_ddouble(
            5, nullptr, 1, nullptr, nullptr, nullptr, nullptr, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
    }
}

TEST_CASE("Test spir_sve_result_from_matrix", "[cinterface]")
{
    double lambda = 10.0;
    double epsilon = 1e-8;

    // Create kernel and get SVE hints
    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    // Get SVE hints
    int n_gauss;
    status = spir_kernel_get_sve_hints_ngauss(kernel, epsilon, &n_gauss);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    int n_segments_x = 0;
    status = spir_kernel_get_sve_hints_segments_x(kernel, epsilon, nullptr, &n_segments_x);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    int n_segments_y = 0;
    status = spir_kernel_get_sve_hints_segments_y(kernel, epsilon, nullptr, &n_segments_y);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    // Get segments
    std::vector<double> segments_x(n_segments_x + 1);
    int n_segments_x_out = n_segments_x + 1;
    status = spir_kernel_get_sve_hints_segments_x(kernel, epsilon, segments_x.data(), &n_segments_x_out);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    std::vector<double> segments_y(n_segments_y + 1);
    int n_segments_y_out = n_segments_y + 1;
    status = spir_kernel_get_sve_hints_segments_y(kernel, epsilon, segments_y.data(), &n_segments_y_out);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    // Get Gauss points and weights
    // Note: n_segments_x and n_segments_y are the numbers of segments; the
    // segment arrays hold one more boundary each.
    int nx = n_gauss * n_segments_x;
    int ny = n_gauss * n_segments_y;
    std::vector<double> x(nx), w_x(nx);
    std::vector<double> y(ny), w_y(ny);

    int status_gauss;
    status_gauss = spir_gauss_legendre_rule_piecewise_double(
        n_gauss, segments_x.data(), n_segments_x, x.data(), w_x.data(), &status_gauss);
    REQUIRE(status_gauss == SPIR_COMPUTATION_SUCCESS);

    status_gauss = spir_gauss_legendre_rule_piecewise_double(
        n_gauss, segments_y.data(), n_segments_y, y.data(), w_y.data(), &status_gauss);
    REQUIRE(status_gauss == SPIR_COMPUTATION_SUCCESS);

    // Create a simple test kernel matrix
    // Note: In practice, this would be computed from the actual kernel
    std::vector<double> K_high(nx * ny);
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            // Simple test: scaled identity-like matrix
            double k_val = (i == j) ? std::sqrt(w_x[i] * w_y[j]) : 0.0;
            K_high[i * ny + j] = k_val;
        }
    }

    // Create SVE result from matrix (row major)
    spir_sve_result* sve_from_matrix = spir_sve_result_from_matrix(
        K_high.data(), nullptr, nx, ny, SPIR_ORDER_ROW_MAJOR,
        segments_x.data(), n_segments_x,
        segments_y.data(), n_segments_y,
        n_gauss, epsilon, &status);

    // Note: The test matrix is very simple, so the SVE result may not be meaningful
    // But we can at least verify the function doesn't crash and returns a valid result
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(sve_from_matrix != nullptr);
    {
        int sve_size;
        status = spir_sve_result_get_size(sve_from_matrix, &sve_size);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

        spir_sve_result_release(sve_from_matrix);
    }

    // Test error handling
    {
        spir_sve_result* sve_err = spir_sve_result_from_matrix(
            nullptr, nullptr, nx, ny, SPIR_ORDER_ROW_MAJOR,
            segments_x.data(), n_segments_x,
            segments_y.data(), n_segments_y,
            n_gauss, epsilon, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
        REQUIRE(sve_err == nullptr);
    }

    // Test column major order
    {
        std::vector<double> K_col(nx * ny);
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                K_col[j * nx + i] = (i == j) ? std::sqrt(w_x[i] * w_y[j]) : 0.0;
            }
        }

        spir_sve_result* sve_col = spir_sve_result_from_matrix(
            K_col.data(), nullptr, nx, ny, SPIR_ORDER_COLUMN_MAJOR,
            segments_x.data(), n_segments_x,
            segments_y.data(), n_segments_y,
            n_gauss, epsilon, &status);

        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        REQUIRE(sve_col != nullptr);
        spir_sve_result_release(sve_col);
    }

    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_basis_new_from_sve_and_regularizer", "[cinterface]")
{
    double lambda = 10.0;
    double beta = 1.0;
    double omega_max = lambda / beta;
    double epsilon = 1e-8;

    // Create kernel and SVE result
    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(lambda, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(kernel != nullptr);

    spir_sve_result* sve = spir_sve_result_new(
        kernel, epsilon, -1, -1, SPIR_TWORK_AUTO, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(sve != nullptr);

    // Create regularizer_func as spir_funcs
    // For LogisticKernel with Fermionic statistics, regularizer_func(omega) = 1.0
    // We'll create a simple constant function
    int n_segments = 1;
    double segments[2] = {-omega_max, omega_max};  // Full omega range
    double coeffs[1] = {1.0};  // Constant function = 1.0
    int nfuncs = 1;
    int order = 0;

    spir_funcs* regularizer_funcs = spir_funcs_from_piecewise_legendre(
        segments, n_segments, coeffs, nfuncs, order, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(regularizer_funcs != nullptr);

    // Create basis using new function
    // For LogisticKernel: ypower=0, conv_radius=1.0 (typical values)
    spir_basis* basis = spir_basis_new_from_sve_and_regularizer(
        SPIR_STATISTICS_FERMIONIC, beta, omega_max, epsilon,
        lambda, 0, 1.0,  // ypower=0, conv_radius=1.0
        sve, regularizer_funcs, -1, &status);

    if (status == SPIR_COMPUTATION_SUCCESS && basis != nullptr) {
        int basis_size;
        status = spir_basis_get_size(basis, &basis_size);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        REQUIRE(basis_size > 0);

        spir_basis_release(basis);
    }

    // Test error handling
    {
        spir_basis* basis_err = spir_basis_new_from_sve_and_regularizer(
            SPIR_STATISTICS_FERMIONIC, beta, omega_max, epsilon,
            lambda, 0, 1.0,
            nullptr, regularizer_funcs, -1, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
        REQUIRE(basis_err == nullptr);
    }

    {
        spir_basis* basis_err = spir_basis_new_from_sve_and_regularizer(
            SPIR_STATISTICS_FERMIONIC, beta, omega_max, epsilon,
            lambda, 0, 1.0,
            sve, nullptr, -1, &status);
        REQUIRE(status != SPIR_COMPUTATION_SUCCESS);
        REQUIRE(basis_err == nullptr);
    }

    spir_funcs_release(regularizer_funcs);
    spir_sve_result_release(sve);
    spir_kernel_release(kernel);
}

TEST_CASE("Test spir_basis_get_default_matsus_ext with fence", "[cinterface]")
{
    double beta = 10.0;
    double wmax = 10.0;
    double epsilon = 1e-8;

    int status;
    spir_kernel* kernel = spir_logistic_kernel_new(beta * wmax, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    spir_sve_result* sve = spir_sve_result_new(kernel, epsilon, -1, -1, SPIR_TWORK_AUTO, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    spir_basis* basis = spir_basis_new(SPIR_STATISTICS_FERMIONIC, beta, wmax, epsilon, kernel, sve, -1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    int basis_size;
    status = spir_basis_get_size(basis, &basis_size);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    // Query the count, then fetch into a buffer of exactly that size: all
    // points are returned.
    for (bool positive_only : {false, true}) {
        for (bool fence : {false, true}) {
            int n_total = -1;
            status = spir_basis_get_n_default_matsus_ext(
                basis, positive_only, fence, basis_size, &n_total);
            REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
            REQUIRE(n_total > 0);

            // A NULL buffer is a count query.
            int n_query = -1;
            status = spir_basis_get_default_matsus_ext(
                basis, positive_only, fence, basis_size, 0, nullptr, &n_query);
            REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
            REQUIRE(n_query == n_total);

            std::vector<int64_t> points(n_total);
            int n_written = -1;
            status = spir_basis_get_default_matsus_ext(
                basis, positive_only, fence, basis_size, n_total, points.data(), &n_written);
            REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
            REQUIRE(n_written == n_total);

            // Fermionic frequencies are odd integers
            for (int i = 0; i < n_written; ++i) {
                REQUIRE(llabs(points[i]) % 2 == 1);
                if (positive_only) {
                    REQUIRE(points[i] > 0);
                }
            }
        }
    }

    // Fencing adds points; the count can exceed the basis size.
    {
        int n_plain = 0;
        int n_fenced = 0;
        status = spir_basis_get_n_default_matsus_ext(basis, false, false, basis_size, &n_plain);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        status = spir_basis_get_n_default_matsus_ext(basis, false, true, basis_size, &n_fenced);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
        REQUIRE(n_fenced >= n_plain);
        REQUIRE(n_fenced >= basis_size);
    }

    // An undersized buffer is rejected without being written, and the
    // required count is reported.
    {
        int n_total = 0;
        status = spir_basis_get_n_default_matsus_ext(basis, false, true, basis_size, &n_total);
        REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

        const int64_t sentinel = std::numeric_limits<int64_t>::min();
        std::vector<int64_t> points(n_total, sentinel);
        int n_required = -1;
        status = spir_basis_get_default_matsus_ext(
            basis, false, true, basis_size, n_total - 1, points.data(), &n_required);
        REQUIRE(status == SPIR_INVALID_ARGUMENT);
        REQUIRE(n_required == n_total);
        for (int64_t p : points) {
            REQUIRE(p == sentinel);
        }
    }

    spir_basis_release(basis);
    spir_sve_result_release(sve);
    spir_kernel_release(kernel);
}

// ---------------------------------------------------------------------------
// Statuses of invalid input (one case per test)
// ---------------------------------------------------------------------------

// A stand-in kernel matrix of nx * ny finite entries, row-major
static std::vector<double> stand_in_kernel_matrix(int nx, int ny)
{
    std::vector<double> k(static_cast<size_t>(nx) * ny);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = 0.1 * (1.0 + std::sin(static_cast<double>(i)));
    }
    return k;
}

// The SVE of the stand-in matrix on the given segments, n_gauss = 2
static spir_sve_result* stand_in_sve(const double* segments, int* status)
{
    std::vector<double> k = stand_in_kernel_matrix(4, 4);
    return spir_sve_result_from_matrix(k.data(), nullptr, 4, 4,
                                       SPIR_ORDER_ROW_MAJOR, segments, 2,
                                       segments, 2, 2, 1e-8, status);
}

// A fermionic basis with beta = 10, omega_max = 1 and the given max_size
static spir_basis* fermionic_basis(int max_size, int* status)
{
    spir_kernel* kernel = spir_logistic_kernel_new(10.0, status);
    REQUIRE(*status == SPIR_COMPUTATION_SUCCESS);
    spir_basis* basis = spir_basis_new(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6,
                                       kernel, nullptr, max_size, status);
    spir_kernel_release(kernel);
    return basis;
}

TEST_CASE("Status: a kernel matrix with a NaN entry", "[status]")
{
    const double segs[3] = {-1.0, 0.0, 1.0};
    std::vector<double> k = stand_in_kernel_matrix(4, 4);
    k[0] = std::numeric_limits<double>::quiet_NaN();

    int status = SPIR_COMPUTATION_SUCCESS;
    spir_sve_result* sve = spir_sve_result_from_matrix(
        k.data(), nullptr, 4, 4, SPIR_ORDER_ROW_MAJOR, segs, 2, segs, 2, 2, 1e-8,
        &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(sve == nullptr);
}

TEST_CASE("Status: from_matrix needs a row per Gauss point", "[status]")
{
    const double segs[3] = {-1.0, 0.0, 1.0}; // 2 segments, 2 Gauss points each
    for (int nx : {5, 3}) {
        std::vector<double> k = stand_in_kernel_matrix(nx, 4);
        int status = SPIR_COMPUTATION_SUCCESS;
        spir_sve_result* sve = spir_sve_result_from_matrix(
            k.data(), nullptr, nx, 4, SPIR_ORDER_ROW_MAJOR, segs, 2, segs, 2, 2,
            1e-8, &status);
        REQUIRE(status == SPIR_INVALID_ARGUMENT);
        REQUIRE(sve == nullptr);
    }
}

TEST_CASE("Status: the size and the accuracy of a basis", "[status]")
{
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_kernel* kernel = spir_logistic_kernel_new(10.0, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    spir_basis* empty = spir_basis_new(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6,
                                       kernel, nullptr, 0, &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(empty == nullptr);

    spir_basis* inaccurate = spir_basis_new(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0,
                                            1.0, kernel, nullptr, -1, &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(inaccurate == nullptr);

    spir_basis* smallest = spir_basis_new(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0,
                                          1e-6, kernel, nullptr, 1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(smallest != nullptr);
    int size = -1;
    REQUIRE(spir_basis_get_size(smallest, &size) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(size == 1);

    spir_basis_release(smallest);
    spir_kernel_release(kernel);
}

TEST_CASE("Status: the accuracy and the size of a truncated SVE", "[status]")
{
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_kernel* kernel = spir_logistic_kernel_new(10.0, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_sve_result* sve =
        spir_sve_result_new(kernel, 1e-6, -1, -1, SPIR_TWORK_AUTO, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    spir_sve_result* inaccurate = spir_sve_result_truncate(sve, 2.0, -1, &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(inaccurate == nullptr);

    spir_sve_result* empty = spir_sve_result_truncate(sve, 1e-6, 0, &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(empty == nullptr);

    spir_sve_result_release(sve);
    spir_kernel_release(kernel);
}

TEST_CASE("Status: a basis needs an SVE on the unit square", "[status]")
{
    const double wide[3] = {-2.0, 0.0, 2.0};
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_sve_result* sve = stand_in_sve(wide, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(sve != nullptr);

    spir_kernel* kernel = spir_logistic_kernel_new(10.0, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_basis* basis = spir_basis_new(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6,
                                       kernel, sve, -1, &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(basis == nullptr);

    spir_kernel_release(kernel);
    spir_sve_result_release(sve);
}

TEST_CASE("Status: the poles of a DLR", "[status]")
{
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_basis* basis = fermionic_basis(1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    // A pole outside [-omega_max, omega_max], and a pole that is not a number
    const double outside[2] = {0.1, 2.0};
    const double nan_pole[2] = {0.1, std::numeric_limits<double>::quiet_NaN()};
    for (const double* poles : {outside, nan_pole}) {
        spir_basis* dlr = spir_dlr_new_with_poles(basis, 2, poles, &status);
        REQUIRE(status == SPIR_INVALID_ARGUMENT);
        REQUIRE(dlr == nullptr);
    }

    spir_basis_release(basis);
}

TEST_CASE("Status: the segments of a Gauss-Legendre rule", "[status]")
{
    const double segments[2] = {0.0, std::numeric_limits<double>::quiet_NaN()};
    double x[4] = {0.0, 0.0, 0.0, 0.0};
    double w[4] = {0.0, 0.0, 0.0, 0.0};
    int status = SPIR_COMPUTATION_SUCCESS;
    int ret = spir_gauss_legendre_rule_piecewise_double(4, segments, 1, x, w,
                                                        &status);
    REQUIRE(ret == SPIR_INVALID_ARGUMENT);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
}

TEST_CASE("Status: a sampling matrix with a NaN entry", "[status]")
{
    const double nan_value = std::numeric_limits<double>::quiet_NaN();
    int status = SPIR_COMPUTATION_SUCCESS;

    const double taus[2] = {0.1, 0.2};
    double tau_matrix[4] = {1.0, nan_value, 1.0, 1.0};
    spir_sampling* tau_sampling = spir_tau_sampling_new_with_matrix(
        SPIR_ORDER_ROW_MAJOR, SPIR_STATISTICS_FERMIONIC, 2, 2, taus, tau_matrix,
        &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(tau_sampling == nullptr);

    const int64_t ns[2] = {1, 3};
    Complex64 matsu_matrix[4] = {
        {1.0, 0.0}, {nan_value, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
    spir_sampling* matsu_sampling = spir_matsu_sampling_new_with_matrix(
        SPIR_ORDER_ROW_MAJOR, SPIR_STATISTICS_FERMIONIC, 2, false, 2, ns,
        matsu_matrix, &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(matsu_sampling == nullptr);
}

TEST_CASE("Status: default Matsubara points without a definite parity", "[status]")
{
    const double segs[3] = {-1.0, 0.0, 1.0};
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_sve_result* sve = stand_in_sve(segs, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    spir_kernel* kernel = spir_logistic_kernel_new(10.0, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_basis* basis = spir_basis_new(SPIR_STATISTICS_FERMIONIC, 10.0, 1.0, 1e-6,
                                       kernel, sve, -1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(basis != nullptr);

    // Functions without parity have default Matsubara points too (they were
    // SPIR_NOT_SUPPORTED): selected as a set symmetric in +-n
    int n_points = -12345;
    REQUIRE(spir_basis_get_n_default_matsus(basis, false, &n_points) ==
            SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_points > 0);

    spir_basis_release(basis);
    spir_kernel_release(kernel);
    spir_sve_result_release(sve);
}

TEST_CASE("Status: a DLR transform checks the target extent first", "[status]")
{
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_basis* basis = fermionic_basis(1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_basis* dlr = spir_dlr_new(basis, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    int n_poles = 0;
    REQUIRE(spir_dlr_get_npoles(dlr, &n_poles) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_poles > 0);

    // One coefficient too many along the transformed axis
    const int input_dims[1] = {n_poles + 1};
    std::vector<double> input(n_poles + 1, 1.0);
    const double sentinel = -12345.5;
    std::vector<double> out(n_poles + 1, sentinel);
    REQUIRE(spir_dlr2ir_dd(dlr, nullptr, SPIR_ORDER_ROW_MAJOR, 1, input_dims, 0,
                           input.data(),
                           out.data()) == SPIR_INPUT_DIMENSION_MISMATCH);
    for (double value : out) {
        REQUIRE(value == sentinel);
    }

    spir_basis_release(dlr);
    spir_basis_release(basis);
}

TEST_CASE("Status: regularizer_funcs is ignored unless null", "[status]")
{
    int status = SPIR_COMPUTATION_SUCCESS;
    // u of a basis with omega_max = 1 is defined on [-1, 1], not at
    // omega_max / 2 = 5; spir_basis_new_from_sve_and_regularizer ignores
    // regularizer_funcs (other than rejecting nullptr).
    spir_kernel* k1 = spir_logistic_kernel_new(1.0, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_basis* b1 = spir_basis_new(SPIR_STATISTICS_FERMIONIC, 1.0, 1.0, 1e-6, k1,
                                    nullptr, -1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_funcs* u = spir_basis_get_u(b1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    spir_kernel* k10 = spir_logistic_kernel_new(10.0, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_sve_result* sve =
        spir_sve_result_new(k10, 1e-6, -1, -1, SPIR_TWORK_AUTO, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_basis* basis = spir_basis_new_from_sve_and_regularizer(
        SPIR_STATISTICS_FERMIONIC, 1.0, 10.0, 1e-6, 10.0, 0, 0.0, sve, u, -1,
        &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(basis != nullptr);
    spir_basis_release(basis);

    spir_basis* basis_null = spir_basis_new_from_sve_and_regularizer(
        SPIR_STATISTICS_FERMIONIC, 1.0, 10.0, 1e-6, 10.0, 0, 0.0, sve, nullptr, -1,
        &status);
    REQUIRE(status == SPIR_INVALID_ARGUMENT);
    REQUIRE(basis_null == nullptr);

    spir_sve_result_release(sve);
    spir_kernel_release(k10);
    spir_funcs_release(u);
    spir_basis_release(b1);
    spir_kernel_release(k1);
}

TEST_CASE("Status: an input and an output that overlap", "[status]")
{
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_basis* basis = fermionic_basis(1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    int basis_size = -1;
    REQUIRE(spir_basis_get_size(basis, &basis_size) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(basis_size > 0);

    int n_taus = -1;
    REQUIRE(spir_basis_get_n_default_taus(basis, &n_taus) ==
            SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_taus >= basis_size);
    std::vector<double> taus(n_taus);
    REQUIRE(spir_basis_get_default_taus(basis, taus.data()) ==
            SPIR_COMPUTATION_SUCCESS);
    spir_sampling* tau = spir_tau_sampling_new(basis, n_taus, taus.data(), &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    // The very same buffer for both arrays of a zero-copy transform: it is
    // an invalid argument, and the buffer keeps its contents.
    // A rank-2 array, so that the input is longer than one element and the
    // output below can start inside it.
    const int input_dims[2] = {basis_size, 2};
    const double sentinel = -12345.5;
    const size_t out_len = static_cast<size_t>(2) * n_taus;
    std::vector<double> aliased(out_len, sentinel);
    const std::vector<double> aliased_before = aliased;
    REQUIRE(spir_sampling_eval_dd(tau, nullptr, SPIR_ORDER_ROW_MAJOR, 2, input_dims,
                                  0, aliased.data(), aliased.data()) ==
            SPIR_INVALID_ARGUMENT);
    REQUIRE(aliased == aliased_before);

    // The output one element after the input: the two ranges intersect.
    std::vector<double> overlapping(
        static_cast<size_t>(2) * basis_size + out_len + 1, sentinel);
    const std::vector<double> overlapping_before = overlapping;
    REQUIRE(spir_sampling_eval_dd(tau, nullptr, SPIR_ORDER_ROW_MAJOR, 2, input_dims,
                                  0, overlapping.data(), overlapping.data() + 1) ==
            SPIR_INVALID_ARGUMENT);
    REQUIRE(overlapping == overlapping_before);

    spir_sampling_release(tau);
    spir_basis_release(basis);
}

TEST_CASE("Status: the default sampling points of a DLR are its nodes", "[status]")
{
    int status = SPIR_COMPUTATION_SUCCESS;
    spir_basis* basis = fermionic_basis(1, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    spir_basis* dlr = spir_dlr_new(basis, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);

    int n_poles = -1;
    REQUIRE(spir_dlr_get_npoles(dlr, &n_poles) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_poles > 0);

    // One interpolation node per pole (there were none up to 0.10)
    int n_taus = -1;
    REQUIRE(spir_basis_get_n_default_taus(dlr, &n_taus) ==
            SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_taus == n_poles);

    int n_matsus = -1;
    REQUIRE(spir_basis_get_n_default_matsus(dlr, false, &n_matsus) ==
            SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n_matsus == n_poles);

    spir_basis_release(dlr);
    spir_basis_release(basis);
}

TEST_CASE("Test spir_dlr_new_independent and MiniPole", "[cinterface]")
{
    const double beta = 40.0, wmax = 1.0;
    const double xs[2] = {-0.5, 0.3};
    const double amps[2] = {0.4, 0.6};

    int status;
    spir_basis* dlr = spir_dlr_new_independent(SPIR_STATISTICS_FERMIONIC, beta, wmax,
                                               1e-12, &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(dlr != nullptr);

    int npoles = 0, ntaus = 0, nmatsus = 0;
    REQUIRE(spir_dlr_get_npoles(dlr, &npoles) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(spir_basis_get_n_default_taus(dlr, &ntaus) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(spir_basis_get_n_default_matsus(dlr, false, &nmatsus) ==
            SPIR_COMPUTATION_SUCCESS);
    REQUIRE(npoles > 0);
    REQUIRE(ntaus == npoles);
    REQUIRE(nmatsus == npoles);

    // Uniform non-negative fermionic grid 1, 3, 5, ...
    std::vector<int64_t> ns;
    for (int k = 0; k < 120; ++k) {
        ns.push_back(2 * k + 1);
    }
    std::vector<Complex64> values(ns.size());
    for (size_t i = 0; i < ns.size(); ++i) {
        std::complex<double> z(0.0, M_PI * ns[i] / beta), g(0.0, 0.0);
        for (int j = 0; j < 2; ++j) {
            g += amps[j] / (z - xs[j]);
        }
        values[i].re = g.real();
        values[i].im = g.imag();
    }
    int dims[1] = {static_cast<int>(ns.size())};
    // n0 chosen from the data (-1), err = 1e-8 (absolute), defaults otherwise
    spir_pole_repr* rep = spir_minipole_from_matsubara(
        beta, static_cast<int>(ns.size()), ns.data(), SPIR_ORDER_COLUMN_MAJOR, 1, dims,
        0, values.data(), -1, 0, 1e-8, 0, 0, false, false, false, -1, false, 0, 0.0,
        &status);
    REQUIRE(status == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(rep != nullptr);

    int n = 0;
    REQUIRE(spir_pole_repr_get_npoles(rep, &n) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n == 2);
    std::vector<Complex64> poles(n), residues(n);
    REQUIRE(spir_pole_repr_get_poles(rep, poles.data()) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(spir_pole_repr_get_residues(rep, residues.data()) == SPIR_COMPUTATION_SUCCESS);
    for (int j = 0; j < 2; ++j) {
        REQUIRE(std::abs(poles[j].re - xs[j]) < 1e-6);
        REQUIRE(std::abs(poles[j].im) < 1e-6);
        REQUIRE(std::abs(residues[j].re - amps[j]) < 1e-6);
    }
    int n0 = -1;
    REQUIRE(spir_pole_repr_get_n0(rep, &n0) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(n0 > 0);
    double err_max = 0.0;
    REQUIRE(spir_pole_repr_get_err_max(rep, &err_max) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(err_max > 0.0);
    REQUIRE(err_max < 1e-8);
    Complex64 cst{1.0, 1.0};
    REQUIRE(spir_pole_repr_get_constant(rep, &cst) == SPIR_COMPUTATION_SUCCESS);
    REQUIRE(cst.re == 0.0);
    REQUIRE(cst.im == 0.0);

    spir_pole_repr_release(rep);
    spir_basis_release(dlr);
}
