//! Pins issue #399: the default tau sampling points can number fewer than the
//! basis size.
//!
//! `FiniteTempBasis::default_tau_sampling_points` asks the sign-change search
//! for `size()` points and returns whatever comes back (the core only emits a
//! `debug_warn!`).  The C API reports that count through
//! `spir_basis_get_n_default_taus`, so it is authoritative and is not the basis
//! size.  The shortfall is a property of the root search on the discarded
//! function, not a mechanical off-by-one, so this test records today's
//! behaviour instead of fixing it.  If the search is ever fixed, update the
//! expected counts here (they should then equal the basis size).

use sparse_ir::{Fermionic, FiniteTempBasis, LogisticKernel, TworkType, compute_sve};

fn counts(beta: f64, eps: f64, twork: TworkType) -> (usize, usize) {
    let kernel = LogisticKernel::new(beta).unwrap();
    let sve = compute_sve(kernel, Some(eps), None, None, twork).unwrap();
    let basis =
        FiniteTempBasis::<_, Fermionic>::from_sve_result(kernel, beta, sve, Some(eps), None)
            .unwrap();
    let taus = basis.default_tau_sampling_points().unwrap();
    (basis.size(), taus.len())
}

#[test]
fn short_default_tau_count_is_pinned() {
    // beta = 1, eps = 1e-10: 8 basis functions, only 4 default tau points.
    assert_eq!(counts(1.0, 1e-10, TworkType::Float64), (8, 4));
    // beta = 1, eps = 1e-12: 9 basis functions, 5 default tau points.
    assert_eq!(counts(1.0, 1e-12, TworkType::Float64), (9, 5));
}

#[test]
fn regular_default_tau_count_matches_size() {
    let (size, n) = counts(100.0, 1e-8, TworkType::Float64);
    assert_eq!((size, n), (26, 26));
}
