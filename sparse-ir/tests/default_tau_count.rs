//! Pins the two ways the default tau count can differ from the basis size:
//! it can be smaller (#399) or larger (#405).
//!
//! `FiniteTempBasis::default_tau_sampling_points` asks the sign-change search
//! for `size()` points and returns whatever comes back (the core only emits a
//! `debug_warn!` when it comes back short).  The C API reports that count
//! through `spir_basis_get_n_default_taus`, so it is authoritative and is not
//! the basis size.  The difference is a property of the root search and of the
//! SVE's working accuracy, not a mechanical off-by-one, so these tests record
//! today's behaviour instead of fixing it.  If the search or the mixed-epsilon
//! handling is ever fixed, the inequality below should become equality and the
//! exact shortfall counts should equal the basis size.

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

#[test]
fn long_default_tau_count_exceeds_size() {
    // #405: with a forced Float64 SVE and a requested epsilon below its 1e-8
    // floor, the basis keeps numerical null-space modes.  The first discarded
    // singular function then oscillates more than the basis functions and has
    // more roots, so the root search returns more points than the basis has
    // functions.  Pin the direction, not the exact counts, which depend on
    // those below-floor modes.
    let (size, n) = counts(10.0, 1e-15, TworkType::Float64);
    assert!(
        n > size,
        "expected more default tau points than basis functions, got {n} for size {size}"
    );

    let (size, n) = counts(100.0, 1e-15, TworkType::Float64);
    assert!(
        n > size,
        "expected more default tau points than basis functions, got {n} for size {size}"
    );
}
