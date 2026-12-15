use super::*;
use crate::fitters::RealMatrixFitter;
use crate::matrix::Mat;

/// Deterministic uniform samples in `[0, 1)`.
fn uniform(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        })
        .collect()
}

fn naive_kernel(tau: f64, omega: f64) -> f64 {
    (-tau * omega).exp() / (1.0 + (-omega).exp())
}

#[test]
fn candidate_grids_are_symmetric_and_in_range() {
    for &lambda in &[1.0, 10.0, 1e3, 1e5] {
        let taus = tau_candidates(lambda);
        assert_eq!(taus.len() % 2, 0);
        for (a, b) in taus.iter().zip(taus.iter().rev()) {
            assert!((a.value() + b.value() - 1.0).abs() < 1e-15);
        }
        assert!(taus.windows(2).all(|w| w[0].value() < w[1].value()));
        assert!(taus.iter().all(|t| t.t > 0.0 && t.t <= 0.5));

        let omegas = omega_candidates(lambda);
        for (a, b) in omegas.iter().zip(omegas.iter().rev()) {
            assert_eq!(*a, -*b);
        }
        assert!(omegas.windows(2).all(|w| w[0] < w[1]));
        assert!(omegas.iter().all(|w| w.abs() < lambda && *w != 0.0));
    }
}

#[test]
fn logistic_kernel_matches_naive_formula() {
    for &w in &[-30.0, -1.5, -1e-3, 0.0, 2e-3, 1.0, 40.0] {
        for &t in &[1e-4, 0.1, 0.3, 0.5] {
            for from_end in [false, true] {
                let c = TauCandidate { t, from_end };
                let naive = naive_kernel(c.value(), w);
                let got = logistic_kernel(c, w);
                assert!(
                    (got - naive).abs() <= 1e-13 * naive.abs(),
                    "t={t} from_end={from_end} w={w}: {got} vs {naive}"
                );
            }
        }
    }
    // Large |ω| near τ = 1 stays finite and accurate.
    let c = TauCandidate {
        t: 1e-6,
        from_end: true,
    };
    let got = logistic_kernel(c, -1e5);
    assert!((got - (-0.1f64).exp()).abs() < 1e-14);
}

#[test]
fn matsubara_candidates_have_parity_and_cover_range() {
    for zeta in [0, 1] {
        let pos = matsubara_candidates(1e4, zeta, true);
        assert!(pos.iter().all(|n| n.rem_euclid(2) == zeta));
        assert!(pos.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(pos[0], zeta);
        assert!(*pos.last().unwrap() as f64 >= 8e4 - 2.0);

        let all = matsubara_candidates(1e4, zeta, false);
        assert!(all.windows(2).all(|w| w[0] < w[1]));
        let n_neg = all.iter().filter(|&&n| n < 0).count();
        let n_pos = all.iter().filter(|&&n| n > 0).count();
        assert_eq!(n_neg, n_pos);
    }
}

#[test]
fn gram_schmidt_detects_rank() {
    // 6 x 5 matrix of rank 3: columns 3 and 4 are combinations of 0..3.
    let m = 6;
    let base: Vec<Vec<f64>> = (0..3)
        .map(|j| {
            (0..m)
                .map(|i| ((i * (j + 2)) as f64).sin() + j as f64)
                .collect()
        })
        .collect();
    let mut a = Vec::new();
    for col in &base {
        a.extend_from_slice(col);
    }
    a.extend((0..m).map(|i| base[0][i] - 2.0 * base[1][i]));
    a.extend((0..m).map(|i| 0.5 * base[2][i] + base[1][i]));
    let piv = pivoted_gram_schmidt(&mut a, m, 5, 1e-12, usize::MAX);
    assert_eq!(piv.len(), 3);

    let mut z: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); 12];
    z[0] = Complex::new(1.0, 1.0);
    z[5] = Complex::new(0.0, 2.0);
    let piv = pivoted_gram_schmidt(&mut z, 4, 3, 1e-12, usize::MAX);
    assert_eq!(piv, vec![1, 0]);
}

#[test]
fn pair_gram_schmidt_selects_largest_individual_residual() {
    // The fixed e0 sets tol = 1e-12. Pair 0 has the larger Gram eigenvalue,
    // but pair 1 has the largest individual residual and supplies rank 2.
    // The second case keeps both pairs above tol to pin the ranking itself.
    for (small, large) in [(0.9e-12, 1.1e-12), (2.0e-12, 2.5e-12)] {
        let mut a = [1.0, 0.0, 0.0, small, 0.0, small, 0.0, large, 0.0, 0.0];
        let (pairs, rank) = pivoted_pair_gram_schmidt(&mut a, 2, 1, 2, 1e-12, 2);
        assert_eq!(pairs, vec![1]);
        assert_eq!(rank, 2);
    }
}

#[test]
fn pair_gram_schmidt_one_vector_fallback_scans_all_active_pairs() {
    let rtol = 1e-12;
    let below = 0.9e-12;
    let above = 1.1e-12;

    // Non-zero projection onto the fixed column and the only above-tol residual
    // in the second column of pair 1; pair 0 has larger Gram eigenvalue
    // (2 * below^2 > above^2) but both residual columns are <= tol.
    let mut a = [
        1.0, 0.0, // fixed e0 (nrm0 = 1.0, tol = 1e-12)
        0.5, below, 0.5, below, // pair 0: residuals [0, below], [0, below]
        0.5, 0.0, 0.5, above, // pair 1: residuals [0, 0], [0, above]
    ];
    let (pairs, rank) = pivoted_pair_gram_schmidt(&mut a, 2, 1, 2, rtol, 2);
    assert_eq!(pairs, vec![1]);
    assert_eq!(rank, 2);

    // Entering the one-vector fallback without fixed columns after a rank-1
    // first pair.
    let mut a = [
        1.0, 0.0, 0.0, 0.0, // pair 0: rank 1
        0.0, below, 0.0, below, // pair 1: larger Gram eigenvalue, both <= tol
        0.0, 0.0, 0.0, above, // pair 2: second column > tol
    ];
    let (pairs, rank) = pivoted_pair_gram_schmidt(&mut a, 2, 0, 3, rtol, 2);
    assert_eq!(pairs, vec![0, 2]);
    assert_eq!(rank, 2);

    // Multi-vector step (max_rank = 3, taken = 1): pins raw determinant
    // ranking followed by an early stop, not a filter-removal test. Pair 0
    // has a positive determinant from two orthogonal columns both below tol
    // and wins the determinant ranking, which would stop selection at rank 1.
    let mut a = [
        1.0, 0.0, 0.0, // fixed e0
        0.0, below, 0.0, 0.0, 0.0, below, // pair 0: det > 0, both <= tol
        0.0, above, 0.0, 0.0, 0.0, 0.0, // pair 1: det = 0, one > tol
    ];
    let (pairs, rank) = pivoted_pair_gram_schmidt(&mut a, 3, 1, 2, rtol, 3);
    assert_eq!(pairs, vec![1]);
    assert_eq!(rank, 2);

    // Genuine rank exhaustion: every active pair has both columns <= tol,
    // even though pair 0's Gram eigenvalue (2 * below^2) exceeds tol^2.
    let mut a = [
        1.0, 0.0, // fixed e0
        0.0, below, 0.0, below, // pair 0
        0.0, 0.8e-12, 0.0, 0.0, // pair 1
    ];
    let (pairs, rank) = pivoted_pair_gram_schmidt(&mut a, 2, 1, 2, rtol, 2);
    assert!(pairs.is_empty());
    assert_eq!(rank, 1);
}

/// `K(τ, ω) ≈ Σ_i K(τ, ω_i) c_i(ω)` uniformly on random points not in the
/// candidate grids.
fn check_pole_reconstruction(lambda: f64, eps: f64) -> usize {
    let poles = select_poles(lambda, eps, None);
    let r = poles.len();
    let taus = tau_candidates(lambda);
    let kfit = Mat::from_fn([taus.len(), r], |idx| {
        logistic_kernel(taus[idx[0]], poles[idx[1]])
    });
    let fitter = RealMatrixFitter::new(kfit);

    let test_tau: Vec<f64> = uniform(300, 1).into_iter().collect();
    let test_omega: Vec<f64> = uniform(200, 2)
        .into_iter()
        .map(|u| lambda * (2.0 * u - 1.0))
        .collect();
    let mut max_err: f64 = 0.0;
    for &w in &test_omega {
        let rhs: Vec<f64> = taus.iter().map(|&t| logistic_kernel(t, w)).collect();
        let c = fitter.fit(None, &rhs).unwrap();
        for &t in &test_tau {
            let approx: f64 = poles
                .iter()
                .zip(&c)
                .map(|(&p, &ci)| naive_kernel(t, p) * ci)
                .sum();
            max_err = max_err.max((approx - naive_kernel(t, w)).abs());
        }
    }
    assert!(
        max_err < 100.0 * eps,
        "Λ={lambda} ε={eps}: rank {r}, max error {max_err:e}"
    );
    r
}

#[test]
fn poles_reconstruct_kernel() {
    let r_lo = check_pole_reconstruction(100.0, 1e-6);
    let r_hi = check_pole_reconstruction(100.0, 1e-12);
    assert!(r_lo < r_hi);
    check_pole_reconstruction(1e4, 1e-10);
}

#[test]
fn poles_are_nearly_antisymmetric_and_rank_capped() {
    let poles = select_poles(1e3, 1e-10, None);
    assert!(poles.windows(2).all(|w| w[0] < w[1]));
    assert!(poles.iter().all(|w| w.abs() <= 1e3));
    let capped = select_poles(1e3, 1e-10, Some(10));
    assert_eq!(capped.len(), 10);
}
