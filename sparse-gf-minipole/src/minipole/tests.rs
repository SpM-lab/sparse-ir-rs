use super::*;
use crate::dlr::DiscreteLehmannRepresentation;
use sparse_gf_ir_core::{Bosonic, Fermionic, MatsubaraSampling, StatisticsType};
use std::f64::consts::PI;

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// Discrete test spectrum `(ξ_j, A_j)` with poles inside `[-wmax, wmax]`.
fn spectrum(wmax: f64) -> Vec<(f64, f64)> {
    vec![(-0.71 * wmax, 0.3), (0.13 * wmax, 0.5), (0.58 * wmax, 0.2)]
}

fn g_exact(spec: &[(f64, f64)], z: C64) -> C64 {
    spec.iter().map(|&(x, a)| a / (z - x)).sum()
}

/// Every pole of `spec` is matched by a pole of `rep` within `pole_tol`, with
/// its residue within `res_tol`; the other poles have negligible weights.
fn assert_poles_close(rep: &MiniPoleResult, spec: &[(f64, f64)], pole_tol: f64, res_tol: f64) {
    let a = rep.pole_weight.host_data().unwrap();
    let r = rep.pole_location.len();
    let mut used = vec![false; r];
    for &(x, w) in spec {
        let j = (0..r)
            .min_by(|&i, &k| {
                (rep.pole_location[i] - x)
                    .norm()
                    .total_cmp(&(rep.pole_location[k] - x).norm())
            })
            .unwrap();
        assert!(
            (rep.pole_location[j] - x).norm() < pole_tol,
            "pole {x}: {:?}",
            rep.pole_location
        );
        assert!((a[j] - w).norm() < res_tol, "residue {w}: {}", a[j]);
        used[j] = true;
    }
    for j in (0..r).filter(|&j| !used[j]) {
        assert!(
            a[j].norm() < res_tol,
            "extra pole {} with weight {}",
            rep.pole_location[j],
            a[j]
        );
    }
}

/// DLR coefficients of `spec` from exact values at the DLR Matsubara nodes.
fn dlr_coeffs<S: StatisticsType + 'static>(
    dlr: &DiscreteLehmannRepresentation<S>,
    spec: &[(f64, f64)],
) -> TypedTensor<C64> {
    let s = MatsubaraSampling::new(dlr).unwrap();
    let beta = dlr_beta(dlr);
    let v: Vec<C64> = s
        .sampling_points()
        .iter()
        .map(|f| g_exact(spec, f.value_imaginary(beta)))
        .collect();
    let n = v.len();
    let v = TypedTensor::from_vec_col_major(vec![n], v).unwrap();
    s.fit_nd(None, &v, 0).unwrap()
}

fn dlr_beta<S: StatisticsType + 'static>(dlr: &DiscreteLehmannRepresentation<S>) -> f64 {
    use crate::basis_trait::Basis;
    dlr.beta()
}

/// Non-negative Matsubara frequencies `ω_n`, `n < nw`, and `G(iω_n)` with
/// deterministic noise of size `eta`.
fn matsubara_data(
    beta: f64,
    zeta: f64,
    nw: usize,
    spec: &[(f64, f64)],
    eta: f64,
    seed: u64,
) -> (Vec<f64>, TypedTensor<C64>) {
    let w: Vec<f64> = (0..nw)
        .map(|n| (2.0 * n as f64 + zeta) * PI / beta)
        .collect();
    let mut s = seed;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        2.0 * ((s >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    };
    let g: Vec<C64> = w
        .iter()
        .map(|&x| g_exact(spec, c(0.0, x)) + c(eta * rnd(), eta * rnd()))
        .collect();
    (w, TypedTensor::from_vec_col_major(vec![nw], g).unwrap())
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn matsubara_recovers_poles_with_flush_to_zero() {
    use sparse_gf_ir_core::fpu_check::get_fpu_state;

    // Same analytic model as the Intel Fortran test, without changing its bounds.
    let spec = [(-0.5, 0.4), (0.3, 0.6)];
    let (w, g) = matsubara_data(40.0, 1.0, 120, &spec, 0.0, 1);
    let original = get_fpu_state().mxcsr;
    let dangerous = original | (1 << 15) | (1 << 6);
    // SAFETY: initialized stack u32; only the valid FZ/DAZ flags are changed.
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &dangerous, options(nostack)) };
    // Restore the calling thread's register even if a numerical assertion panics.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rep = mini_pole(&g, &w, &MiniPoleParams::new(1e-8)).unwrap();
        let state = get_fpu_state();
        assert!(state.flush_to_zero && state.denormals_are_zero);
        assert_eq!(rep.pole_location.len(), 2, "{:?}", rep.pole_location);
        assert_poles_close(&rep, &spec, 1e-6, 1e-6);
    }));
    // SAFETY: restore the original valid MXCSR from initialized stack storage.
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &original, options(nostack)) };
    outcome.unwrap();
}

#[test]
fn from_dlr_recovers_discrete_poles() {
    let (beta, wmax) = (50.0, 2.0);
    let dlr = DiscreteLehmannRepresentation::<Fermionic>::new(beta, wmax, 1e-12).unwrap();
    let spec = spectrum(wmax);
    let g = dlr_coeffs(&dlr, &spec);
    let rep = mini_pole_dlr_from(&dlr, &g, &MiniPoleDlrParams::new(5, 1e-8)).unwrap();
    assert_eq!(rep.pole_location.len(), 3, "{:?}", rep.pole_location);
    assert_poles_close(&rep, &spec, 1e-6, 1e-6);

    // The pole representation reproduces G off the Matsubara axis too.
    for z in [c(0.3, 0.05), c(-1.0, 0.5), c(5.0, 0.0)] {
        let v = rep.evaluate(&[z]).unwrap();
        assert!((v.host_data().unwrap()[0] - g_exact(&spec, z)).norm() < 1e-5);
    }
}

#[test]
fn from_dlr_bosonic() {
    let (beta, wmax) = (20.0, 3.0);
    let dlr = DiscreteLehmannRepresentation::<Bosonic>::new(beta, wmax, 1e-12).unwrap();
    let spec = spectrum(wmax);
    let g = dlr_coeffs(&dlr, &spec);
    let rep = mini_pole_dlr_from(&dlr, &g, &MiniPoleDlrParams::new(5, 1e-8)).unwrap();
    assert_eq!(rep.pole_location.len(), 3, "{:?}", rep.pole_location);
    assert_poles_close(&rep, &spec, 1e-6, 1e-6);
}

/// Odd bosonic spectrum `ρ(-ω) = -ρ(ω)` (a susceptibility-like `χ(iν)`,
/// finite at `ν = 0`) with a low-energy pair at `β|ξ| = 2`. The pair is
/// resolved only with a contour longer than the default `nmax = β`.
#[test]
fn from_dlr_bosonic_odd_spectrum_with_low_energy_pair() {
    let (beta, wmax) = (20.0, 3.0);
    let dlr = DiscreteLehmannRepresentation::<Bosonic>::new(beta, wmax, 1e-12).unwrap();
    let x = 2.0 / beta;
    let spec = vec![(-0.4 * wmax, -0.2), (-x, -0.3), (x, 0.3), (0.4 * wmax, 0.2)];
    let g = dlr_coeffs(&dlr, &spec);
    let params = MiniPoleDlrParams {
        nmax: Some(50.0),
        ..MiniPoleDlrParams::new(5, 1e-8)
    };
    let rep = mini_pole_dlr_from(&dlr, &g, &params).unwrap();
    assert_eq!(rep.pole_location.len(), 4, "{:?}", rep.pole_location);
    assert_poles_close(&rep, &spec, 1e-3, 1e-3);
    // χ(0) is real and finite; its error is amplified by 1/ξ² of the pair.
    let v = rep.evaluate(&[c(0.0, 0.0)]).unwrap().host_data().unwrap()[0];
    let exact = g_exact(&spec, c(0.0, 0.0));
    assert!((v - exact).norm() < 1e-2 * exact.norm(), "{v} vs {exact}");
}

#[test]
fn from_dlr_matrix_valued_shares_poles() {
    let (beta, wmax) = (40.0, 1.0);
    let dlr = DiscreteLehmannRepresentation::<Fermionic>::new(beta, wmax, 1e-12).unwrap();
    let xs = [-0.6, 0.2, 0.75];
    // Hermitian residue matrices A_j (2x2), channel c = a + 2 b.
    let res: [[C64; 4]; 3] = [
        [c(0.5, 0.0), c(0.1, -0.2), c(0.1, 0.2), c(0.2, 0.0)],
        [c(0.3, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.6, 0.0)],
        [c(0.2, 0.0), c(-0.1, 0.1), c(-0.1, -0.1), c(0.2, 0.0)],
    ];
    let s = MatsubaraSampling::new(&dlr).unwrap();
    let nf = s.sampling_points().len();
    let mut v = vec![c(0.0, 0.0); nf * 4];
    for (i, f) in s.sampling_points().iter().enumerate() {
        let z = f.value_imaginary(beta);
        for ch in 0..4 {
            v[i + nf * ch] = (0..3).map(|j| res[j][ch] / (z - xs[j])).sum();
        }
    }
    let v = TypedTensor::from_vec_col_major(vec![nf, 2, 2], v).unwrap();
    let g = s.fit_nd(None, &v, 0).unwrap();
    let rep = mini_pole_dlr_from(&dlr, &g, &MiniPoleDlrParams::new(8, 1e-8)).unwrap();
    assert_eq!(rep.pole_weight.shape(), &[3, 2, 2]);
    let a = rep.pole_weight.host_data().unwrap();
    for j in 0..3 {
        assert!(
            (rep.pole_location[j] - xs[j]).norm() < 1e-6,
            "{:?}",
            rep.pole_location
        );
        for ch in 0..4 {
            assert!((a[j + 3 * ch] - res[j][ch]).norm() < 1e-6);
        }
    }
}

#[test]
fn from_matsubara_with_noise() {
    let (beta, wmax, eta) = (100.0, 1.0, 1e-7);
    let spec = spectrum(wmax);
    let (w, g) = matsubara_data(beta, 1.0, 300, &spec, eta, 12345);
    let rep = mini_pole(&g, &w, &MiniPoleParams::new(1e-6)).unwrap();
    assert_eq!(rep.pole_location.len(), 3, "{:?}", rep.pole_location);
    assert_poles_close(&rep, &spec, 2e-3, 2e-3);

    // Frequencies not in the input, and the negative axis.
    for n in [7_i64, 301, 450, -45] {
        let z = c(0.0, (2 * n + 1) as f64 * PI / beta);
        let got = rep.evaluate(&[z]).unwrap().host_data().unwrap()[0];
        assert!((got - g_exact(&spec, z)).norm() < 1e-3, "n = {n}");
    }
}

#[test]
fn from_matsubara_bosonic_with_noise() {
    let (beta, wmax, eta) = (100.0, 1.0, 1e-7);
    let spec = spectrum(wmax);
    let (w, g) = matsubara_data(beta, 0.0, 300, &spec, eta, 54321);
    let rep = mini_pole(&g, &w, &MiniPoleParams::new(1e-6)).unwrap();
    assert_eq!(rep.pole_location.len(), 3, "{:?}", rep.pole_location);
    assert_poles_close(&rep, &spec, 2e-3, 2e-3);
    for n in [7_i64, 301, -45] {
        let z = c(0.0, (2 * n) as f64 * PI / beta);
        let got = rep.evaluate(&[z]).unwrap().host_data().unwrap()[0];
        assert!((got - g_exact(&spec, z)).norm() < 1e-3, "n = {n}");
    }
    // At ν = 0 the pole and residue errors are amplified by 1/ξ² and 1/ξ of
    // the pole closest to the origin.
    let got = rep.evaluate(&[c(0.0, 0.0)]).unwrap().host_data().unwrap()[0];
    assert!((got - g_exact(&spec, c(0.0, 0.0))).norm() < 1e-2);
}

#[test]
fn invalid_parameters_are_rejected() {
    let dlr = DiscreteLehmannRepresentation::<Fermionic>::new(10.0, 1.0, 1e-8).unwrap();
    let r = dlr.poles().len();
    let g = TypedTensor::from_vec_col_major(vec![r], vec![0.0; r]).unwrap();
    let g1 = TypedTensor::from_vec_col_major(vec![r], vec![1.0; r]).unwrap();
    // Neither err nor M; nmax not above n0; wrong number of coefficients.
    let none = MiniPoleDlrParams {
        err: None,
        ..MiniPoleDlrParams::new(2, 1e-8)
    };
    assert!(mini_pole_dlr_from(&dlr, &g1, &none).is_err());
    let nmax = MiniPoleDlrParams {
        nmax: Some(1.0),
        ..MiniPoleDlrParams::new(2, 1e-8)
    };
    assert!(mini_pole_dlr_from(&dlr, &g, &nmax).is_err());
    let bad = TypedTensor::from_vec_col_major(vec![3], vec![0.0; 3]).unwrap();
    assert!(mini_pole_dlr_from(&dlr, &bad, &MiniPoleDlrParams::new(2, 1e-8)).is_err());
    // Zero coefficients give an empty representation.
    let rep = mini_pole_dlr_from(&dlr, &g, &MiniPoleDlrParams::new(2, 1e-8)).unwrap();
    assert!(rep.pole_location.is_empty());

    // Matsubara input: non-uniform or negative grid, n0 too large, a
    // non-square matrix, symmetry with the constant term.
    let spec = spectrum(1.0);
    let (w, g) = matsubara_data(10.0, 1.0, 40, &spec, 0.0, 1);
    let p = MiniPoleParams::new(1e-8);
    for bad_grid in [
        w.iter().rev().copied().collect::<Vec<_>>(),
        vec![w[0]; w.len()],
        vec![f64::INFINITY; w.len()],
        {
            let mut v = w.clone();
            v[5] = f64::NAN;
            v
        },
    ] {
        assert!(
            matches!(
                mini_pole(&g, &bad_grid, &p),
                Err(crate::error::Error::InvalidParameter { name: "w", .. })
            ),
            "invalid grid accepted: {bad_grid:?}"
        );
    }
    let mut w_bad = w.clone();
    w_bad[5] += 0.01;
    assert!(mini_pole(&g, &w_bad, &p).is_err());
    let w_neg: Vec<f64> = w.iter().map(|x| x - w[1]).collect();
    assert!(mini_pole(&g, &w_neg, &p).is_err());
    assert!(
        mini_pole(
            &g,
            &w,
            &MiniPoleParams {
                n0: N0::Fixed(39),
                ..p.clone()
            }
        )
        .is_err()
    );
    let rect = TypedTensor::from_vec_col_major(vec![40, 2, 3], vec![c(0.0, 0.0); 240]).unwrap();
    assert!(mini_pole(&rect, &w, &p).is_err());
    let sym = MiniPoleParams {
        symmetry: true,
        compute_const: true,
        ..p
    };
    assert!(mini_pole(&g, &w, &sym).is_err());
}

fn assert_c64_bits_eq(lhs: &[C64], rhs: &[C64], ctx: &str) {
    assert_eq!(lhs.len(), rhs.len(), "{ctx}: length mismatch");
    for (i, (&a, &b)) in lhs.iter().zip(rhs).enumerate() {
        assert_eq!(
            (a.re.to_bits(), a.im.to_bits()),
            (b.re.to_bits(), b.im.to_bits()),
            "{ctx}[{i}]: {a:?} != {b:?}"
        );
    }
}

fn assert_minipole_bits_eq(lhs: &MiniPoleResult, rhs: &MiniPoleResult, ctx: &str) {
    assert_c64_bits_eq(
        &lhs.pole_location,
        &rhs.pole_location,
        &format!("{ctx}: pole_location"),
    );
    assert_eq!(
        lhs.pole_weight.shape(),
        rhs.pole_weight.shape(),
        "{ctx}: pole_weight shape"
    );
    assert_c64_bits_eq(
        lhs.pole_weight.host_data().unwrap(),
        rhs.pole_weight.host_data().unwrap(),
        &format!("{ctx}: pole_weight"),
    );
    assert_c64_bits_eq(&lhs.constant, &rhs.constant, &format!("{ctx}: constant"));
    assert_eq!(lhs.h_k.shape(), rhs.h_k.shape(), "{ctx}: h_k shape");
    assert_c64_bits_eq(
        lhs.h_k.host_data().unwrap(),
        rhs.h_k.host_data().unwrap(),
        &format!("{ctx}: h_k"),
    );
    assert_eq!(lhs.n0, rhs.n0, "{ctx}: n0");
    assert_eq!(
        lhs.err_max.map(f64::to_bits),
        rhs.err_max.map(f64::to_bits),
        "{ctx}: err_max"
    );
    assert_eq!(lhs.esprit.m, rhs.esprit.m, "{ctx}: esprit.m");
    assert_eq!(
        lhs.esprit.s.len(),
        rhs.esprit.s.len(),
        "{ctx}: esprit.s len"
    );
    for (i, (&a, &b)) in lhs.esprit.s.iter().zip(&rhs.esprit.s).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{ctx}: esprit.s[{i}]");
    }
    assert_c64_bits_eq(
        &lhs.esprit.gamma,
        &rhs.esprit.gamma,
        &format!("{ctx}: esprit.gamma"),
    );
    assert_c64_bits_eq(
        &lhs.esprit.omega,
        &rhs.esprit.omega,
        &format!("{ctx}: esprit.omega"),
    );
    assert_eq!(
        lhs.esprit.sigma.to_bits(),
        rhs.esprit.sigma.to_bits(),
        "{ctx}: esprit.sigma"
    );
    assert_eq!(
        lhs.esprit.err_max.to_bits(),
        rhs.esprit.err_max.to_bits(),
        "{ctx}: esprit.err_max"
    );
    assert_eq!(
        lhs.esprit.err_ave.to_bits(),
        rhs.esprit.err_ave.to_bits(),
        "{ctx}: esprit.err_ave"
    );
}

/// 2x2 matrix-valued fermionic Matsubara data on `nw` uniform frequencies.
fn matsubara_matrix_data(beta: f64, nw: usize) -> (Vec<f64>, TypedTensor<C64>) {
    let xs = [-0.6, 0.2, 0.75];
    let res: [[C64; 4]; 3] = [
        [c(0.5, 0.0), c(0.1, -0.2), c(0.1, 0.2), c(0.2, 0.0)],
        [c(0.3, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.6, 0.0)],
        [c(0.2, 0.0), c(-0.1, 0.1), c(-0.1, -0.1), c(0.2, 0.0)],
    ];
    let w: Vec<f64> = (0..nw)
        .map(|n| (2.0 * n as f64 + 1.0) * PI / beta)
        .collect();
    let mut g = vec![c(0.0, 0.0); nw * 4];
    for (i, &wi) in w.iter().enumerate() {
        let z = c(0.0, wi);
        for ch in 0..4 {
            g[i + nw * ch] = (0..3).map(|j| res[j][ch] / (z - xs[j])).sum();
        }
    }
    (
        w,
        TypedTensor::from_vec_col_major(vec![nw, 2, 2], g).unwrap(),
    )
}

/// `mini_pole_with_exec` gives bitwise-identical results under `Exec::serial()`,
/// a 1-thread `Exec`, and a 4-thread `Exec` across both non-symmetric and
/// symmetric (both `g_symmetric = false` and `g_symmetric = true`) paths, with
/// work above `PARALLEL_MIN_WORK`.
#[test]
fn test_mini_pole_with_exec_matches_serial_bitwise() {
    use crate::minipole::mini_pole::first_esprits_work;
    use crate::threadteam::{Exec, Pool};
    use sparse_gf_ir_core::parallel::PARALLEL_MIN_WORK;

    let nw = 80;
    let d = 4;
    assert!(
        first_esprits_work(nw, d, true) >= PARALLEL_MIN_WORK,
        "first_esprits_work({nw}, {d}, true) = {} must reach PARALLEL_MIN_WORK ({PARALLEL_MIN_WORK})",
        first_esprits_work(nw, d, true)
    );

    let (w, g) = matsubara_matrix_data(40.0, nw);
    let pool1 = Pool::builder()
        .threads(1)
        .thread_name(|i| format!("mp-t1-{i}"))
        .build()
        .unwrap();
    let pool4 = Pool::builder()
        .threads(4)
        .thread_name(|i| format!("mp-t4-{i}"))
        .build()
        .unwrap();

    let cases = [
        ("generic", MiniPoleParams::new(1e-7)),
        (
            "symmetry-nonsym-g",
            MiniPoleParams {
                symmetry: true,
                g_symmetric: false,
                ..MiniPoleParams::new(1e-7)
            },
        ),
        (
            "symmetry-sym-g",
            MiniPoleParams {
                symmetry: true,
                g_symmetric: true,
                ..MiniPoleParams::new(1e-7)
            },
        ),
    ];

    for (label, params) in cases {
        let serial = mini_pole(&g, &w, &params).unwrap();
        let one = mini_pole_with_exec(&g, &w, &params, Exec::new(&pool1, 1).unwrap()).unwrap();
        let four = mini_pole_with_exec(&g, &w, &params, Exec::new(&pool4, 4).unwrap()).unwrap();
        assert_minipole_bits_eq(&serial, &one, &format!("{label} 1-thread"));
        assert_minipole_bits_eq(&serial, &four, &format!("{label} 4-thread"));
    }
}

/// Default `mini_pole` and 1-thread `Exec` run strictly on the calling thread,
/// while 4-thread `mini_pole_with_exec` actually dispatches tasks onto worker
/// threads of the supplied pool (and never touches any foreign thread).
#[test]
fn test_mini_pole_with_exec_uses_supplied_pool() {
    use crate::minipole::mini_pole::{first_esprits_work, mini_pole_with_exec_inner};
    use crate::threadteam::{Exec, Pool};
    use sparse_gf_ir_core::parallel::PARALLEL_MIN_WORK;
    use std::sync::{Arc, Mutex};

    let nw = 80;
    let d = 4;
    assert!(
        first_esprits_work(nw, d, true) >= PARALLEL_MIN_WORK,
        "first_esprits_work({nw}, {d}, true) = {} must reach PARALLEL_MIN_WORK ({PARALLEL_MIN_WORK})",
        first_esprits_work(nw, d, true)
    );

    let (w, g) = matsubara_matrix_data(40.0, nw);
    let params = MiniPoleParams::new(1e-7);
    let caller = std::thread::current().id();

    let record = |seen: &Arc<Mutex<Vec<(std::thread::ThreadId, Option<String>)>>>| {
        let cur = std::thread::current();
        seen.lock()
            .unwrap()
            .push((cur.id(), cur.name().map(str::to_owned)));
    };

    // Serial token runs strictly on the calling thread.
    let seen_serial = Arc::new(Mutex::new(Vec::new()));
    let serial =
        mini_pole_with_exec_inner(&g, &w, &params, Exec::serial(), &|| record(&seen_serial))
            .unwrap();
    let serial_records = seen_serial.lock().unwrap();
    assert!(!serial_records.is_empty());
    assert!(
        serial_records.iter().all(|(id, _)| *id == caller),
        "Exec::serial ran outside calling thread"
    );

    // Budget-1 token also runs strictly on the calling thread.
    let pool1 = Pool::builder()
        .threads(1)
        .thread_name(|i| format!("mp-iso-b1-{i}"))
        .build()
        .unwrap();
    let seen_b1 = Arc::new(Mutex::new(Vec::new()));
    let one = mini_pole_with_exec_inner(&g, &w, &params, Exec::new(&pool1, 1).unwrap(), &|| {
        record(&seen_b1)
    })
    .unwrap();
    assert_minipole_bits_eq(&serial, &one, "pool isolation 1-thread");
    let b1_records = seen_b1.lock().unwrap();
    assert!(!b1_records.is_empty());
    assert!(
        b1_records.iter().all(|(id, _)| *id == caller),
        "1-thread Exec ran outside calling thread"
    );

    // 4-thread token must actually dispatch tasks onto `mp-iso-*` workers and
    // never onto any foreign pool thread.
    let pool4 = Pool::builder()
        .threads(4)
        .thread_name(|i| format!("mp-iso-{i}"))
        .build()
        .unwrap();
    let seen_pool = Arc::new(Mutex::new(Vec::new()));
    let four = mini_pole_with_exec_inner(&g, &w, &params, Exec::new(&pool4, 4).unwrap(), &|| {
        record(&seen_pool)
    })
    .unwrap();
    assert_minipole_bits_eq(&serial, &four, "pool isolation 4-thread");
    let pool_records = seen_pool.lock().unwrap();
    assert!(!pool_records.is_empty());
    assert!(
        pool_records
            .iter()
            .any(|(_, name)| name.as_deref().is_some_and(|n| n.starts_with("mp-iso-"))),
        "mini_pole_with_exec never dispatched work to a mp-iso-* worker"
    );
    assert!(
        pool_records
            .iter()
            .all(|(id, name)| *id == caller
                || name.as_deref().is_some_and(|n| n.starts_with("mp-iso-"))),
        "mini_pole_with_exec ran on an unexpected thread"
    );
}

/// `mini_pole_dlr_with_engine` and `mini_pole_dlr_from_with_engine` match the
/// default serial entry points bitwise across reused serial, 1-thread,
/// 4-thread, and `CpuEngine::with_lanes` engines (verifying lane dispatch onto
/// the supplied pool's worker threads).
#[test]
fn test_mini_pole_dlr_with_engine_matches_serial_bitwise() {
    use tenferro_cpu::{BufferPool, CpuEngine, Pool};

    let (beta, wmax) = (50.0, 2.0);
    let dlr = DiscreteLehmannRepresentation::<Fermionic>::new(beta, wmax, 1e-12).unwrap();
    let spec = spectrum(wmax);
    let g = dlr_coeffs(&dlr, &spec);
    let params = MiniPoleDlrParams::new(5, 1e-8);

    let ref_from = mini_pole_dlr_from(&dlr, &g, &params).unwrap();

    // Build explicit residue tensor `al` for `mini_pole_dlr` as well.
    let r = dlr.poles().len();
    let weights = dlr.pole_weights();
    let al_data: Vec<C64> = g
        .host_data()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, &v)| v * weights[i % r])
        .collect();
    let al = TypedTensor::from_vec_col_major(vec![r], al_data).unwrap();
    let ref_direct = mini_pole_dlr(&al, dlr.poles(), beta, &params).unwrap();
    assert_minipole_bits_eq(&ref_from, &ref_direct, "from vs direct serial");

    let pool1 = Pool::builder()
        .threads(1)
        .thread_name(|i| format!("mpdlr-t1-{i}"))
        .build()
        .unwrap();
    let pool4 = Pool::builder()
        .threads(4)
        .thread_name(|i| format!("mpdlr-t4-{i}"))
        .build()
        .unwrap();

    for (label, mut engine) in [
        ("reused-serial", CpuEngine::serial()),
        ("1-thread", CpuEngine::new(pool1)),
        ("4-thread", CpuEngine::new(pool4)),
    ] {
        let got_from = mini_pole_dlr_from_with_engine(&dlr, &g, &params, &mut engine).unwrap();
        let got_direct =
            mini_pole_dlr_with_engine(&al, dlr.poles(), beta, &params, &mut engine).unwrap();
        assert_minipole_bits_eq(&ref_from, &got_from, &format!("from {label}"));
        assert_minipole_bits_eq(&ref_direct, &got_direct, &format!("direct {label}"));
    }

    let caller = std::thread::current().id();
    let lane_pool = Pool::builder()
        .threads(4)
        .thread_name(|i| format!("mpdlr-lane-{i}"))
        .build()
        .unwrap();
    let mut lane_engine = CpuEngine::new(lane_pool);
    let mut pools = [
        BufferPool::new(),
        BufferPool::new(),
        BufferPool::new(),
        BufferPool::new(),
    ];
    let out = lane_engine
        .with_lanes(&[1, 1, 1, 1], &mut pools, |idx, lane| {
            let cur = std::thread::current();
            let info = (cur.id(), cur.name().map(str::to_owned));
            let res = if idx % 2 == 0 {
                mini_pole_dlr_from_with_engine(&dlr, &g, &params, lane).unwrap()
            } else {
                mini_pole_dlr_with_engine(&al, dlr.poles(), beta, &params, lane).unwrap()
            };
            (info, res)
        })
        .unwrap();
    assert!(
        out.iter().any(|((_, name), _)| name
            .as_deref()
            .is_some_and(|n| n.starts_with("mpdlr-lane-"))),
        "CpuEngine::with_lanes never ran mini_pole_dlr on a mpdlr-lane-* worker"
    );
    assert!(
        out.iter().all(|((id, name), _)| *id == caller
            || name
                .as_deref()
                .is_some_and(|n| n.starts_with("mpdlr-lane-"))),
        "CpuEngine::with_lanes ran on an unexpected thread"
    );
    for (idx, (_, got)) in out.iter().enumerate() {
        assert_minipole_bits_eq(&ref_from, got, &format!("lane[{idx}]"));
    }
}
