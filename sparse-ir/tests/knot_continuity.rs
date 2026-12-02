//! Regression test for issue #384: the `f64` SVE of the IR kernels must be
//! continuous at the piecewise Legendre knots.
//!
//! The singular functions of a continuous kernel are continuous.  When the
//! SVE runs in `f64`, the rounding error of the SVD used to make the two
//! one-sided limits at a knot differ by up to ~`1e-8`, which adaptive
//! (dyadic) methods see as a discontinuity.  The fit now projects the
//! coefficients onto the C0-continuous piecewise polynomials; the
//! double-double fit is unchanged and already within the bound below.

use sparse_ir::matrix::Mat;
use sparse_ir::tsvd::compute_svd_dtensor;
use sparse_ir::{
    Bosonic, CustomNumeric, Df64, Fermionic, FiniteTempBasis, LogisticKernel,
    PiecewiseLegendrePoly, TworkType, compute_sve,
};

/// One SVE to check.  `s_ref` is the published singular values of the
/// `f64` SVE before the continuity fix; the fix changes no singular value.
struct Case {
    beta: f64,
    eps: f64,
    size: usize,
    knots: usize,
    s_ref: &'static [f64],
}

const CASES: &[Case] = &[
    Case {
        beta: 10.0,
        eps: 1e-6,
        size: 17,
        knots: 51,
        s_ref: &[
            1.41088394515003301e0,
            1.15393434385211990e0,
            6.89236434816880572e-1,
            4.16262780495969764e-1,
            2.23352509057022697e-1,
            1.15223330543444025e-1,
            5.62198798011566345e-2,
            2.62094543084927939e-2,
            1.16772512087197286e-2,
            4.98097277615106113e-3,
            2.03589586665729218e-3,
            7.97986804228691007e-4,
            3.00124859990963725e-4,
            1.08371868594826499e-4,
            3.75899357949738955e-5,
            1.25314176273475644e-5,
            4.01738190436129033e-6,
        ],
    },
    Case {
        beta: 10.0,
        eps: 1e-8,
        size: 21,
        knots: 51,
        s_ref: &[
            1.41088394515003301e0,
            1.15393434385211990e0,
            6.89236434816880572e-1,
            4.16262780495969764e-1,
            2.23352509057022697e-1,
            1.15223330543444025e-1,
            5.62198798011566345e-2,
            2.62094543084927939e-2,
            1.16772512087197286e-2,
            4.98097277615106113e-3,
            2.03589586665729218e-3,
            7.97986804228691007e-4,
            3.00124859990963725e-4,
            1.08371868594826499e-4,
            3.75899357949738955e-5,
            1.25314176273475644e-5,
            4.01738190436129033e-6,
            1.23923033082884698e-6,
            3.68036567960434029e-7,
            1.05301871759218561e-7,
            2.90452098622005645e-8,
        ],
    },
    Case {
        beta: 40.0,
        eps: 1e-8,
        size: 31,
        knots: 71,
        s_ref: &[
            1.48924537203778518e0,
            1.31136345014082445e0,
            8.90854704431852884e-1,
            6.40580462116008276e-1,
            4.11520782089674464e-1,
            2.65417295606317938e-1,
            1.64519245932121222e-1,
            1.00531083804460991e-1,
            6.01448829252414843e-2,
            3.54059505729602958e-2,
            2.05034193399246424e-2,
            1.16953580166948012e-2,
            6.57432998952622166e-3,
            3.64415962609900262e-3,
            1.99267818922615678e-3,
            1.07531852792167775e-3,
            5.72844303630546466e-4,
            3.01340042807608354e-4,
            1.56568091307016414e-4,
            8.03652671072327694e-5,
            4.07599790578646004e-5,
            2.04301928335898816e-5,
            1.01215871606808279e-5,
            4.95701634335794408e-6,
            2.40015757364636285e-6,
            1.14908945598772905e-6,
            5.44007852014886712e-7,
            2.54702027978882485e-7,
            1.17942621018336663e-7,
            5.40197400016771449e-8,
            2.44741197826811307e-8,
        ],
    },
    Case {
        beta: 160.0,
        eps: 1e-8,
        size: 42,
        knots: 89,
        s_ref: &[
            1.54385427851571744e0,
            1.41547913081190835e0,
            1.03868822005157324e0,
            8.21427861193521514e-1,
            5.78559720407877287e-1,
            4.18762666203306599e-1,
            2.90355153854640113e-1,
            2.01560419267818286e-1,
            1.37459026854074795e-1,
            9.31661913634605626e-2,
            6.25019237823603302e-2,
            4.16275019762232176e-2,
            2.75094478333433659e-2,
            1.80549063040117801e-2,
            1.17701505302847363e-2,
            7.62457487490712620e-3,
            4.90899373849690377e-3,
            3.14209978093512015e-3,
            1.99978412956039941e-3,
            1.26579054106112920e-3,
            7.96941061437670285e-4,
            4.99160517423786337e-4,
            3.11072660908736395e-4,
            1.92905280146733662e-4,
            1.19051727081292413e-4,
            7.31276250944886964e-5,
            4.47118794948004597e-5,
            2.72143893867546251e-5,
            1.64908992232437890e-5,
            9.94932540140784965e-6,
            5.97692516435320397e-6,
            3.57541350938095337e-6,
            2.12993641150077496e-6,
            1.26364453399290805e-6,
            7.46664814660777214e-7,
            4.39432462470372744e-7,
            2.57600229932393659e-7,
            1.50421130408307748e-7,
            8.74983214056293151e-8,
            5.07034686753661937e-8,
            2.92712046055026538e-8,
            1.68354819061207772e-8,
        ],
    },
];

/// The next `f64` after `x`, i.e. a point on the right of a knot
fn next_up(x: f64) -> f64 {
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

/// Assert that every interior knot of every polynomial has matching
/// one-sided limits
fn assert_continuous(polys: &[PiecewiseLegendrePoly], tol: f64, label: &str) {
    for (l, p) in polys.iter().enumerate() {
        let knots = p.knots();
        for &k in &knots[1..knots.len() - 1] {
            let left = p.evaluate(k);
            let right = p.evaluate(next_up(k));
            assert!(
                (right - left).abs() <= tol,
                "{label}: u/v[{l}] jumps by {:.3e} at knot {k:.16e} \
                 (left {left:.16e}, right {right:.16e}, tolerance {tol:.1e})",
                (right - left).abs(),
            );
        }
    }
}

#[test]
fn f64_sve_is_continuous_at_the_knots() {
    for case in CASES {
        let lambda = case.beta * 5.0;
        let kernel = LogisticKernel::new(lambda).unwrap();
        let label = format!("beta={}, eps={:e}", case.beta, case.eps);
        // The jump bound scales with the requested accuracy: it is `0.1 eps`
        // (1e-9 at eps = 1e-8), while the old f64 jumps were 5e-9 to 7e-9.
        let tol = 0.1 * case.eps;

        for twork in [TworkType::Float64, TworkType::Float64X2] {
            let sve = compute_sve(kernel, Some(case.eps), None, None, twork).unwrap();
            let basis = FiniteTempBasis::<_, Fermionic>::from_sve_result(
                kernel,
                case.beta,
                sve,
                Some(case.eps),
                None,
            )
            .unwrap();

            // Fixed inputs: the basis size and the knot layout do not move.
            assert_eq!(basis.size(), case.size, "{label}, {twork:?}: basis size");
            assert_eq!(
                basis.u().polys()[0].knots().len(),
                case.knots,
                "{label}, {twork:?}: knots"
            );
            assert_eq!(basis.s().len(), case.size, "{label}, {twork:?}: s length");

            // The continuity fix changes no singular value.
            let s_tol = case.eps * case.s_ref[0];
            for (i, (s, s_ref)) in basis.s().iter().zip(case.s_ref).enumerate() {
                assert!(
                    (s - s_ref).abs() <= s_tol,
                    "{label}, {twork:?}: s[{i}] = {s:.17e}, reference {s_ref:.17e}"
                );
            }

            assert_continuous(basis.u().polys(), tol, &format!("{label}, {twork:?}, u"));
            assert_continuous(basis.v().polys(), tol, &format!("{label}, {twork:?}, v"));
        }
    }
}

/// A forced `f64` SVE whose requested epsilon is below the f64 floor.
///
/// The SVE runs at its safe `f64` epsilon (1e-8), but the basis truncates at
/// the requested 1e-10 and keeps 52 modes.  Only the 43 modes of the
/// working-accuracy rank are corrected for continuity; the higher modes keep
/// the unconstrained fit, so the default Matsubara points and the condition
/// number of the sampling matrix stay exactly at their pre-fix values.
#[test]
fn f64_mixed_case_keeps_pre_fix_sampling() {
    const POS: &[i64] = &[
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 22, 28, 34, 42, 50, 62, 76, 94, 118, 146, 184, 234, 306,
        414, 604, 1034, 3144,
    ];
    const FULL: &[i64] = &[
        -3144, -1034, -604, -414, -306, -234, -184, -146, -118, -94, -76, -62, -50, -42, -34, -28,
        -22, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 22, 28,
        34, 42, 50, 62, 76, 94, 118, 146, 184, 234, 306, 414, 604, 1034, 3144,
    ];

    let beta = 1000.0;
    let eps = 1e-10;
    let kernel = LogisticKernel::new(beta).unwrap();
    let sve = compute_sve(kernel, Some(eps), None, None, TworkType::Float64).unwrap();
    assert_eq!(sve.s().len(), 73, "SVE modes at the safe f64 epsilon");

    let basis =
        FiniteTempBasis::<_, Bosonic>::from_sve_result(kernel, beta, sve, Some(eps), None).unwrap();
    assert_eq!(basis.size(), 52, "basis size");

    let pos = basis.default_matsubara_sampling_points_i64(true).unwrap();
    let full = basis.default_matsubara_sampling_points_i64(false).unwrap();
    assert_eq!(pos.as_slice(), POS, "positive Matsubara points");
    assert_eq!(full.as_slice(), FULL, "full Matsubara points");

    // The f64 SVE rank that `enforce_c0_continuity` corrects: 43 modes.
    let s0 = basis.s()[0];
    let retained = basis.s().iter().take_while(|&&s| s >= 1e-8 * s0).count();
    assert_eq!(retained, 43, "f64 working-accuracy rank");
    assert_continuous(
        &basis.u().polys()[..retained],
        0.1 * eps,
        "mixed case, f64 rank, u",
    );
    assert_continuous(
        &basis.v().polys()[..retained],
        0.1 * eps,
        "mixed case, f64 rank, v",
    );

    // The Df64 oracle of the sampling matrix, as in the C API test.
    let l = basis.size();
    let mut a = vec![0.0; 2 * pos.len() * l];
    for (i, n) in pos.iter().enumerate() {
        for j in 0..l {
            let z = basis.uhat()[j].evaluate_at_n(*n).unwrap();
            a[i * l + j] = z.re;
            a[(pos.len() + i) * l + j] = z.im;
        }
    }
    let matrix = Mat::<Df64>::from_fn([2 * pos.len(), l], |idx| Df64::from(a[idx[0] * l + idx[1]]));
    let (_, sv, _) = compute_svd_dtensor(&matrix).unwrap();
    assert_eq!(sv.len(), 52, "oracle rank");
    let cond = (sv[0] / sv[sv.len() - 1]).to_f64();
    let cond_ref = 7.94321471934367764e1;
    assert!(
        (cond - cond_ref).abs() <= 1e-12 * cond_ref,
        "condition number {cond:.17e}, pre-fix reference {cond_ref:.17e}"
    );
}
