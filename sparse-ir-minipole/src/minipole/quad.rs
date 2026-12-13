//! Oscillatory quadrature for the contour integrals.
//!
//! The reference evaluates `∫_a^b f(θ) sin(ωθ) dθ` and the cosine
//! counterpart with QUADPACK's QAWO (`scipy.integrate.quad` with
//! `weight="sin"/"cos"`) to `epsabs = epsrel = err`. Here `f` is smooth
//! (an exponential sum, or a sum of poles off the contour), and composite
//! Gauss–Legendre quadrature with doubling of the number of panels until two
//! successive results agree to that tolerance is used instead.

use crate::error::{Error, Result};
use num_complex::Complex;
use std::sync::OnceLock;

type C64 = Complex<f64>;

const ORDER: usize = 32;
const MAX_PANELS: usize = 1 << 16;

/// Gauss–Legendre nodes and weights of order [`ORDER`] on `[-1, 1]`.
fn gauss_legendre() -> &'static (Vec<f64>, Vec<f64>) {
    static RULE: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    RULE.get_or_init(|| {
        let n = ORDER;
        let mut x = vec![0.0; n];
        let mut w = vec![0.0; n];
        for i in 0..n.div_ceil(2) {
            let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 0.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, z);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
                let dz = p1 / dp;
                z -= dz;
                if dz.abs() < 1e-16 {
                    break;
                }
            }
            x[i] = -z;
            x[n - 1 - i] = z;
            let wi = 2.0 / ((1.0 - z * z) * dp * dp);
            w[i] = wi;
            w[n - 1 - i] = wi;
        }
        (x, w)
    })
}

fn composite(f: &dyn Fn(f64) -> C64, a: f64, b: f64, panels: usize) -> C64 {
    let (x, w) = gauss_legendre();
    let h = (b - a) / panels as f64;
    let mut sum = C64::new(0.0, 0.0);
    for p in 0..panels {
        let mid = a + (p as f64 + 0.5) * h;
        let mut s = C64::new(0.0, 0.0);
        for (xi, wi) in x.iter().zip(w) {
            s += f(mid + 0.5 * h * xi) * *wi;
        }
        sum += s * (0.5 * h);
    }
    sum
}

/// `∫_a^b f(θ) sin(ωθ) dθ` (`sine = true`) or `∫_a^b f(θ) cos(ωθ) dθ`, to
/// the absolute or relative tolerance `eps`.
///
/// # Errors
///
/// [`Error::DecompositionFailed`] if doubling the panels up to [`MAX_PANELS`]
/// does not meet `eps` or yields a non-finite estimate.
pub(crate) fn oscillatory(
    f: &dyn Fn(f64) -> C64,
    a: f64,
    b: f64,
    omega: f64,
    sine: bool,
    eps: f64,
) -> Result<C64> {
    oscillatory_with_max_panels(f, a, b, omega, sine, eps, MAX_PANELS)
}

fn oscillatory_with_max_panels(
    f: &dyn Fn(f64) -> C64,
    a: f64,
    b: f64,
    omega: f64,
    sine: bool,
    eps: f64,
    max_panels: usize,
) -> Result<C64> {
    let g = |t: f64| {
        let wt = if sine {
            (omega * t).sin()
        } else {
            (omega * t).cos()
        };
        f(t) * wt
    };
    let mut panels = ((omega * (b - a) / std::f64::consts::PI).ceil() as usize).max(1);
    let mut prev = composite(&g, a, b, panels);
    let mut last_diff = f64::NAN;
    let mut last_tol = f64::NAN;
    while panels < max_panels {
        panels = panels.saturating_mul(2).min(max_panels);
        let next = composite(&g, a, b, panels);
        let diff = (next - prev).norm();
        let tol = eps.max(eps * next.norm());
        if next.re.is_finite() && next.im.is_finite() && diff <= tol {
            return Ok(next);
        }
        last_diff = diff;
        last_tol = tol;
        prev = next;
    }
    Err(Error::DecompositionFailed {
        reason: format!(
            "oscillatory quadrature on [{a}, {b}] with omega = {omega} did not converge \
             within {max_panels} panels (last change {last_diff:e}, tolerance {last_tol:e})"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn oscillatory_converges_on_smooth_integrand() {
        // ∫_0^π e^θ sin(3θ) dθ = 3 (e^π + 1) / 10
        let f = |t: f64| C64::new(t.exp(), 0.0);
        let got = oscillatory(&f, 0.0, PI, 3.0, true, 1e-12).unwrap();
        let exact = 3.0 * (PI.exp() + 1.0) / 10.0;
        assert!((got.re - exact).abs() < 1e-12, "got {got}, exact {exact}");
        assert!(got.im.abs() < 1e-15);
    }

    #[test]
    fn oscillatory_reports_non_convergence() {
        // Step discontinuity at an irrational point never converges to 1e-12
        // within a small panel budget.
        let step = |t: f64| C64::new(if t < 1.0_f64.sqrt() { 0.0 } else { 1.0 }, 0.0);
        let err = oscillatory_with_max_panels(&step, 0.0, PI, 1.0, false, 1e-12, 8).unwrap_err();
        assert!(
            matches!(err, Error::DecompositionFailed { ref reason } if reason.contains("did not converge")),
            "{err:?}"
        );

        // Non-finite integrand also fails instead of silently returning NaN.
        let nan_f = |_: f64| C64::new(f64::NAN, 0.0);
        let err = oscillatory_with_max_panels(&nan_f, 0.0, PI, 1.0, true, 1e-6, 4).unwrap_err();
        assert!(matches!(err, Error::DecompositionFailed { .. }), "{err:?}");
    }
}
