//! Kernel implementations for SparseIR
//!
//! This module provides kernel implementations for analytical continuation in quantum many-body physics.
//! The kernels are used in Fredholm integral equations of the first kind.
//!
//! u(x) = integral of K(x, y) v(y) dy
//!
//! where x ∈ [xmin, xmax] and y ∈ [ymin, ymax].
//!
//! In general, the kernel is applied to a scaled spectral function rho'(y) as:
//!
//! integral of K(x, y) rho'(y) dy,
//!
//! where ρ'(y) = ρ(y)/w(y) and w is the kernel's regularizer (see
//! [`KernelProperties::regularizer`]): it transforms the original spectral
//! function ρ(y) into the scaled version ρ'(y) used in the integral equation.
//!
//! The traits of a kernel's values and of its SVE come from `sparse-gf-sve`,
//! re-exported here; [`KernelProperties`], [`CentrosymmKernel`] and
//! [`BasisKernel`] add the physical properties.

use crate::error::{Error, require_finite, require_positive_finite};
use crate::numeric::CustomNumeric;
use crate::traits::{Statistics, StatisticsType};
use std::fmt::Debug;

pub use sparse_gf_sve::kernel::{
    AbstractKernel, ExpandableKernel, ReducedKernel, SVEHints, SVEKernel, SymmetryType,
};

/// Trait for centrosymmetric kernels
///
/// Centrosymmetric kernels satisfy K(x, y) = K(-x, -y) on a symmetric domain
/// and can be decomposed into even and odd components for efficient
/// computation ([`ReducedKernel::compute_reduced`]).
pub trait CentrosymmKernel: ReducedKernel {
    /// Get the cutoff parameter Λ (lambda)
    fn lambda(&self) -> f64;
}

/// Kernel of a finite-temperature basis: the kernels that
/// [`FiniteTempBasis`] accepts
///
/// Implemented for every [`CentrosymmKernel`], whose SVE is
/// block-diagonalized into the even and odd reduced kernels, and for
/// [`LogisticKernelWindowed`]. Other kernels implement
/// [`BasisKernel::kernel_lambda`] and [`ExpandableKernel`] (no methods);
/// their SVE is taken over the full domain `[xmin, xmax] × [ymin, ymax]` and
/// their singular functions have no definite parity.
///
/// [`FiniteTempBasis`]: crate::basis::FiniteTempBasis
pub trait BasisKernel: ExpandableKernel + KernelProperties {
    /// The cutoff parameter Λ = β·wmax ([`CentrosymmKernel::lambda`] for a
    /// centrosymmetric kernel; named apart from it so that both traits can
    /// be in scope)
    fn kernel_lambda(&self) -> f64;

    /// Inverse temperature β fixed when the kernel was constructed, if any.
    ///
    /// Dimensionless kernels return `None`. Kernels built from physical
    /// parameters (such as [`LogisticKernelWindowed::from_physical`]) return
    /// `Some(beta)`, and
    /// [`FiniteTempBasis::new`](crate::basis::FiniteTempBasis::new) /
    /// [`FiniteTempBasis::from_sve_result`](crate::basis::FiniteTempBasis::from_sve_result)
    /// reject a different `beta`.
    fn fixed_beta(&self) -> Option<f64> {
        None
    }
}

impl<K> BasisKernel for K
where
    K: CentrosymmKernel + KernelProperties + Clone + 'static,
{
    fn kernel_lambda(&self) -> f64 {
        CentrosymmKernel::lambda(self)
    }
}

/// Logistic kernel for fermionic and bosonic analytical continuation
///
/// For bosons the spectral function is divided by the regularizer tanh(βω/2).
///
/// This kernel implements K(x, y) = exp(-Λy(x + 1)/2)/(1 + exp(-Λy))
/// where x ∈ [-1, 1] and y ∈ [-1, 1]
#[derive(Debug, Clone, Copy)]
pub struct LogisticKernel {
    lambda: f64,
}

impl LogisticKernel {
    /// Create a new logistic kernel with the given cutoff parameter
    ///
    /// # Arguments
    /// * `lambda` - Kernel cutoff Λ = β ωmax, positive and finite. The SVE
    ///   grid, and the memory it needs, grows with Λ.
    ///
    /// # Errors
    /// [`Error::InvalidParameter`] if `lambda` is not positive and finite
    pub fn new(lambda: f64) -> Result<Self, Error> {
        require_positive_finite("lambda", lambda)?;
        Ok(Self { lambda })
    }

    /// Get the cutoff parameter
    pub fn lambda(&self) -> f64 {
        self.lambda
    }
}

impl SVEKernel for LogisticKernel {
    type SVEHintsType<T>
        = LogisticSVEHints<T>
    where
        T: Copy + Debug + Send + Sync + CustomNumeric + 'static;

    fn xmax(&self) -> f64 {
        1.0
    }
    fn ymax(&self) -> f64 {
        1.0
    }

    fn sve_hints<T>(&self, epsilon: f64) -> Self::SVEHintsType<T>
    where
        T: Copy + Debug + Send + Sync + CustomNumeric + 'static,
    {
        LogisticSVEHints::new(*self, epsilon)
    }
}

pub fn compute_logistic_kernel<T: CustomNumeric>(lambda: f64, x: T, y: T) -> T {
    let x_plus: T = T::from_f64_unchecked(1.0) + x;
    let x_minus: T = T::from_f64_unchecked(1.0) - x;

    let u_plus: T = T::from_f64_unchecked(0.5) * x_plus;
    let u_minus: T = T::from_f64_unchecked(0.5) * x_minus;
    let v: T = T::from_f64_unchecked(lambda) * y;

    let mabs_v: T = -v.abs();
    let numerator: T = if v >= T::from_f64_unchecked(0.0) {
        (u_plus * mabs_v).exp()
    } else {
        (u_minus * mabs_v).exp()
    };
    let denominator: T = T::from_f64_unchecked(1.0) + mabs_v.exp();
    numerator / denominator
}

fn compute_logistic_kernel_reduced_odd<T: CustomNumeric>(lambda: f64, x: T, y: T) -> T {
    // For x * y around 0, antisymmetrization introduces cancellation, which
    // reduces the relative precision. To combat this, we replace the
    // values with the explicit form
    let v_half: T = T::from_f64_unchecked(lambda * 0.5) * y;
    // Use direct comparison to match C++ implementation (avoid precision loss from to_f64())
    let xy_small: bool = x * v_half < T::from_f64_unchecked(1.0);
    let cosh_finite: bool = v_half < T::from_f64_unchecked(85.0);
    if xy_small && cosh_finite {
        -(v_half * x).sinh() / v_half.cosh()
    } else {
        let k_plus = compute_logistic_kernel(lambda, x, y);
        let k_minus = compute_logistic_kernel(lambda, x, -y);
        k_plus - k_minus
    }
}

impl AbstractKernel for LogisticKernel {
    fn compute<T: CustomNumeric + Copy + Debug>(&self, x: T, y: T) -> T {
        compute_logistic_kernel(self.lambda, x, y)
    }
}

impl ReducedKernel for LogisticKernel {
    fn compute_reduced<T: CustomNumeric + Copy + Debug>(
        &self,
        x: T,
        y: T,
        symmetry: SymmetryType,
    ) -> T {
        match symmetry {
            SymmetryType::Even => self.compute(x, y) + self.compute(x, -y),
            SymmetryType::Odd => compute_logistic_kernel_reduced_odd(self.lambda, x, y),
        }
    }
}

impl CentrosymmKernel for LogisticKernel {
    fn lambda(&self) -> f64 {
        self.lambda
    }
}

/// Logistic kernel restricted to an asymmetric frequency window
///
/// The kernel formula is that of [`LogisticKernel`]; the non-centrosymmetry
/// comes solely from restricting the y (= ω/wmax) domain to `[ymin, ymax]`
/// with `ymin < ymax` and `max(|ymin|, |ymax|) == 1`, so that
/// Λ = β·wmax with wmax = max(|ωmin|, |ωmax|). The window need not contain
/// 0: a one-sided window such as `[0, ωmax]` is accepted. Its SVE goes through the
/// full-domain strategy, and its singular functions have no definite parity.
#[derive(Debug, Clone, Copy)]
pub struct LogisticKernelWindowed {
    /// The kernel on the symmetric domain, whose formula this one shares
    logistic: LogisticKernel,
    /// Inverse temperature β passed to [`Self::from_physical`]
    beta: f64,
    ymin: f64,
    ymax: f64,
}

impl LogisticKernelWindowed {
    /// Create the kernel for inverse temperature `beta` and the frequency
    /// window `[omega_min, omega_max]`
    ///
    /// Keeps `beta` so that [`FiniteTempBasis::new`](crate::basis::FiniteTempBasis::new)
    /// and [`FiniteTempBasis::from_sve_result`](crate::basis::FiniteTempBasis::from_sve_result)
    /// reject a mismatched inverse temperature instead of silently rescaling
    /// the frequency window.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] if `beta` is not positive and finite, or
    /// `omega_min` and `omega_max` are not finite with `omega_min < omega_max`
    pub fn from_physical(beta: f64, omega_min: f64, omega_max: f64) -> Result<Self, Error> {
        require_positive_finite("beta", beta)?;
        require_finite("omega_min", omega_min)?;
        require_finite("omega_max", omega_max)?;
        if omega_min >= omega_max {
            return Err(Error::InvalidParameter {
                name: "omega_min",
                value: format!("{omega_min:?}"),
                reason: format!("must be less than omega_max = {omega_max:?}"),
            });
        }
        let wmax = omega_max.abs().max(omega_min.abs());
        let lambda = beta * wmax;
        require_positive_finite("beta * max(|omega_min|, |omega_max|)", lambda)?;
        Ok(Self {
            logistic: LogisticKernel { lambda },
            beta,
            ymin: omega_min / wmax,
            ymax: omega_max / wmax,
        })
    }

    /// Get the cutoff parameter Λ = β·wmax with wmax = max(|ωmin|, |ωmax|)
    pub fn lambda(&self) -> f64 {
        self.logistic.lambda
    }

    /// Get the inverse temperature β passed to [`Self::from_physical`]
    pub fn beta(&self) -> f64 {
        self.beta
    }
}

impl SVEKernel for LogisticKernelWindowed {
    type SVEHintsType<T>
        = LogisticWindowedSVEHints<T>
    where
        T: Copy + Debug + Send + Sync + CustomNumeric + 'static;

    fn xmax(&self) -> f64 {
        1.0
    }

    fn ymax(&self) -> f64 {
        self.ymax
    }

    fn ymin(&self) -> f64 {
        self.ymin
    }

    fn sve_hints<T>(&self, epsilon: f64) -> Self::SVEHintsType<T>
    where
        T: Copy + Debug + Send + Sync + CustomNumeric + 'static,
    {
        LogisticWindowedSVEHints {
            inner: LogisticSVEHints::new(self.logistic, epsilon),
            ymin: self.ymin,
            ymax: self.ymax,
        }
    }
}

impl AbstractKernel for LogisticKernelWindowed {
    fn compute<T: CustomNumeric + Copy + Debug>(&self, x: T, y: T) -> T {
        self.logistic.compute(x, y)
    }
}

impl ExpandableKernel for LogisticKernelWindowed {}

impl BasisKernel for LogisticKernelWindowed {
    fn kernel_lambda(&self) -> f64 {
        self.lambda()
    }

    fn fixed_beta(&self) -> Option<f64> {
        Some(self.beta)
    }
}

/// SVE hints for [`LogisticKernelWindowed`] on its full domain
///
/// The segments of [`LogisticSVEHints`] on [0, 1] (x) and [0, 1] (y), mirrored
/// onto [-1, 1]. In y, for a window that contains 0 in its interior, the two
/// halves are scaled onto [ymin, 0] and [0, ymax]; for a one-sided window, the
/// segments of [-1, 1] that lie inside it are kept, between its ends.
#[derive(Debug, Clone)]
pub struct LogisticWindowedSVEHints<T> {
    inner: LogisticSVEHints<T>,
    ymin: f64,
    ymax: f64,
}

impl<T> SVEHints<T> for LogisticWindowedSVEHints<T>
where
    T: Copy + Debug + Send + Sync + CustomNumeric,
{
    fn segments_x(&self) -> Vec<T> {
        self.inner.segments_x()
    }

    fn segments_y(&self) -> Vec<T> {
        let half = self.inner.half_segments_y();
        let (ymin, ymax) = (
            T::from_f64_unchecked(self.ymin),
            T::from_f64_unchecked(self.ymax),
        );
        if self.ymin < 0.0 && 0.0 < self.ymax {
            // [0, s1, ..., 1] -> [ymin, ..., ymin s1, 0, ymax s1, ..., ymax]
            let negative = half
                .iter()
                .rev()
                .filter(|&&s| s > T::zero())
                .map(|&s| s * ymin);
            negative.chain(half.iter().map(|&s| s * ymax)).collect()
        } else {
            // [-1, ..., 1] -> [ymin, (its points strictly inside), ymax]
            let full = crate::sve::mirror_segments_to_full_domain(&half);
            let inside = full.into_iter().filter(|&s| ymin < s && s < ymax);
            std::iter::once(ymin)
                .chain(inside)
                .chain(std::iter::once(ymax))
                .collect()
        }
    }

    fn nsvals(&self) -> usize {
        self.inner.nsvals()
    }

    fn ngauss(&self) -> usize {
        self.inner.ngauss()
    }
}

/// SVE hints for LogisticKernel
#[derive(Debug, Clone)]
pub struct LogisticSVEHints<T> {
    kernel: LogisticKernel,
    epsilon: f64,
    _phantom: std::marker::PhantomData<T>,
}

impl<T> LogisticSVEHints<T>
where
    T: Copy + Debug + Send + Sync,
{
    pub fn new(kernel: LogisticKernel, epsilon: f64) -> Self {
        Self {
            kernel,
            epsilon,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<T> LogisticSVEHints<T>
where
    T: Copy + Debug + Send + Sync + CustomNumeric,
{
    /// The boundaries on [0, 1] of x, the half domain the SVE
    /// of the centrosymmetric kernel discretizes
    pub(crate) fn half_segments_x(&self) -> Vec<T> {
        // Direct implementation that generates only non-negative sample points
        // This is equivalent to the C++ implementation but without the full symmetric array creation
        let nzeros = std::cmp::max((15.0 * self.kernel.lambda().log10()).round() as usize, 1);

        // Create a range of values
        let mut temp = vec![0.0; nzeros];
        for i in 0..nzeros {
            temp[i] = 0.143 * i as f64;
        }

        // Calculate diffs using the inverse hyperbolic cosine
        let mut diffs = vec![0.0; nzeros];
        for i in 0..nzeros {
            diffs[i] = 1.0 / temp[i].cosh();
        }

        // Calculate cumulative sum of diffs
        let mut zeros = vec![0.0; nzeros];
        zeros[0] = diffs[0];
        for i in 1..nzeros {
            zeros[i] = zeros[i - 1] + diffs[i];
        }

        // Normalize zeros
        let last_zero = zeros[nzeros - 1];
        for i in 0..nzeros {
            zeros[i] /= last_zero;
        }

        // Create segments with only non-negative values (x >= 0) including endpoints [0, xmax]
        let mut segments = Vec::with_capacity(nzeros + 1);

        // Add 0.0 endpoint
        segments.push(<T as CustomNumeric>::from_f64_unchecked(0.0));

        // Add positive zeros (already in [0, 1] range)
        for i in 0..nzeros {
            segments.push(<T as CustomNumeric>::from_f64_unchecked(zeros[i]));
        }

        // Ensure segments are sorted in ascending order [0, ..., xmax]
        segments.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        segments
    }

    /// The boundaries on [0, 1] of y, the half domain the SVE
    /// of the centrosymmetric kernel discretizes
    pub(crate) fn half_segments_y(&self) -> Vec<T> {
        // Direct implementation that generates only non-negative sample points
        // This is equivalent to the C++ implementation but without the full symmetric array creation
        let nzeros = std::cmp::max((20.0 * self.kernel.lambda().log10()).round() as usize, 2);

        // Initial differences (from C++ implementation)
        let mut diffs = vec![
            0.01523, 0.03314, 0.04848, 0.05987, 0.06703, 0.07028, 0.07030, 0.06791, 0.06391,
            0.05896, 0.05358, 0.04814, 0.04288, 0.03795, 0.03342, 0.02932, 0.02565, 0.02239,
            0.01951, 0.01699,
        ];

        // Truncate diffs if necessary
        if nzeros < diffs.len() {
            diffs.truncate(nzeros);
        }

        // Calculate trailing differences
        for i in 20..nzeros {
            let x = 0.141 * i as f64;
            diffs.push(0.25 * (-x).exp());
        }

        // Calculate cumulative sum of diffs
        let mut zeros = Vec::with_capacity(nzeros);
        zeros.push(diffs[0]);
        for i in 1..nzeros {
            zeros.push(zeros[i - 1] + diffs[i]);
        }

        // Normalize zeros
        let last_zero = zeros[nzeros - 1];
        for i in 0..nzeros {
            zeros[i] /= last_zero;
        }
        zeros.pop(); // Remove last element

        // Updated nzeros
        let nzeros = zeros.len();

        // Adjust zeros
        for i in 0..nzeros {
            zeros[i] -= 1.0;
        }

        // Generate segments directly from negative zeros
        let mut segments: Vec<T> = Vec::new();

        segments.push(<T as CustomNumeric>::from_f64_unchecked(1.0));

        // Add absolute values of negative zeros
        for i in 0..nzeros {
            let abs_val = -zeros[i];
            segments.push(<T as CustomNumeric>::from_f64_unchecked(abs_val));
        }

        if segments[segments.len() - 1].abs() > T::epsilon() {
            segments.push(<T as CustomNumeric>::from_f64_unchecked(0.0));
        }

        // Sort in ascending order
        segments.sort_by(|a, b| a.partial_cmp(b).unwrap());

        segments
    }
}

impl<T> SVEHints<T> for LogisticSVEHints<T>
where
    T: Copy + Debug + Send + Sync + CustomNumeric,
{
    fn segments_x(&self) -> Vec<T> {
        crate::sve::mirror_segments_to_full_domain(&self.half_segments_x())
    }

    fn segments_y(&self) -> Vec<T> {
        crate::sve::mirror_segments_to_full_domain(&self.half_segments_y())
    }

    fn nsvals(&self) -> usize {
        let log10_lambda = self.kernel.lambda().log10().max(1.0);
        ((25.0 + log10_lambda) * log10_lambda).round() as usize
    }

    fn ngauss(&self) -> usize {
        if self.epsilon >= 1e-8 { 10 } else { 16 }
    }
}

// ============================================================================
// RegularizedBoseKernel
// ============================================================================

/// Regularized bosonic analytical continuation kernel
///
/// **Deprecated:** use [`LogisticKernel`], the default kernel for both
/// statistics. `RegularizedBoseKernel` will be removed in a future release
/// (<https://github.com/SpM-lab/sparse-ir-rs/issues/273>).
///
/// In dimensionless variables x = 2τ/β - 1, y = βω/Λ, the integral kernel is:
///
/// ```text
/// K(x, y) = y * exp(-Λ y (x + 1) / 2) / (1 - exp(-Λ y))
/// ```
///
/// This kernel is used for bosonic Green's functions. The factor y regularizes
/// the singularity at ω = 0, making the kernel well-behaved for numerical work.
///
/// The dimensionalized kernel is related by:
/// ```text
/// K(τ, ω) = ωmax * K(2τ/β - 1, ω/ωmax)
/// ```
/// where ωmax = Λ/β.
///
/// # Properties
/// - **Centrosymmetric**: K(x, y) = K(-x, -y)
/// - **ypower = 1**: K(x, y) carries one power of y; in physical units
///   K(τ, ω) = ω e^{-τω} / (1 - e^{-βω}) acts on ρ(ω)/ω, i.e.
///   G(τ) = -∫ dω K(τ, ω) ρ(ω)/ω (irbasis paper, Chikano et al., CPC 240, 181
///   (2019), arXiv:1807.05237, Eqs. (1)-(3))
/// - **Bosonic only**: Does not support fermionic statistics
/// - **Regularizer**: w(β, ω) = ω for bosonic statistics (see `regularizer`)
///
/// # Numerical Stability
/// The expression v / (exp(v) - 1) is evaluated using expm1 for small |v|.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegularizedBoseKernel {
    /// Kernel cutoff parameter Λ = β × ωmax
    pub(crate) lambda: f64,
}

impl RegularizedBoseKernel {
    /// Create a new RegularizedBoseKernel
    ///
    /// # Arguments
    /// * `lambda` - Kernel cutoff Λ (must be positive and finite)
    ///
    /// # Errors
    /// [`Error::InvalidParameter`] if `lambda` is not positive and finite. At
    /// Λ = 0 the kernel is infinite at y = 0 (K = 1/Λ there), so its SVE does
    /// not exist.
    #[deprecated(
        note = "use LogisticKernel, the default kernel for both statistics; RegularizedBoseKernel will be removed in a future release (https://github.com/SpM-lab/sparse-ir-rs/issues/273)"
    )]
    pub fn new(lambda: f64) -> Result<Self, Error> {
        require_positive_finite("lambda", lambda)?;
        Ok(Self { lambda })
    }

    /// Get the cutoff parameter
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Compute kernel value with numerical stability
    ///
    /// Evaluates K(x, y) = y * exp(-Λy(x+1)/2) / (1 - exp(-Λy))
    /// using expm1 for better accuracy near y = 0.
    ///
    /// # Arguments
    /// * `x` - Normalized time coordinate (x ∈ [-1, 1])
    /// * `y` - Normalized frequency coordinate (y ∈ [-1, 1])
    /// * `x_plus` - Precomputed x + 1 (optional, for efficiency)
    /// * `x_minus` - Precomputed 1 - x (optional, for efficiency)
    fn compute_impl<T>(&self, x: T, y: T, x_plus: Option<T>, x_minus: Option<T>) -> T
    where
        T: CustomNumeric,
    {
        // Convert lambda and constants to type T at the beginning
        let lambda_t = T::from_f64_unchecked(self.lambda);
        let half = T::from_f64_unchecked(0.5);
        let inv_lambda = T::from_f64_unchecked(1.0) / lambda_t;

        // u_plus = (x + 1) / 2, u_minus = (1 - x) / 2
        // x_plus and x_minus are (x+1) and (1-x), so we need to multiply by 0.5
        let u_plus = x_plus
            .map(|xp| half * xp)
            .unwrap_or_else(|| half * (T::from_f64_unchecked(1.0) + x));
        let u_minus = x_minus
            .map(|xm| half * xm)
            .unwrap_or_else(|| half * (T::from_f64_unchecked(1.0) - x));

        let v = lambda_t * y;
        let absv = v.abs();

        // Handle y ≈ 0 using Taylor expansion
        // K(x,y) = 1/Λ - xy/2 + (1/24)Λ(3x² - 1)y² + O(y³)
        // The limit as y->0 is 1/Λ (using L'Hopital's rule)
        // For |Λy| < 2e-14, use first-order approximation
        // This avoids division by zero when exp(-|Λy|) ≈ 1
        if absv.to_f64() < 2e-14 {
            let term0 = inv_lambda;
            let term1 = half * x * y;
            return term0 - term1;
        }

        // enum_val = exp(-|v| * (v >= 0 ? u_plus : u_minus))
        let enum_val = if v >= T::from_f64_unchecked(0.0) {
            (-absv * u_plus).exp()
        } else {
            (-absv * u_minus).exp()
        };

        // Handle v / (exp(v) - 1) with numerical stability using expm1
        // Follows SparseIR.jl implementation: denom = absv / expm1(-absv)
        // This is more accurate than exp(-absv) - 1 for small arguments
        let denom = if absv.to_f64() >= 1e-200 {
            let expm1_neg_absv = CustomNumeric::exp_m1(-absv);
            absv / expm1_neg_absv
        } else {
            // For very small absv, use -1 (matches SparseIR.jl: -one(absv))
            -T::from_f64_unchecked(1.0)
        };

        // K(x, y) = -1/Λ * enum_val * denom
        // Since denom is negative (exp(-absv) < 1), final result is positive
        -inv_lambda * enum_val * denom
    }
}

impl SVEKernel for RegularizedBoseKernel {
    type SVEHintsType<T>
        = RegularizedBoseSVEHints<T>
    where
        T: Copy + Debug + Send + Sync + CustomNumeric + 'static;

    fn xmax(&self) -> f64 {
        1.0
    }

    fn ymax(&self) -> f64 {
        1.0
    }

    fn sve_hints<T>(&self, epsilon: f64) -> Self::SVEHintsType<T>
    where
        T: Copy + Debug + Send + Sync + CustomNumeric + 'static,
    {
        RegularizedBoseSVEHints::new(*self, epsilon)
    }
}

impl AbstractKernel for RegularizedBoseKernel {
    fn compute<T: CustomNumeric + Copy + Debug>(&self, x: T, y: T) -> T {
        let x_plus = Some(T::from_f64_unchecked(1.0) + x);
        let x_minus = Some(T::from_f64_unchecked(1.0) - x);
        self.compute_impl(x, y, x_plus, x_minus)
    }
}

impl ReducedKernel for RegularizedBoseKernel {
    fn compute_reduced<T: CustomNumeric + Copy + Debug>(
        &self,
        x: T,
        y: T,
        symmetry: SymmetryType,
    ) -> T {
        match symmetry {
            SymmetryType::Even => self.compute(x, y) + self.compute(x, -y),
            SymmetryType::Odd => {
                // For RegularizedBoseKernel, use sinh formulation for numerical stability
                // K(x,y) - K(x,-y) = -y * sinh(Λ y x / 2) / sinh(Λ y / 2)
                let v_half = T::from_f64_unchecked(self.lambda * 0.5) * y;
                let xv_half = x * v_half;
                let xy_small = xv_half.to_f64().abs() < 1.0;
                let sinh_finite = v_half.to_f64().abs() < 85.0 && v_half.to_f64().abs() > 1e-200;

                if xy_small && sinh_finite {
                    // Use sinh formulation for numerical stability
                    // NOTE: Minus sign is critical! (matches Julia/C++ implementation)
                    -y * xv_half.sinh() / v_half.sinh()
                } else {
                    // Fall back to direct computation
                    self.compute(x, y) - self.compute(x, -y)
                }
            }
        }
    }
}

impl CentrosymmKernel for RegularizedBoseKernel {
    fn lambda(&self) -> f64 {
        self.lambda
    }
}

/// SVE hints for RegularizedBoseKernel
#[derive(Debug, Clone)]
pub struct RegularizedBoseSVEHints<T> {
    kernel: RegularizedBoseKernel,
    epsilon: f64,
    _phantom: std::marker::PhantomData<T>,
}

impl<T> RegularizedBoseSVEHints<T>
where
    T: Copy + Debug + Send + Sync,
{
    pub fn new(kernel: RegularizedBoseKernel, epsilon: f64) -> Self {
        Self {
            kernel,
            epsilon,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<T> RegularizedBoseSVEHints<T>
where
    T: Copy + Debug + Send + Sync + CustomNumeric + 'static,
{
    /// The boundaries on [0, 1] of x, the half domain the SVE
    /// of the centrosymmetric kernel discretizes
    pub(crate) fn half_segments_x(&self) -> Vec<T> {
        // Returns segments for x >= 0 domain only
        // C++/Julia: nzeros = max(round(15 * log10(lambda)), 15)
        let nzeros = ((15.0 * self.kernel.lambda.log10()).round() as usize).max(15);

        // temp[i] = 0.18 * i
        let mut temp = vec![0.0; nzeros];
        for i in 0..nzeros {
            temp[i] = 0.18 * i as f64;
        }

        // diffs[i] = 1.0 / cosh(temp[i])
        let mut diffs = vec![0.0; nzeros];
        for i in 0..nzeros {
            diffs[i] = 1.0 / temp[i].cosh();
        }

        // Cumulative sum
        let mut zeros = vec![0.0; nzeros];
        zeros[0] = diffs[0];
        for i in 1..nzeros {
            zeros[i] = zeros[i - 1] + diffs[i];
        }

        // Normalize
        let last_zero = zeros[nzeros - 1];
        for i in 0..nzeros {
            zeros[i] /= last_zero;
        }

        // Create segments with only non-negative values: [0, zeros[0], zeros[1], ...]
        let mut segments = Vec::with_capacity(nzeros + 1);
        segments.push(T::from_f64_unchecked(0.0));
        for i in 0..nzeros {
            segments.push(T::from_f64_unchecked(zeros[i]));
        }

        // Ensure sorted (should already be sorted, but verify)
        segments.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        segments
    }

    /// The boundaries on [0, 1] of y, the half domain the SVE
    /// of the centrosymmetric kernel discretizes
    pub(crate) fn half_segments_y(&self) -> Vec<T> {
        // Returns segments for y >= 0 domain only
        // Python: nzeros = max(round(20 * log10(lambda)), 20)
        let nzeros = ((20.0 * self.kernel.lambda.log10()).round() as usize).max(20);

        // diffs[j] = 0.12 / exp(0.0337 * j * log(j + 1))
        let mut diffs = vec![0.0; nzeros];
        for j in 0..nzeros {
            let j_f64 = j as f64;
            let exponent = 0.0337 * j_f64 * (j_f64 + 1.0).ln();
            diffs[j] = 0.12 / exponent.exp();
        }

        // Cumulative sum
        let mut zeros = vec![0.0; nzeros];
        zeros[0] = diffs[0];
        for i in 1..nzeros {
            zeros[i] = zeros[i - 1] + diffs[i];
        }

        // Normalize by last value, then remove last
        let last_zero = zeros[nzeros - 1];
        for i in 0..nzeros {
            zeros[i] /= last_zero;
        }
        zeros.pop(); // now 0 < zeros[i] < 1

        // Python: zeros -= 1  →  zeros in (-1, 0)
        // Then positive half = -zeros[::-1]  →  reversed and negated → dense near 0
        // This concentrates segments near y=0, where RegBose has singularity.
        let mut segments = Vec::with_capacity(zeros.len() + 2);
        segments.push(T::from_f64_unchecked(0.0));
        for &z in zeros.iter().rev() {
            // -zeros[::-1]: iterate in reverse, negate the shifted value
            // z is in (0, 1), (z - 1) is in (-1, 0), -(z - 1) = 1 - z is in (0, 1)
            segments.push(T::from_f64_unchecked(1.0 - z));
        }
        segments.push(T::from_f64_unchecked(1.0));

        segments
    }
}

impl<T> SVEHints<T> for RegularizedBoseSVEHints<T>
where
    T: Copy + Debug + Send + Sync + CustomNumeric + 'static,
{
    fn segments_x(&self) -> Vec<T> {
        crate::sve::mirror_segments_to_full_domain(&self.half_segments_x())
    }

    fn segments_y(&self) -> Vec<T> {
        crate::sve::mirror_segments_to_full_domain(&self.half_segments_y())
    }

    fn nsvals(&self) -> usize {
        // C++: int(round(28 * max(1.0, log10(lambda))))
        let log10_lambda = self.kernel.lambda.log10().max(1.0);
        (28.0 * log10_lambda).round() as usize
    }

    fn ngauss(&self) -> usize {
        if self.epsilon >= 1e-8 { 10 } else { 16 }
    }
}

/// The physical properties of a kernel, on top of its SVE ([`SVEKernel`])
pub trait KernelProperties: SVEKernel {
    /// Power with which the y coordinate scales.
    ///
    /// For most kernels, this is 0 (no scaling).
    /// For RegularizedBoseKernel, this is 1 (linear scaling).
    fn ypower(&self) -> i32;

    /// Convergence radius of the Matsubara basis asymptotic model.
    ///
    /// Built-in kernels return `max(40 * Lambda, 1000)` because the asymptotic
    /// power model takes its coefficients from high-order boundary derivatives
    /// of `u_l`, whose rounding errors are only sufficiently damped above
    /// `|n| >= 1000`. When constructing `uhat`,
    /// [`FiniteTempBasis`](crate::basis::FiniteTempBasis) further raises the
    /// switchover `n_asymp` to at least `10 / dx_min` so the frequency
    /// resolves the smallest polynomial segment on `[-1, 1]`.
    fn conv_radius(&self) -> f64;

    /// A regularizer for a bosonic kernel for avoiding a divergence at omega = 0.
    ///
    /// The bosonic kernel diverges at omega = 0.
    /// This function returns a regularizer w(beta, omega) that avoids this divergence.
    ///
    ///    G(τ) = - ∫ K(τ, ω) ρ(ω) dω = - ∫ [K(τ, ω) w(ω)] [ρ(ω)/w(ω)] dω.
    ///
    /// The spectral function ρ(ω) and the weight function w(ω) must vanish linearly at omega = 0.
    /// For a fermionic kernel, this function is expected to return 1.0.
    ///
    /// # Arguments
    ///
    /// * `beta` - Inverse temperature
    /// * `omega` - Frequency
    ///
    /// # Returns
    ///
    /// The regularizer value w(beta, omega)
    fn regularizer<S: StatisticsType + 'static>(&self, beta: f64, omega: f64) -> f64;
}

/// The regularizer of [`LogisticKernel`]: 1 for fermions, tanh(βω/2) for bosons
fn logistic_regularizer<S: StatisticsType + 'static>(beta: f64, omega: f64) -> f64 {
    match S::STATISTICS {
        Statistics::Fermionic => {
            // For fermionic statistics: regularizer = 1.0 (safe, no division by zero)
            1.0
        }
        Statistics::Bosonic => {
            // For bosonic statistics: regularizer = tanh(0.5 * beta * omega) (safe, handles omega=0 case)
            // This avoids division by zero when tanh(0.5 * beta * omega) approaches zero
            (0.5 * beta * omega).tanh()
        }
    }
}

/// Minimum convergence radius for the Matsubara asymptotic power model.
///
/// The model's coefficients come from derivatives of `u_l` at `tau = 0, beta`
/// up to the polynomial order; the highest derivatives carry amplified rounding
/// errors that are only sufficiently damped once `|n| >= 1000`.
const MIN_CONV_RADIUS: f64 = 1000.0;

impl KernelProperties for LogisticKernel {
    fn ypower(&self) -> i32 {
        0 // No y-power scaling for LogisticKernel
    }

    fn conv_radius(&self) -> f64 {
        (40.0 * self.lambda()).max(MIN_CONV_RADIUS)
    }

    fn regularizer<S: StatisticsType + 'static>(&self, beta: f64, omega: f64) -> f64 {
        logistic_regularizer::<S>(beta, omega)
    }
}

impl KernelProperties for LogisticKernelWindowed {
    fn ypower(&self) -> i32 {
        0
    }

    /// The convergence radius of the [`LogisticKernel`] with the same Λ
    fn conv_radius(&self) -> f64 {
        self.logistic.conv_radius()
    }

    /// The regularizer of [`LogisticKernel`], whose formula this kernel shares
    fn regularizer<S: StatisticsType + 'static>(&self, beta: f64, omega: f64) -> f64 {
        logistic_regularizer::<S>(beta, omega)
    }
}

impl KernelProperties for RegularizedBoseKernel {
    fn ypower(&self) -> i32 {
        1 // K(x, y) carries one power of y; the kernel acts on ρ(ω)/ω
    }

    fn conv_radius(&self) -> f64 {
        (40.0 * self.lambda()).max(MIN_CONV_RADIUS)
    }

    fn regularizer<S: StatisticsType + 'static>(&self, _beta: f64, omega: f64) -> f64 {
        match S::STATISTICS {
            Statistics::Fermionic => {
                panic!("RegularizedBoseKernel does not support fermionic functions");
            }
            Statistics::Bosonic => {
                // regularizer = ω (safe, no division)
                omega
            }
        }
    }
}

#[cfg(test)]
#[path = "kernel_tests.rs"]
mod tests;
