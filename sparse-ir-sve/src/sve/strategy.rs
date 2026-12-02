//! SVE computation strategies

use crate::error::Error;
use crate::gauss::{Rule, sve_legendre};
use crate::kernel::{AbstractKernel, ReducedKernel, SVEHints, SVEKernel, SymmetryType};
use crate::kernelmatrix::{matrix_from_gauss_noncentrosymmetric, matrix_from_gauss_with_segments};
use crate::matrix::Mat;
use crate::numeric::{CustomNumeric, is_f64_precision};
use crate::poly::PiecewiseLegendrePolyVector;

use super::result::SVEResult;
use super::utils::{
    SvdBlock, canonicalize_signs, enforce_c0_continuity, extend_to_full_domain,
    half_domain_segments, merge_blocks, remove_weights, svd_to_polynomials,
};

/// A discretized, weighted kernel matrix `A[i, j] = K(x_i, y_j) √w_i √w'_j`
/// (Gauss points `x_i`, `y_j`, weights `w_i`, `w'_j`) whose entries are
/// evaluated on demand
///
/// The SVD of the double-double SVE, by adaptive cross approximation, only
/// touches a few rows and columns of `A`, so the matrix is not formed.
pub struct KernelBlock<'a, T> {
    nrows: usize,
    ncols: usize,
    entry: Box<dyn Fn(usize, usize) -> T + Sync + 'a>,
}

impl<'a, T: CustomNumeric> KernelBlock<'a, T> {
    /// Block of size `nrows × ncols` with entries `entry(i, j)`
    pub fn new(nrows: usize, ncols: usize, entry: impl Fn(usize, usize) -> T + Sync + 'a) -> Self {
        Self {
            nrows,
            ncols,
            entry: Box::new(entry),
        }
    }

    /// Number of rows (Gauss points in x)
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns (Gauss points in y)
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Entry `A[i, j]`
    pub fn entry(&self, i: usize, j: usize) -> T {
        (self.entry)(i, j)
    }
}

/// Trait for SVE computation strategies
pub trait SVEStrategy<T: CustomNumeric> {
    /// Compute the discretized matrices for SVD
    fn matrices(&self) -> Vec<Mat<T>>;

    /// The discretized, weighted kernel blocks to decompose, the matrices of
    /// [`Self::matrices`] with their entries evaluated on demand
    ///
    /// `compute_sve` decomposes these in double-double by adaptive cross
    /// approximation, which reads only a few rows and columns of each (in
    /// f64 it decomposes [`Self::matrices`] as before). The default forms the
    /// matrices; the strategies of this crate evaluate the kernel lazily.
    fn blocks(&self) -> Vec<KernelBlock<'_, T>>
    where
        T: Send + Sync + 'static,
    {
        self.matrices()
            .into_iter()
            .map(|m| {
                let (nrows, ncols) = *m.shape();
                KernelBlock::new(nrows, ncols, move |i, j| m[[i, j]])
            })
            .collect()
    }

    /// Post-process SVD results to create SVEResult
    ///
    /// # Errors
    ///
    /// The errors of [`SVEResult::new`]
    fn postprocess(
        &self,
        u_list: Vec<Mat<T>>,
        s_list: Vec<Vec<T>>,
        v_list: Vec<Mat<T>>,
    ) -> Result<SVEResult, Error>;
}

/// Sampling-based SVE computation
///
/// This is the general SVE computation strategy that works with discretized kernels.
/// It does NOT know about symmetry - it just processes a given discretized kernel matrix.
///
/// # Responsibility
///
/// - Remove weights from SVD results
/// - Convert to polynomials on the domain specified by segments
/// - Domain extension is caller's responsibility
pub struct SamplingSVE<T>
where
    T: CustomNumeric + Send + Sync + 'static,
{
    segments_x: Vec<T>,
    segments_y: Vec<T>,
    gauss_x: Rule<T>,
    gauss_y: Rule<T>,
    #[allow(dead_code)]
    epsilon: f64,
    n_gauss: usize,
}

impl<T> SamplingSVE<T>
where
    T: CustomNumeric + Send + Sync + 'static,
{
    /// Create a new SamplingSVE
    ///
    /// This takes only the geometric information needed for polynomial conversion,
    /// not the kernel itself.
    pub fn new(
        segments_x: Vec<T>,
        segments_y: Vec<T>,
        gauss_x: Rule<T>,
        gauss_y: Rule<T>,
        epsilon: f64,
        n_gauss: usize,
    ) -> Self {
        Self {
            segments_x,
            segments_y,
            gauss_x,
            gauss_y,
            epsilon,
            n_gauss,
        }
    }

    /// The weighted block `K(x_i, y_j) √w_i √w'_j` of the kernel function `k`
    /// on this discretization, as the matrices of the strategies weight it
    pub(crate) fn weighted_block<'a>(
        &'a self,
        k: impl Fn(T, T) -> T + Sync + 'a,
    ) -> KernelBlock<'a, T> {
        let wx: Vec<T> = self.gauss_x.w.iter().map(|w| w.sqrt()).collect();
        let wy: Vec<T> = self.gauss_y.w.iter().map(|w| w.sqrt()).collect();
        let (x, y) = (&self.gauss_x.x, &self.gauss_y.x);
        KernelBlock::new(x.len(), y.len(), move |i, j| k(x[i], y[j]) * wx[i] * wy[j])
    }

    /// Post-process a single SVD result to create polynomials
    ///
    /// This converts SVD results to piecewise Legendre polynomials
    /// on the domain specified by segments (e.g., [0, xmax] for reduced kernels).
    ///
    /// # Errors
    ///
    /// The errors of the crate-internal `svd_to_polynomials`, and
    /// [`Error::EmptyInput`] if the
    /// SVD result has no singular values
    pub fn postprocess_single(
        &self,
        u: &Mat<T>,
        s: &[T],
        v: &Mat<T>,
    ) -> Result<
        (
            PiecewiseLegendrePolyVector,
            Vec<f64>,
            PiecewiseLegendrePolyVector,
        ),
        Error,
    > {
        let (u_polys, s, v_polys) = self.postprocess_block(u, s, v)?;
        Ok((
            PiecewiseLegendrePolyVector::new(u_polys)?,
            s,
            PiecewiseLegendrePolyVector::new(v_polys)?,
        ))
    }

    /// [`Self::postprocess_single`] returning plain vectors, which may be
    /// empty
    fn postprocess_block(&self, u: &Mat<T>, s: &[T], v: &Mat<T>) -> Result<SvdBlock, Error> {
        // 1. Remove weights
        // Both U and V have rows corresponding to Gauss points, so is_row=true for both
        let u_unweighted = remove_weights(u, self.gauss_x.w.as_slice(), true);
        let v_unweighted = remove_weights(v, self.gauss_y.w.as_slice(), true);

        // 2. Convert to polynomials
        let gauss_rule_f64 = sve_legendre::<f64>(self.n_gauss);
        let u_polys = svd_to_polynomials(
            &u_unweighted,
            &self.segments_x,
            &gauss_rule_f64,
            self.n_gauss,
        )?;
        let v_polys = svd_to_polynomials(
            &v_unweighted,
            &self.segments_y,
            &gauss_rule_f64,
            self.n_gauss,
        )?;

        // Note: No domain extension here - that's the caller's responsibility
        Ok((u_polys, s.iter().map(|&x| x.to_f64()).collect(), v_polys))
    }
}

/// Centrosymmetric SVE computation
///
/// Exploits even/odd symmetry for efficient computation.
/// This manages the symmetry: creating reduced kernels, extending to full domain, and merging.
pub struct CentrosymmSVE<T, K>
where
    T: CustomNumeric + Send + Sync + 'static,
    K: ReducedKernel + SVEKernel,
{
    kernel: K,
    epsilon: f64,
    hints: K::SVEHintsType<T>,
    #[allow(dead_code)]
    n_gauss: usize,

    // Geometric information (positive domain [0, xmax])
    #[allow(dead_code)]
    segments_x: Vec<T>,
    #[allow(dead_code)]
    segments_y: Vec<T>,
    gauss_x: Rule<T>,
    gauss_y: Rule<T>,

    // The general SVE processor (no symmetry knowledge)
    sampling_sve: SamplingSVE<T>,
}

impl<T, K> CentrosymmSVE<T, K>
where
    T: CustomNumeric + Send + Sync + Clone + 'static,
    K: ReducedKernel + SVEKernel + Clone,
    K::SVEHintsType<T>: SVEHints<T> + Clone,
{
    /// Create a new CentrosymmSVE
    ///
    /// # Errors
    ///
    /// * [`Error::InvalidParameter`] if the domain of the kernel is not
    ///   symmetric (`xmin != -xmax` or `ymin != -ymax`), or if the SVE hints
    ///   of the kernel give segments that are not finite and strictly
    ///   increasing
    pub fn new(kernel: K, epsilon: f64) -> Result<Self, Error> {
        // The even/odd SVE covers [0, xmax] x [0, ymax] and mirrors it, so it
        // would silently drop the part of an asymmetric domain.
        for (name, min, max) in [
            ("kernel domain [xmin, xmax]", kernel.xmin(), kernel.xmax()),
            ("kernel domain [ymin, ymax]", kernel.ymin(), kernel.ymax()),
        ] {
            if min != -max {
                return Err(Error::InvalidParameter {
                    name,
                    value: format!("[{min:?}, {max:?}]"),
                    reason: "must be symmetric about 0 for a centrosymmetric kernel".to_string(),
                });
            }
        }
        let hints = kernel.sve_hints::<T>(epsilon);

        // The half [0, xmax] x [0, ymax] of the segments; the even and odd
        // blocks hold their mirror images
        let segments_x = half_domain_segments(&hints.segments_x());
        let segments_y = half_domain_segments(&hints.segments_y());
        let n_gauss = hints.ngauss();

        // Create composite Gauss rules
        let rule = sve_legendre::<T>(n_gauss);
        let gauss_x = rule.piecewise(&segments_x)?;
        let gauss_y = rule.piecewise(&segments_y)?;

        // Create the general SVE processor
        let sampling_sve = SamplingSVE::new(
            segments_x.clone(),
            segments_y.clone(),
            gauss_x.clone(),
            gauss_y.clone(),
            epsilon,
            n_gauss,
        );

        Ok(Self {
            kernel,
            epsilon,
            hints,
            n_gauss,
            segments_x,
            segments_y,
            gauss_x,
            gauss_y,
            sampling_sve,
        })
    }

    /// Compute reduced kernel matrix for given symmetry
    fn compute_reduced_matrix(&self, symmetry: SymmetryType) -> Mat<T> {
        // Compute K_red(x, y) = K(x, y) + sign * K(x, -y)
        // where x, y are in [0, xmax] and [0, ymax]
        let discretized = matrix_from_gauss_with_segments(
            &self.kernel,
            &self.gauss_x,
            &self.gauss_y,
            symmetry,
            &self.hints,
        );

        // Apply weights for SVE

        discretized.apply_weights_for_sve()
    }

    /// Extend polynomials from [0, xmax] to [-xmax, xmax]
    fn extend_result_to_full_domain(
        &self,
        result: SvdBlock,
        symmetry: SymmetryType,
    ) -> Result<SvdBlock, Error> {
        let (u, s, v) = result;

        // Extend u and v from [0, xmax] to [-xmax, xmax]
        let mut u_full = extend_to_full_domain(u, symmetry)?;
        let mut v_full = extend_to_full_domain(v, symmetry)?;
        // The full-domain knots include 0, where the odd extension of a fit
        // with u(0) != 0 would jump.  The f64 fit is made C0-continuous at
        // the interior knots with a numerical jump in the working-accuracy
        // rank; higher modes keep the unconstrained fit, and the
        // double-double fit is left unchanged.
        if is_f64_precision::<T>() {
            enforce_c0_continuity(&mut u_full, &s, self.epsilon);
            enforce_c0_continuity(&mut v_full, &s, self.epsilon);
        }

        Ok((u_full, s, v_full))
    }
}

impl<T, K> SVEStrategy<T> for CentrosymmSVE<T, K>
where
    T: CustomNumeric + Send + Sync + Clone + 'static,
    K: ReducedKernel + SVEKernel + Clone,
    K::SVEHintsType<T>: SVEHints<T> + Clone,
{
    fn matrices(&self) -> Vec<Mat<T>> {
        // Compute reduced kernels for even and odd symmetries
        let even_matrix = self.compute_reduced_matrix(SymmetryType::Even);
        let odd_matrix = self.compute_reduced_matrix(SymmetryType::Odd);

        vec![even_matrix, odd_matrix]
    }

    fn blocks(&self) -> Vec<KernelBlock<'_, T>> {
        // The weighted reduced kernels K(x, y) ± K(x, -y), evaluated lazily
        [SymmetryType::Even, SymmetryType::Odd]
            .into_iter()
            .map(|symmetry| {
                self.sampling_sve
                    .weighted_block(move |x, y| self.kernel.compute_reduced(x, y, symmetry))
            })
            .collect()
    }

    fn postprocess(
        &self,
        u_list: Vec<Mat<T>>,
        s_list: Vec<Vec<T>>,
        v_list: Vec<Mat<T>>,
    ) -> Result<SVEResult, Error> {
        // Process even and odd results using SamplingSVE (which doesn't know
        // about symmetry). Keep plain vectors until the merge: truncation can
        // empty a block (keeping only the largest singular value empties the
        // odd one), and a PiecewiseLegendrePolyVector cannot be empty.
        let result_even = self
            .sampling_sve
            .postprocess_block(&u_list[0], &s_list[0], &v_list[0])?;
        let result_odd = self
            .sampling_sve
            .postprocess_block(&u_list[1], &s_list[1], &v_list[1])?;

        // Now extend to full domain (this is where symmetry comes in)
        let result_even_full =
            self.extend_result_to_full_domain(result_even, SymmetryType::Even)?;
        let result_odd_full = self.extend_result_to_full_domain(result_odd, SymmetryType::Odd)?;

        // Merge the results (at least one singular value is kept)
        merge_blocks(result_even_full, result_odd_full, self.epsilon)
    }
}

/// Non-centrosymmetric SVE computation
///
/// This strategy computes the kernel matrix directly over the full domain
/// [xmin, xmax] × [ymin, ymax] given by the kernel's [`SVEHints`]. No symmetry
/// exploitation is performed, so it works for any kernel.
///
/// Centrosymmetric kernels are also expanded correctly, on the same
/// segments of the full domain. The singular values then agree with
/// [`CentrosymmSVE`] up to rounding, but the SVD is taken of a single matrix
/// with twice as many rows and columns as each even/odd block, and the
/// singular functions carry no parity tag.
///
/// The SVD sign gauge is fixed by demanding `u_l(xmax) >= 0`, as
/// [`CentrosymmSVE`] does and as libsparseir's `SamplingSVE::postprocess`
/// does via `canonicalize` (convention-matched with
/// `backend/cxx/include/sparseir/impl/sve_impl.ipp`, libsparseir commit
/// 4bc58ea).
#[allow(dead_code)]
pub struct NonCentrosymmSVE<T, K>
where
    T: CustomNumeric + Send + Sync + 'static,
    K: AbstractKernel + SVEKernel,
{
    kernel: K,
    epsilon: f64,
    hints: K::SVEHintsType<T>,
    n_gauss: usize,

    // Geometric information (full domain [-xmax, xmax])
    segments_x: Vec<T>,
    segments_y: Vec<T>,
    gauss_x: Rule<T>,
    gauss_y: Rule<T>,

    // The general SVE processor
    sampling_sve: SamplingSVE<T>,
}

impl<T, K> NonCentrosymmSVE<T, K>
where
    T: CustomNumeric + Send + Sync + Clone + 'static,
    K: AbstractKernel + SVEKernel + Clone,
    K::SVEHintsType<T>: SVEHints<T> + Clone,
{
    /// Create a new NonCentrosymmSVE
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] if the SVE hints of the kernel give
    /// segments that are not finite and strictly increasing, or that do not
    /// run from `xmin` to `xmax` (`ymin` to `ymax`). Hints written for the
    /// half domain `[0, xmax]` of sparse-ir 0.15 are rejected here: the SVE
    /// over their segments would expand only part of the kernel.
    pub fn new(kernel: K, epsilon: f64) -> Result<Self, Error> {
        let hints = kernel.sve_hints::<T>(epsilon);

        // Get segments for full domain [xmin, xmax], [ymin, ymax]
        let segments_x = hints.segments_x();
        let segments_y = hints.segments_y();
        let n_gauss = hints.ngauss();

        // Create composite Gauss rules for full domain
        let rule = sve_legendre::<T>(n_gauss);
        let gauss_x = rule.piecewise(&segments_x)?;
        let gauss_y = rule.piecewise(&segments_y)?;
        check_segment_ends(
            "SVE hints segments_x",
            &segments_x,
            kernel.xmin(),
            kernel.xmax(),
        )?;
        check_segment_ends(
            "SVE hints segments_y",
            &segments_y,
            kernel.ymin(),
            kernel.ymax(),
        )?;

        // Create the general SVE processor
        let sampling_sve = SamplingSVE::new(
            segments_x.clone(),
            segments_y.clone(),
            gauss_x.clone(),
            gauss_y.clone(),
            epsilon,
            n_gauss,
        );

        Ok(Self {
            kernel,
            epsilon,
            hints,
            n_gauss,
            segments_x,
            segments_y,
            gauss_x,
            gauss_y,
            sampling_sve,
        })
    }

    /// Compute kernel matrix for non-centrosymmetric kernel
    fn compute_matrix(&self) -> Mat<T> {
        // Compute K(x, y) directly over full domain
        let discretized = matrix_from_gauss_noncentrosymmetric(
            &self.kernel,
            &self.gauss_x,
            &self.gauss_y,
            &self.hints,
        );

        // Apply weights for SVE
        discretized.apply_weights_for_sve()
    }
}

/// `InvalidParameter` unless the segment boundaries (at least one segment,
/// as `Rule::piecewise` checks) start at `min` and end at `max`
///
/// Exact comparison, as in `SegmentHints::new`: the boundaries are meant to
/// be the bounds of the domain, not values near them.
fn check_segment_ends<T: CustomNumeric>(
    name: &'static str,
    segments: &[T],
    min: f64,
    max: f64,
) -> Result<(), Error> {
    let (first, last) = (segments[0].to_f64(), segments[segments.len() - 1].to_f64());
    if first != min || last != max {
        return Err(Error::InvalidParameter {
            name,
            value: format!("[{first:?}, {last:?}]"),
            reason: format!(
                "must run from the lower to the upper bound of the domain, [{min:?}, {max:?}]"
            ),
        });
    }
    Ok(())
}

impl<T, K> SVEStrategy<T> for NonCentrosymmSVE<T, K>
where
    T: CustomNumeric + Send + Sync + Clone + 'static,
    K: AbstractKernel + SVEKernel + Clone,
    K::SVEHintsType<T>: SVEHints<T> + Clone,
{
    fn matrices(&self) -> Vec<Mat<T>> {
        // Single matrix for non-centrosymmetric kernel
        vec![self.compute_matrix()]
    }

    fn blocks(&self) -> Vec<KernelBlock<'_, T>> {
        // The weighted kernel over the full domain, evaluated lazily
        vec![
            self.sampling_sve
                .weighted_block(|x, y| self.kernel.compute(x, y)),
        ]
    }

    fn postprocess(
        &self,
        u_list: Vec<Mat<T>>,
        s_list: Vec<Vec<T>>,
        v_list: Vec<Mat<T>>,
    ) -> Result<SVEResult, Error> {
        // Process single result using SamplingSVE. The functions are
        // already on the full domain. Fix the sign gauge u_l(xmax) >= 0 as
        // CentrosymmSVE does in merge_results.
        let (mut u_polys, s, mut v_polys) = self
            .sampling_sve
            .postprocess_block(&u_list[0], &s_list[0], &v_list[0])?;
        if is_f64_precision::<T>() {
            enforce_c0_continuity(&mut u_polys, &s, self.epsilon);
            enforce_c0_continuity(&mut v_polys, &s, self.epsilon);
        }
        let (u_polys, v_polys) = canonicalize_signs(u_polys, v_polys);
        // A matrix of rank 0 leaves empty vectors; SVEResult::new reports the
        // empty `s`.
        SVEResult::new(
            PiecewiseLegendrePolyVector::from_polys_unchecked(u_polys),
            s,
            PiecewiseLegendrePolyVector::from_polys_unchecked(v_polys),
            self.epsilon,
        )
    }
}
