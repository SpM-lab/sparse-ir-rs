//! Shared machinery for fitters.
//!
//! Every fitter operation is a contraction of a stored matrix with one axis of
//! a column-major tensor. The tensor is addressed as `[pre, n, post]`, where
//! `pre` is the product of the extents before the target axis and `post` the
//! product of those after it, so no data movement is needed to bring the
//! target axis to the front.
//!
//! This module provides the `InplaceFitter` trait, layout validation for
//! tenferro tensors and views, and the SVD-based least-squares factors.

use crate::error::{ArrayRole, Error, Result};
use crate::fpu_check::FpuGuard;
use crate::gemm::{GemmBackendHandle, GemmScalar, apply_along_axis};
use num_complex::Complex;
use tenferro_tensor::{TypedTensor, TypedTensorView, TypedTensorViewMut};

// ============================================================================
// InplaceFitter trait
// ============================================================================

/// Evaluation and fitting along one axis of an N-dimensional tensor, writing
/// into a caller-provided output view.
///
/// Method suffixes follow BLAS naming (`d` = `f64`, `z` = `Complex<f64>`):
/// `evaluate_nd_dz_to` maps real coefficients to complex values.
///
/// Inputs may have any strided host layout (non-contiguous inputs are copied
/// once). Outputs must be host-resident compact column-major views whose
/// shape equals the input shape with axis `dim` replaced by the output
/// extent.
///
/// Each method returns `Ok(())` after writing the result to `out`. On an
/// error nothing is written to `out`:
/// - [`Error::NotSupported`] if the fitter does not support this pair of
///   types (the default implementations), or if `out` is not a compact
///   column-major view;
/// - [`Error::AxisOutOfRange`] if `dim` is not an axis of the input;
/// - [`Error::ShapeMismatch`] of the input if it does not have `basis_size`
///   (evaluate) or `n_points` (fit) along `dim`, and of the output if `out`
///   does not have the shape of the input with `n_points` (evaluate) or
///   `basis_size` (fit) along `dim`;
/// - [`Error::DecompositionFailed`] if a fit needs the singular value
///   decomposition of the matrix and it fails.
///
/// An empty input of the right shape (a batch axis of extent 0) gives
/// `Ok(())` without computing anything.
pub trait InplaceFitter {
    /// Number of sampling points.
    fn n_points(&self) -> usize;

    /// Number of basis functions.
    fn basis_size(&self) -> usize;

    /// Evaluate: `f64` coefficients to `f64` values.
    fn evaluate_nd_dd_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        coeffs: &TypedTensorView<'_, f64>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, f64>,
    ) -> Result<()> {
        let _ = (backend, coeffs, dim, out);
        Err(not_supported(
            "evaluate_nd_dd_to (real coefficients to real values)",
        ))
    }

    /// Evaluate: `f64` coefficients to `Complex<f64>` values.
    fn evaluate_nd_dz_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        coeffs: &TypedTensorView<'_, f64>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, Complex<f64>>,
    ) -> Result<()> {
        let _ = (backend, coeffs, dim, out);
        Err(not_supported(
            "evaluate_nd_dz_to (real coefficients to complex values)",
        ))
    }

    /// Evaluate: `Complex<f64>` coefficients to `f64` values.
    fn evaluate_nd_zd_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        coeffs: &TypedTensorView<'_, Complex<f64>>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, f64>,
    ) -> Result<()> {
        let _ = (backend, coeffs, dim, out);
        Err(not_supported(
            "evaluate_nd_zd_to (complex coefficients to real values)",
        ))
    }

    /// Evaluate: `Complex<f64>` coefficients to `Complex<f64>` values.
    fn evaluate_nd_zz_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        coeffs: &TypedTensorView<'_, Complex<f64>>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, Complex<f64>>,
    ) -> Result<()> {
        let _ = (backend, coeffs, dim, out);
        Err(not_supported(
            "evaluate_nd_zz_to (complex coefficients to complex values)",
        ))
    }

    /// Fit: `f64` values to `f64` coefficients.
    fn fit_nd_dd_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        values: &TypedTensorView<'_, f64>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, f64>,
    ) -> Result<()> {
        let _ = (backend, values, dim, out);
        Err(not_supported(
            "fit_nd_dd_to (real values to real coefficients)",
        ))
    }

    /// Fit: `f64` values to `Complex<f64>` coefficients.
    fn fit_nd_dz_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        values: &TypedTensorView<'_, f64>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, Complex<f64>>,
    ) -> Result<()> {
        let _ = (backend, values, dim, out);
        Err(not_supported(
            "fit_nd_dz_to (real values to complex coefficients)",
        ))
    }

    /// Fit: `Complex<f64>` values to `f64` coefficients.
    fn fit_nd_zd_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        values: &TypedTensorView<'_, Complex<f64>>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, f64>,
    ) -> Result<()> {
        let _ = (backend, values, dim, out);
        Err(not_supported(
            "fit_nd_zd_to (complex values to real coefficients)",
        ))
    }

    /// Fit: `Complex<f64>` values to `Complex<f64>` coefficients.
    fn fit_nd_zz_to(
        &self,
        backend: Option<&GemmBackendHandle>,
        values: &TypedTensorView<'_, Complex<f64>>,
        dim: usize,
        out: &mut TypedTensorViewMut<'_, Complex<f64>>,
    ) -> Result<()> {
        let _ = (backend, values, dim, out);
        Err(not_supported(
            "fit_nd_zz_to (complex values to complex coefficients)",
        ))
    }
}

/// The error of an [`InplaceFitter`] method that a fitter does not support
fn not_supported(operation: &str) -> Error {
    Error::NotSupported {
        what: format!("{operation} for this sampling"),
    }
}

/// The error of a tensor view that the fitters cannot address as compact
/// column-major storage
fn layout_error(what: impl Into<String>) -> Error {
    Error::NotSupported { what: what.into() }
}

// ============================================================================
// Scalar reinterpretation
// ============================================================================

/// `f64` or `Complex<f64>`, viewable as interleaved `f64` storage.
///
/// A column-major complex tensor of shape `[pre, n, post]` is a real tensor
/// of shape `[2 * pre, n, post]`, so real-matrix contractions apply to it
/// with `pre` doubled.
pub trait FitScalar: GemmScalar {
    /// Number of `f64` values per element (1 or 2).
    const REAL_WIDTH: usize;
    /// Reinterpret as `f64` storage.
    fn as_f64(s: &[Self]) -> &[f64];
    /// Reinterpret mutably as `f64` storage.
    fn as_f64_mut(s: &mut [Self]) -> &mut [f64];
}

impl FitScalar for f64 {
    const REAL_WIDTH: usize = 1;
    fn as_f64(s: &[f64]) -> &[f64] {
        s
    }
    fn as_f64_mut(s: &mut [f64]) -> &mut [f64] {
        s
    }
}

impl FitScalar for Complex<f64> {
    const REAL_WIDTH: usize = 2;
    // `Complex<f64>` is `#[repr(C)] { re: f64, im: f64 }`, so N complex values
    // are 2N f64 values; bytemuck checks the size and alignment.
    fn as_f64(s: &[Self]) -> &[f64] {
        bytemuck::cast_slice(s)
    }
    fn as_f64_mut(s: &mut [Self]) -> &mut [f64] {
        bytemuck::cast_slice_mut(s)
    }
}

// ============================================================================
// Axis geometry and layout validation
// ============================================================================

/// Extents of a tensor split around the target axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AxisSplit {
    pub pre: usize,
    pub post: usize,
}

/// Check the input of an N-D evaluate or fit along axis `dim`
///
/// `Ok` if `dim` is an axis of the input and the input has extent `n_in`
/// along it. Call this before reading `input_dims[dim]` anywhere else, and
/// before allocating an output from the input shape.
///
/// # Errors
///
/// * [`Error::AxisOutOfRange`] if `dim` is not an axis of the input
/// * [`Error::ShapeMismatch`] of the input, with the shape it should have,
///   if its extent along `dim` is not `n_in`
pub(crate) fn check_input_shape(input_dims: &[usize], dim: usize, n_in: usize) -> Result<()> {
    let rank = input_dims.len();
    if dim >= rank {
        return Err(Error::AxisOutOfRange { axis: dim, rank });
    }
    if input_dims[dim] != n_in {
        let mut expected = input_dims.to_vec();
        expected[dim] = n_in;
        return Err(Error::ShapeMismatch {
            which: ArrayRole::Input,
            expected,
            actual: input_dims.to_vec(),
        });
    }
    Ok(())
}

/// Check the shapes of an N-D evaluate or fit along axis `dim` that writes
/// to `out`: the input must pass [`check_input_shape`], and `out` must have
/// the shape of the input with `n_out` along `dim` (in particular its rank).
///
/// # Errors
///
/// The errors of [`check_input_shape`], then [`Error::ShapeMismatch`] of the
/// output, with the shape it should have, if `out` has another shape
pub(crate) fn check_nd_shapes(
    input_dims: &[usize],
    dim: usize,
    n_in: usize,
    out_dims: &[usize],
    n_out: usize,
) -> Result<()> {
    check_input_shape(input_dims, dim, n_in)?;
    let expected = replace_axis(input_dims, dim, n_out);
    if out_dims != expected.as_slice() {
        return Err(Error::ShapeMismatch {
            which: ArrayRole::Output,
            expected,
            actual: out_dims.to_vec(),
        });
    }
    Ok(())
}

/// `Ok` if a slice of `len` elements has the `expected` length
///
/// # Errors
///
/// [`Error::ShapeMismatch`] of `which`, with the lengths as one-entry shapes
pub(crate) fn check_len(which: ArrayRole, len: usize, expected: usize) -> Result<()> {
    if len == expected {
        Ok(())
    } else {
        Err(Error::ShapeMismatch {
            which,
            expected: vec![expected],
            actual: vec![len],
        })
    }
}

/// Split `shape` around `dim` after [`check_input_shape`].
pub(crate) fn split_axis(shape: &[usize], dim: usize, expected: usize) -> Result<AxisSplit> {
    check_input_shape(shape, dim, expected)?;
    Ok(AxisSplit {
        pre: shape[..dim].iter().product(),
        post: shape[dim + 1..].iter().product(),
    })
}

/// `shape` with axis `dim` replaced by `extent`.
pub(crate) fn replace_axis(shape: &[usize], dim: usize, extent: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    out[dim] = extent;
    out
}

/// Compact column-major host slice of a view, copying a strided view once.
pub(crate) enum InputSlice<'a, T: tenferro_tensor::TensorScalar> {
    Borrowed(&'a [T]),
    Owned(Vec<T>),
}

impl<T: tenferro_tensor::TensorScalar> InputSlice<'_, T> {
    pub(crate) fn get(&self) -> Result<&[T]> {
        match self {
            InputSlice::Borrowed(s) => Ok(s),
            InputSlice::Owned(v) => Ok(v),
        }
    }
}

pub(crate) fn input_slice<'a, T: tenferro_tensor::TensorScalar>(
    view: &TypedTensorView<'a, T>,
) -> Result<InputSlice<'a, T>> {
    if view.is_col_major_contiguous()? {
        Ok(InputSlice::Borrowed(view.as_slice()?))
    } else {
        Ok(InputSlice::Owned(gather_col_major(view)?))
    }
}

/// Copy a strided host view into a compact column-major buffer.
fn gather_col_major<T: tenferro_tensor::TensorScalar>(
    view: &TypedTensorView<'_, T>,
) -> Result<Vec<T>> {
    let shape = view.shape();
    let strides = view.strides();
    let storage = view.host_storage()?;
    let len = view.n_elements();
    if len == 0 {
        return Ok(Vec::new());
    }
    // Validate the reachable offset range once, before allocating.
    let (mut lo, mut hi) = (view.offset(), view.offset());
    for (&n, &st) in shape.iter().zip(strides) {
        let span = isize::try_from(n - 1)
            .ok()
            .and_then(|m| m.checked_mul(st))
            .ok_or_else(|| layout_error("input view stride overflow"))?;
        if span < 0 {
            lo += span;
        } else {
            hi += span;
        }
    }
    if lo < 0 || usize::try_from(hi).map_or(true, |h| h >= storage.len()) {
        return Err(layout_error("input view exceeds its storage"));
    }
    let mut out = Vec::with_capacity(len);
    let mut idx = vec![0usize; shape.len()];
    let mut pos = view.offset();
    for _ in 0..len {
        // pos is within [lo, hi] by the range check above.
        out.push(storage[pos as usize].clone());
        for (k, i) in idx.iter_mut().enumerate() {
            *i += 1;
            pos += strides[k];
            if *i < shape[k] {
                break;
            }
            pos -= strides[k] * shape[k] as isize;
            *i = 0;
        }
    }
    Ok(out)
}

/// Compact column-major host slice of an output view.
pub(crate) fn output_slice<'a, T: tenferro_tensor::TensorScalar>(
    view: &'a mut TypedTensorViewMut<'_, T>,
) -> Result<&'a mut [T]> {
    if !view.is_col_major_contiguous()? {
        return Err(layout_error(format!(
            "output view must be compact column-major, got {}",
            view.layout_summary()
        )));
    }
    let offset = usize::try_from(view.offset())
        .map_err(|_| layout_error("output view has a negative offset"))?;
    let len = view.n_elements();
    let storage = view
        .host_storage_mut()
        .map_err(|e| layout_error(e.to_string()))?;
    storage
        .get_mut(offset..offset + len)
        .ok_or_else(|| layout_error("output view exceeds its storage"))
}

/// Run an axis operation `n_in -> n_out` from `input` into `out`.
///
/// `op` receives compact column-major `[pre, n_in, post]` and
/// `[pre, n_out, post]` slices.
pub(crate) fn run_to<Tin, Tout, F>(
    input: &TypedTensorView<'_, Tin>,
    dim: usize,
    n_in: usize,
    n_out: usize,
    out: &mut TypedTensorViewMut<'_, Tout>,
    op: F,
) -> Result<()>
where
    Tin: tenferro_tensor::TensorScalar,
    Tout: tenferro_tensor::TensorScalar,
    F: FnOnce(&[Tin], AxisSplit, &mut [Tout]) -> Result<()>,
{
    check_nd_shapes(input.shape(), dim, n_in, out.shape(), n_out)?;
    let split = split_axis(input.shape(), dim, n_in)?;
    let x = input_slice(input)?;
    let y = output_slice(out)?;
    op(x.get()?, split, y)
}

/// Run an axis operation `n_in -> n_out` into a newly allocated tensor.
pub(crate) fn run_alloc<Tin, Tout, F>(
    input: &TypedTensor<Tin>,
    dim: usize,
    n_in: usize,
    n_out: usize,
    op: F,
) -> Result<TypedTensor<Tout>>
where
    Tin: tenferro_tensor::TensorScalar,
    Tout: tenferro_tensor::TensorScalar + num_traits::Zero,
    F: FnOnce(&[Tin], AxisSplit, &mut [Tout]) -> Result<()>,
{
    let split = split_axis(input.shape(), dim, n_in)?;
    let out_shape = replace_axis(input.shape(), dim, n_out);
    // Owned tensors are compact column-major by tenferro's invariant, so the
    // host buffer is the tensor in order (and avoids building a view).
    let x = input.host_data()?;
    debug_assert_eq!(x.len(), input.n_elements());
    let mut y = vec![Tout::zero(); split.pre * n_out * split.post];
    op(x, split, &mut y)?;
    Ok(TypedTensor::from_vec_col_major(out_shape, y)?)
}

// ============================================================================
// Complex <-> stacked-real layout helpers
// ============================================================================

/// Convert real `[pre, 2n, post]` (rows `0..n` real parts, `n..2n` imaginary
/// parts) into complex `[pre, n, post]`.
pub(crate) fn stacked_to_complex(
    t: &[f64],
    pre: usize,
    n: usize,
    post: usize,
    y: &mut [Complex<f64>],
) {
    for q in 0..post {
        for i in 0..n {
            let re = &t[pre * (i + 2 * n * q)..][..pre];
            let im = &t[pre * (n + i + 2 * n * q)..][..pre];
            let dst = &mut y[pre * (i + n * q)..][..pre];
            for p in 0..pre {
                dst[p] = Complex::new(re[p], im[p]);
            }
        }
    }
}

/// Convert complex `[pre, n, post]` into real `[pre, 2n, post]` with real
/// parts in rows `0..n` and imaginary parts in rows `n..2n`.
pub(crate) fn complex_to_stacked(
    x: &[Complex<f64>],
    pre: usize,
    n: usize,
    post: usize,
) -> Vec<f64> {
    let mut t = vec![0.0; 2 * pre * n * post];
    for q in 0..post {
        for i in 0..n {
            let src = &x[pre * (i + n * q)..][..pre];
            let base_re = pre * (i + 2 * n * q);
            let base_im = pre * (n + i + 2 * n * q);
            for p in 0..pre {
                t[base_re + p] = src[p].re;
                t[base_im + p] = src[p].im;
            }
        }
    }
    t
}

// ============================================================================
// SVD-based least squares
// ============================================================================

/// Factors of the pseudo-inverse `A^+ = V diag(1/s) U^H` of an `n x m`
/// matrix, stored for axis contractions.
///
/// Rank is `r = min(n, m)` without truncation: sampling matrices are well
/// conditioned by construction.
#[doc(hidden)]
pub struct PinvFactors<T> {
    /// `U^H`, contiguous `r x n`.
    pub uh: Vec<T>,
    /// `V diag(1/s)`, contiguous `m x r`.
    pub v_scaled: Vec<T>,
    /// Singular values `s`, descending (`min(n, m)` of them, before any
    /// truncation).
    pub s: Vec<f64>,
    pub n: usize,
    pub m: usize,
    pub rank: usize,
}

impl<T: GemmScalar> PinvFactors<T> {
    /// Least-squares solve along the middle axis of `[pre, n, post]` into
    /// `[pre, m, post]`.
    pub fn solve(
        &self,
        backend: Option<&GemmBackendHandle>,
        values: &[T],
        pre: usize,
        post: usize,
        out: &mut [T],
    ) -> Result<()> {
        if self.rank == 0 {
            out.fill(T::zero());
            return Ok(());
        }
        let mut tmp = vec![T::zero(); pre * self.rank * post];
        apply_along_axis(
            backend, &self.uh, self.rank, self.n, values, pre, post, &mut tmp,
        )?;
        apply_along_axis(
            backend,
            &self.v_scaled,
            self.m,
            self.rank,
            &tmp,
            pre,
            post,
            out,
        )?;
        Ok(())
    }
}

/// Scalars with an SVD through tenferro-linalg.
pub trait SvdScalar: GemmScalar + tenferro_linalg::LinalgScalar {
    fn conj_(self) -> Self;
    fn scale(self, s: f64) -> Self;
    fn real_part(v: <Self as tenferro_tensor::TensorScalar>::Real) -> f64;
    fn is_zero(self) -> bool;
}

impl SvdScalar for f64 {
    fn conj_(self) -> Self {
        self
    }
    fn scale(self, s: f64) -> Self {
        self * s
    }
    fn real_part(v: f64) -> f64 {
        v
    }
    fn is_zero(self) -> bool {
        self == 0.0
    }
}

impl SvdScalar for Complex<f64> {
    fn conj_(self) -> Self {
        self.conj()
    }
    fn scale(self, s: f64) -> Self {
        self * s
    }
    fn real_part(v: f64) -> f64 {
        v
    }
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
}

/// Thin SVD of a contiguous column-major `n x m` matrix, returned as
/// pseudo-inverse factors.
///
/// Runs sequentially on the calling thread via [`tenferro_cpu::CpuEngine::serial`].
/// See [`compute_pinv_with_engine`] to supply a reusable tenferro [`tenferro_tensor::Engine`].
///
/// # Errors
/// Propagates tenferro errors (for example a non-converging SVD).
#[doc(hidden)]
pub fn compute_pinv<T: SvdScalar>(a: &[T], n: usize, m: usize) -> Result<PinvFactors<T>> {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    compute_pinv_impl(a, n, m, None, || sampling_matrix((n, m)), &mut engine)
}

/// Like [`compute_pinv`], running the SVD on a caller-supplied tenferro
/// [`tenferro_tensor::Engine`] (such as a reused [`tenferro_cpu::CpuEngine`] or
/// a lane from `CpuEngine::with_lanes`) instead of constructing a fresh engine.
///
/// # Errors
/// Propagates tenferro errors (for example a non-converging SVD).
#[doc(hidden)]
pub fn compute_pinv_with_engine<T: SvdScalar>(
    a: &[T],
    n: usize,
    m: usize,
    engine: &mut dyn tenferro_tensor::Engine,
) -> Result<PinvFactors<T>> {
    compute_pinv_impl(a, n, m, None, || sampling_matrix((n, m)), engine)
}

/// Like [`compute_pinv`], but keeps only singular values `s_l > rtol * s_0`
/// (truncated-SVD regularization).
///
/// Runs sequentially on the calling thread via [`tenferro_cpu::CpuEngine::serial`].
/// See [`compute_pinv_truncated_with_engine`] to supply a reusable tenferro
/// [`tenferro_tensor::Engine`].
///
/// # Errors
/// [`Error::DecompositionFailed`] if the SVD fails.
#[doc(hidden)]
pub fn compute_pinv_truncated<T: SvdScalar>(
    a: &[T],
    n: usize,
    m: usize,
    rtol: f64,
) -> Result<PinvFactors<T>> {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    compute_pinv_impl(a, n, m, Some(rtol), || sampling_matrix((n, m)), &mut engine)
}

/// Like [`compute_pinv_truncated`], running the SVD on a caller-supplied
/// tenferro [`tenferro_tensor::Engine`].
///
/// # Errors
/// [`Error::DecompositionFailed`] if the SVD fails.
#[doc(hidden)]
pub fn compute_pinv_truncated_with_engine<T: SvdScalar>(
    a: &[T],
    n: usize,
    m: usize,
    rtol: f64,
    engine: &mut dyn tenferro_tensor::Engine,
) -> Result<PinvFactors<T>> {
    compute_pinv_impl(a, n, m, Some(rtol), || sampling_matrix((n, m)), engine)
}

/// Name of a `rows × cols` sampling matrix in an error
pub(crate) fn sampling_matrix((rows, cols): (usize, usize)) -> String {
    format!("{rows} x {cols} sampling matrix")
}

/// The error of an SVD that failed; `matrix` names the matrix, e.g.
/// "5 x 3 sampling matrix"
fn svd_failed(matrix: String, err: impl std::fmt::Display) -> Error {
    Error::DecompositionFailed {
        reason: format!("the SVD of the {matrix} failed: {err}"),
    }
}

/// Number of the descending singular values `s` kept in the pseudo-inverse:
/// those with `s_l > rtol * s_0`, or all positive singular values (`s_l > 0`)
/// without `rtol`
///
/// # Errors
/// A message naming the first non-finite value: with a NaN s_0 every
/// comparison is false, so the rank would be 0 and fits would silently return
/// zeros.
pub(super) fn pinv_rank(s: &[f64], rtol: Option<f64>) -> std::result::Result<usize, String> {
    if let Some(l) = s.iter().position(|v| !v.is_finite()) {
        return Err(format!("non-finite singular value s[{l}] = {}", s[l]));
    }
    Ok(match rtol {
        Some(rtol) => {
            let s0 = s.first().copied().unwrap_or(0.0);
            s.iter().take_while(|&&v| v > rtol * s0).count()
        }
        None => s.iter().take_while(|&&v| v > 0.0).count(),
    })
}

/// [`compute_pinv`] of a matrix that `name` names in the error
///
/// # Errors
/// [`Error::DecompositionFailed`] if the SVD does not converge or returns
/// non-finite singular values or factors of the wrong shape.
pub(crate) fn compute_pinv_of<T: SvdScalar>(
    a: &[T],
    n: usize,
    m: usize,
    name: impl FnOnce() -> String,
) -> Result<PinvFactors<T>> {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    compute_pinv_impl(a, n, m, None, name, &mut engine)
}

/// Like [`compute_pinv_of`], running the SVD on a caller-supplied tenferro
/// [`tenferro_tensor::Engine`].
pub(crate) fn compute_pinv_of_with_engine<T: SvdScalar>(
    a: &[T],
    n: usize,
    m: usize,
    name: impl FnOnce() -> String,
    engine: &mut dyn tenferro_tensor::Engine,
) -> Result<PinvFactors<T>> {
    compute_pinv_impl(a, n, m, None, name, engine)
}

fn compute_pinv_impl<T: SvdScalar>(
    a: &[T],
    n: usize,
    m: usize,
    rtol: Option<f64>,
    name: impl FnOnce() -> String,
    engine: &mut dyn tenferro_tensor::Engine,
) -> Result<PinvFactors<T>> {
    use tenferro_linalg::{LinalgOps, Svd};

    // Protect FPU state during SVD computation (required for Intel Fortran compatibility)
    let _guard = FpuGuard::new_protect_computation();

    let full_rank = n.min(m);
    if full_rank == 0 {
        return Ok(PinvFactors {
            uh: Vec::new(),
            v_scaled: Vec::new(),
            s: Vec::new(),
            n,
            m,
            rank: 0,
        });
    }

    // Strip identically zero columns before the SVD so a zero column gets an
    // exact zero singular value (and exact zero row in A^+) instead of
    // rounding noise ~1e-17 that 1/s amplifies into O(1) garbage. Non-finite
    // entries are non-zero and stay in `nz_cols`, so they still fail the SVD.
    let nz_cols: Vec<usize> = (0..m)
        .filter(|&j| a[j * n..(j + 1) * n].iter().any(|&v| !v.is_zero()))
        .collect();
    if nz_cols.is_empty() {
        return Ok(PinvFactors {
            uh: Vec::new(),
            v_scaled: Vec::new(),
            s: vec![0.0; full_rank],
            n,
            m,
            rank: 0,
        });
    }

    let m_eff = nz_cols.len();
    let svd_rank = n.min(m_eff);
    let data = if m_eff == m {
        a.to_vec()
    } else {
        let mut reduced = Vec::with_capacity(n * m_eff);
        for &col in &nz_cols {
            reduced.extend_from_slice(&a[col * n..(col + 1) * n]);
        }
        reduced
    };
    let tensor = TypedTensor::<T>::from_vec_col_major(vec![n, m_eff], data)?;
    let Svd { u, s, vh: vt } = match tensor.svd(engine) {
        Ok(f) => f,
        Err(e) => return Err(svd_failed(name(), e)),
    };

    let (u_shape, vt_shape) = (u.shape().to_vec(), vt.shape().to_vec());
    let (u, s, vt) = (u.host_data()?, s.host_data()?, vt.host_data()?);
    if u_shape[0] != n || u_shape[1] < svd_rank || vt_shape[1] != m_eff || vt_shape[0] < svd_rank {
        return Err(svd_failed(
            name(),
            format!("factors U {u_shape:?}, Vt {vt_shape:?}"),
        ));
    }
    let (ldu, ldvt) = (u_shape[0], vt_shape[0]);
    let mut singular_values: Vec<f64> = s[..svd_rank].iter().map(|&v| T::real_part(v)).collect();
    singular_values.resize(full_rank, 0.0);
    let rank = pinv_rank(&singular_values, rtol).map_err(|err| svd_failed(name(), err))?;

    // U^H: uh[l + r*i] = conj(U[i, l])
    let mut uh = vec![T::zero(); rank * n];
    for i in 0..n {
        for l in 0..rank {
            uh[l + rank * i] = u[i + ldu * l].conj_();
        }
    }
    // V diag(1/s): V[j, l] = conj(Vt[l, j]); identically zero columns stay 0.
    let mut v_scaled = vec![T::zero(); m * rank];
    for l in 0..rank {
        let inv_s = 1.0 / T::real_part(s[l]);
        for (k, &col) in nz_cols.iter().enumerate() {
            v_scaled[col + m * l] = vt[l + ldvt * k].conj_().scale(inv_s);
        }
    }
    Ok(PinvFactors {
        uh,
        v_scaled,
        s: singular_values,
        n,
        m,
        rank,
    })
}

/// Singular values of a contiguous column-major `n x m` matrix, descending.
///
/// Runs sequentially on the calling thread via [`tenferro_cpu::CpuEngine::serial`].
/// See [`singular_values_with_engine`] to supply a reusable tenferro
/// [`tenferro_tensor::Engine`].
///
/// # Errors
/// Propagates tenferro errors.
pub fn singular_values<T: SvdScalar>(a: &[T], n: usize, m: usize) -> Result<Vec<f64>> {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    singular_values_with_engine(a, n, m, &mut engine)
}

/// Like [`singular_values`], running the SVD on a caller-supplied tenferro
/// [`tenferro_tensor::Engine`] (such as a reused [`tenferro_cpu::CpuEngine`] or
/// a lane from `CpuEngine::with_lanes`).
///
/// # Errors
/// Propagates tenferro errors.
pub fn singular_values_with_engine<T: SvdScalar>(
    a: &[T],
    n: usize,
    m: usize,
    engine: &mut dyn tenferro_tensor::Engine,
) -> Result<Vec<f64>> {
    use tenferro_linalg::LinalgOps;

    let _guard = FpuGuard::new_protect_computation();
    if n.min(m) == 0 {
        return Ok(Vec::new());
    }
    let tensor = TypedTensor::<T>::from_vec_col_major(vec![n, m], a.to_vec())?;
    let s = tensor
        .svdvals(engine)
        .map_err(|e| svd_failed(sampling_matrix((n, m)), e))?;
    Ok(s.host_data()?.iter().map(|&v| T::real_part(v)).collect())
}

/// Condition number `σ_max / σ_min` from the singular values of a fitting matrix
///
/// Conventions shared by the `condition_number` methods of all samplings and
/// by `spir_sampling_get_cond_num`:
/// - `f64::INFINITY` if `σ_min < 1e-15` (numerically singular matrix);
/// - `1.0` if there are no singular values (a matrix with a zero dimension);
/// - `NaN` if any singular value is NaN, so a failed decomposition never
///   yields a plausible finite value.
pub(crate) fn condition_number_from_singular_values(s: &[f64]) -> f64 {
    if s.is_empty() {
        return 1.0;
    }
    if s.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let s_max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
    if s_min.abs() < 1e-15 {
        return f64::INFINITY;
    }
    s_max / s_min
}
