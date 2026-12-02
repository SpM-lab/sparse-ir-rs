//! Utility functions for SVE computation

use crate::error::Error;
use crate::gauss::Rule;
use crate::interpolation1d::legendre_collocation_matrix;
use crate::kernel::SymmetryType;
use crate::matrix::{Mat, Mat3};
use crate::numeric::CustomNumeric;
use crate::poly::{PiecewiseLegendrePoly, PiecewiseLegendrePolyVector};

/// Remove Gauss weights from SVD matrix
///
/// This function removes the square root of Gauss quadrature weights that were
/// applied before SVD computation. This is the inverse operation of
/// `DiscretizedKernel::apply_weights_for_sve()`.
///
/// # Arguments
///
/// * `matrix` - SVD result matrix (U or V^T)
/// * `weights` - Gauss quadrature weights
/// * `is_row` - If true, remove from rows; if false, remove from columns
///
/// # Returns
///
/// Matrix with weights removed
pub(crate) fn remove_weights<T: CustomNumeric>(
    matrix: &Mat<T>,
    weights: &[T],
    is_row: bool,
) -> Mat<T> {
    let mut result = matrix.clone();

    let shape = *result.shape();
    if is_row {
        // Remove weights from rows (for U matrix)
        for i in 0..shape.0 {
            let sqrt_weight = weights[i].sqrt();
            for j in 0..shape.1 {
                result[[i, j]] = result[[i, j]] / sqrt_weight;
            }
        }
    } else {
        // Remove weights from columns (for V matrix)
        for j in 0..shape.1 {
            let sqrt_weight = weights[j].sqrt();
            for i in 0..shape.0 {
                result[[i, j]] = result[[i, j]] / sqrt_weight;
            }
        }
    }

    result
}

/// Mirror half-domain segment boundaries onto the full domain
///
/// Maps `[0, s_1, ..., s_n]` to `[-s_n, ..., -s_1, -0, s_1, ..., s_n]`.
/// This is the knot layout of the singular functions of a centrosymmetric
/// SVE, so a full-domain discretization built from these segments uses the
/// mirror images of the half-domain segments. A kernel's full-domain
/// [`SVEHints`](crate::kernel::SVEHints) can be built from half-domain ones
/// with it.
///
/// The input must start at zero, as [`half_domain_segments`] returns it.
pub fn mirror_segments_to_full_domain<T: CustomNumeric>(half: &[T]) -> Vec<T> {
    let mut full = Vec::with_capacity((2 * half.len()).saturating_sub(1));
    full.extend(half.iter().rev().map(|&s| -s));
    full.extend(half.iter().skip(1).copied());
    full
}

/// The half-domain segment boundaries the SVE of a centrosymmetric kernel
/// discretizes
///
/// Maps the boundaries of the full domain to `[0, s_1, ..., s_n]`: those in
/// `(0, max]` with 0 added. On boundaries symmetric about 0 this is the
/// inverse of [`mirror_segments_to_full_domain`].
pub fn half_domain_segments<T: CustomNumeric>(full: &[T]) -> Vec<T> {
    std::iter::once(T::zero())
        .chain(full.iter().copied().filter(|&s| s > T::zero()))
        .collect()
}

/// Extend polynomials from [0, xmax] to [-xmax, xmax] using symmetry
///
/// # Arguments
///
/// * `polys` - Polynomials defined on [0, xmax]
/// * `symmetry` - Even or Odd symmetry type
///
/// # Returns
///
/// Polynomials extended to full domain [-xmax, xmax], with `symm` set from
/// `symmetry` and `l` kept unchanged
///
/// # Mathematical Background
///
/// For Even symmetry (sign = +1): f(-x) = f(x)
/// For Odd symmetry (sign = -1): f(-x) = -f(x)
///
/// Legendre polynomial parity: P_n(-x) = (-1)^n P_n(x)
///
/// # Errors
///
/// * [`Error::InvalidParameter`] if a polynomial does not start at x = 0
///   (the half domain [0, xmax]): its mirrored knots would decrease or
///   overlap
/// * The errors of [`PiecewiseLegendrePoly::new`] for the extended knots
pub(crate) fn extend_to_full_domain(
    polys: Vec<PiecewiseLegendrePoly>,
    symmetry: SymmetryType,
) -> Result<Vec<PiecewiseLegendrePoly>, Error> {
    let sign = symmetry.sign() as f64;
    let symm = symmetry.sign(); // Preserve symmetry: +1 for even, -1 for odd

    // Create poly_flip_x: alternating signs for Legendre polynomials
    // This accounts for P_n(-x) = (-1)^n P_n(x)
    let n_poly_coeffs = if !polys.is_empty() {
        polys[0].data.shape().0
    } else {
        return Ok(Vec::new());
    };

    let poly_flip_x: Vec<f64> = (0..n_poly_coeffs)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();

    polys
        .into_iter()
        .map(|poly| {
            if poly.knots[0] != 0.0 {
                return Err(Error::InvalidParameter {
                    name: "polys",
                    value: format!("a polynomial on [{:?}, {:?}]", poly.xmin, poly.xmax),
                    reason: "must be defined on [0, xmax] (the half domain)".to_string(),
                });
            }
            // Create full segments from this polynomial's knots: [-xmax, ..., 0, ..., xmax]
            let full_segments = mirror_segments_to_full_domain(&poly.knots);

            // Normalize by 1/sqrt(2) and convert to f64
            let pos_data =
                Mat::<f64>::from_fn(poly.data.dims(), |idx| poly.data[idx] / 2.0_f64.sqrt());

            // Create negative part by reversing columns and applying signs
            let pos_shape = *pos_data.shape();
            let mut neg_data = Mat::<f64>::from_fn([pos_shape.0, pos_shape.1], |idx| {
                // Reverse column order: map column j to column (n_cols - 1 - j)
                let reversed_col = pos_shape.1 - 1 - idx[1];
                pos_data[[idx[0], reversed_col]]
            });

            // Apply poly_flip_x and sign to negative part
            for (i, &flip_sign) in poly_flip_x.iter().enumerate() {
                let coeff_sign = flip_sign * sign;
                for j in 0..pos_shape.1 {
                    neg_data[[i, j]] *= coeff_sign;
                }
            }

            // Combine negative and positive parts (concatenate along axis 1)
            let combined_data = Mat::<f64>::from_fn([pos_shape.0, pos_shape.1 * 2], |idx| {
                if idx[1] < pos_shape.1 {
                    neg_data[[idx[0], idx[1]]]
                } else {
                    pos_data[[idx[0], idx[1] - pos_shape.1]]
                }
            });

            // Create complete polynomial with full segments
            // Preserve symmetry from even/odd decomposition
            PiecewiseLegendrePoly::new(
                combined_data,
                full_segments,
                poly.l,
                None, // delta_x will be computed automatically
                symm, // Preserve symmetry: +1 for even, -1 for odd
            )
        })
        .collect()
}

/// Convert SVD matrix to piecewise Legendre polynomials
///
/// This function converts SVD results (U or V matrices) to piecewise Legendre
/// polynomial representation.
///
/// # Arguments
///
/// * `u_or_v` - SVD result matrix (rows = Gauss points, cols = singular values)
/// * `segments` - Segment boundaries
/// * `gauss_rule` - Gauss quadrature rule
/// * `n_gauss` - Number of Gauss points per segment
///
/// # Returns
///
/// Vector of piecewise Legendre polynomials. The `k`-th polynomial has `l = k`,
/// its column in `u_or_v`; for a centrosymmetric SVE that is the index within
/// the even or odd block, which `merge_results` renumbers.
///
/// # Errors
///
/// * [`Error::InvalidParameter`] if `segments` has fewer than 2 entries
/// * The errors of [`PiecewiseLegendrePoly::new`] for the segments
pub(crate) fn svd_to_polynomials<T: CustomNumeric>(
    u_or_v: &Mat<T>,
    segments: &[T],
    gauss_rule: &Rule<f64>,
    n_gauss: usize,
) -> Result<Vec<PiecewiseLegendrePoly>, Error> {
    if segments.len() < 2 {
        return Err(Error::InvalidParameter {
            name: "segments",
            value: format!("{} boundaries", segments.len()),
            reason: "must have at least 2 entries".to_string(),
        });
    }
    let n_segments = segments.len() - 1;
    let n_svals = u_or_v.shape().1;
    let n_rows = u_or_v.shape().0;

    // Reshape to 3D: (n_gauss, n_segments, n_svals)
    // Rows beyond the row count of u_or_v (if any) are left as zero
    let mut tensor_3d = Mat3::<f64>::zeros([n_gauss, n_segments, n_svals]);
    for i in 0..n_gauss {
        for j in 0..n_segments {
            for k in 0..n_svals {
                let row_idx = j * n_gauss + i;
                if row_idx < n_rows {
                    tensor_3d[[i, j, k]] = u_or_v[[row_idx, k]].to_f64();
                } else {
                    tensor_3d[[i, j, k]] = 0.0;
                }
            }
        }
    }

    // Create Legendre collocation matrix
    let cmat = legendre_collocation_matrix(gauss_rule);

    // Transform to Legendre basis
    let cmat_shape = *cmat.shape();
    let mut u_data = Mat3::<f64>::zeros([cmat_shape.0, n_segments, n_svals]);
    for j in 0..n_segments {
        for k in 0..n_svals {
            for i in 0..cmat_shape.0 {
                let mut sum = 0.0;
                for l in 0..n_gauss {
                    sum += cmat[[i, l]] * tensor_3d[[l, j, k]];
                }
                u_data[[i, j, k]] = sum;
            }
        }
    }

    // Apply segment length normalization: sqrt(0.5 * delta_segment)
    let mut dsegs = Vec::new();
    for i in 0..segments.len() - 1 {
        dsegs.push(segments[i + 1].to_f64() - segments[i].to_f64());
    }

    let u_data_shape = *u_data.shape();
    for j in 0..n_segments {
        let norm = (0.5 * dsegs[j]).sqrt();
        for i in 0..u_data_shape.0 {
            for k in 0..n_svals {
                u_data[[i, j, k]] *= norm;
            }
        }
    }

    // Create polynomials
    let mut polys = Vec::new();
    let knots: Vec<f64> = segments.iter().map(|&x| x.to_f64()).collect();
    let delta_x: Vec<f64> = knots.windows(2).map(|w| w[1] - w[0]).collect();

    for k in 0..n_svals {
        // Extract data for this singular value: (n_coeffs, n_segments)
        let u_data_shape = u_data.shape();
        let mut data = Mat::<f64>::zeros([u_data_shape.0, n_segments]);
        for i in 0..u_data_shape.0 {
            for j in 0..n_segments {
                data[[i, j]] = u_data[[i, j, k]];
            }
        }

        polys.push(PiecewiseLegendrePoly::new(
            data,
            knots.clone(),
            k as i32,
            Some(delta_x.clone()),
            0, // no symmetry
        )?);
    }

    Ok(polys)
}

/// Make the piecewise Legendre polynomials continuous at their interior
/// knots by the L2-minimal change of their coefficients
///
/// Each segment is fitted independently: its Legendre coefficients are the
/// L2 projection of the singular vector sampled at the Gauss points of that
/// segment.  In `f64`, the component of the sampled vector along the smallest
/// singular directions carries the rounding error of the SVD, so the two
/// one-sided limits at a knot differ by up to ~`1e-8` for the SVE of the IR
/// kernels.  A downstream method that resolves the function adaptively sees
/// that jump as a discontinuity.
///
/// This projects the coefficients onto the subspace whose segments agree at
/// every interior knot where the jump is numerical, minimizing the L2
/// distance from the unconstrained fit.  It is a property of the fit, not a
/// post-processing of its values:
/// inside each segment the polynomial still reproduces the kernel to the
/// working accuracy.  Only the modes the working precision resolves are
/// corrected: the first `rank` singular functions, where
/// `rank = # { l : s[l] / s[0] >= max(epsilon, FLOAT64_MIN_EPSILON) }`.
/// This is the rank [`SVEResult::truncate(None)`](crate::sve::SVEResult::truncate)
/// keeps when the SVE runs at its safe `f64` epsilon.  Higher modes keep the
/// unconstrained per-segment fit bit-for-bit; they are below the accuracy the
/// `f64` SVE can promise and correcting them would move sampling points
/// selected from the full SVE.  The singular values are untouched.
///
/// The constraints couple neighboring segments only, so their normal matrix
/// is tridiagonal and the correction costs `O(n_segments · n_coeffs)` per
/// polynomial.  Call it only for the `f64` working precision; the
/// double-double fit is left unchanged (see [`is_f64_precision`]).
pub(crate) fn enforce_c0_continuity<T: CustomNumeric>(
    polys: &mut [PiecewiseLegendrePoly],
    s: &[T],
    epsilon: f64,
) {
    if polys.is_empty() || s.is_empty() {
        return;
    }
    let s0 = s[0].to_f64();
    if !(s0 > 0.0) {
        return;
    }
    let floor = epsilon.max(crate::sve::types::FLOAT64_MIN_EPSILON);
    let threshold = floor * s0;
    let retained = s
        .iter()
        .take_while(|&&value| value.to_f64() >= threshold)
        .count();
    debug_assert_eq!(polys.len(), s.len());
    if retained == 0 {
        return;
    }

    // A knot whose one-sided limits differ by more than this fraction of the
    // function's magnitude is a discontinuity of the kernel, not rounding.
    // The f64 fit of a continuous kernel jumps by ~1e-8 of its magnitude;
    // a kernel such as a step function jumps by O(1).
    const GENUINE_JUMP: f64 = 1e-7;

    for poly in polys.iter_mut().take(retained) {
        let n = poly.polyorder();
        let nseg = poly.data().shape().1;
        if nseg < 2 || n == 0 {
            continue;
        }
        let m = nseg - 1;
        let inv_sqrt_delta: Vec<f64> = poly.delta_x().iter().map(|&d| 1.0 / d.sqrt()).collect();
        let inv_delta_sq: Vec<f64> = inv_sqrt_delta.iter().map(|v| v * v).collect();

        // One-sided limits at the ends of every segment, in the same
        // normalization as the stored data (`√2` omitted).
        let d = poly.data().as_slice();
        let mut left = vec![0.0; nseg];
        let mut right = vec![0.0; nseg];
        for j in 0..nseg {
            for i in 0..n {
                let alt = if i % 2 == 0 { 1.0 } else { -1.0 };
                let v = d[i + j * n];
                left[j] += alt * v;
                right[j] += v;
            }
            left[j] *= inv_sqrt_delta[j];
            right[j] *= inv_sqrt_delta[j];
        }
        let scale = left
            .iter()
            .chain(&right)
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        let threshold = GENUINE_JUMP * scale.max(f64::MIN_POSITIVE);

        // Constraints at knots where the jump is numerical (at most
        // `threshold`).  A genuine discontinuity of the kernel is kept.
        let selected: Vec<usize> = (0..m)
            .filter(|&j| (left[j + 1] - right[j]).abs() <= threshold)
            .collect();
        if selected.is_empty() {
            continue;
        }

        // The constraint matrix A (one row per selected knot) has, in the
        // stored coefficients d (function value = Σ d_i P_i(x̂) √(2/Δ)), a
        // +1/√Δ_j on the right end of segment j and -(-1)^i/√Δ_{j+1} on the
        // left end of segment j + 1.  With the L2 metric M = diag(2/(2i+1))
        // per segment, S = A M^{-1} A^T is tridiagonal; dropping rows leaves
        // a principal submatrix (zeros where selected knots are not
        // adjacent).
        let q: f64 = (0..n).map(|i| 2.0 / (2 * i + 1) as f64).sum();
        let q_alt: f64 = (0..n)
            .map(|i| {
                let v = 2.0 / (2 * i + 1) as f64;
                if i % 2 == 0 { v } else { -v }
            })
            .sum();

        let nsel = selected.len();
        let mut diag = vec![0.0; nsel];
        let mut off = vec![0.0; nsel.saturating_sub(1)];
        for (k, &j) in selected.iter().enumerate() {
            diag[k] = q * (inv_delta_sq[j] + inv_delta_sq[j + 1]);
            if k + 1 < nsel && selected[k + 1] == j + 1 {
                off[k] = -q_alt * inv_delta_sq[j + 1];
            }
        }

        let mut y = vec![0.0; nsel];
        for (k, &j) in selected.iter().enumerate() {
            let mut left_next = 0.0;
            for i in 0..n {
                let alt = if i % 2 == 0 { 1.0 } else { -1.0 };
                left_next += alt * d[i + (j + 1) * n];
            }
            y[k] = right[j] - left_next * inv_sqrt_delta[j + 1];
        }

        let z = solve_tridiagonal(&diag, &off, &y);
        let mut z_at = vec![None; m];
        for (k, &j) in selected.iter().enumerate() {
            z_at[j] = Some(z[k]);
        }

        let mut corrected = poly.data().clone();
        for j in 0..nseg {
            for i in 0..n {
                let alt = if i % 2 == 0 { 1.0 } else { -1.0 };
                let mut corr = 0.0;
                if j > 0 {
                    if let Some(zl) = z_at[j - 1] {
                        corr -= alt * inv_sqrt_delta[j] * zl;
                    }
                }
                if j < m {
                    if let Some(zr) = z_at[j] {
                        corr += inv_sqrt_delta[j] * zr;
                    }
                }
                let minv = 2.0 / (2 * i + 1) as f64;
                corrected[[i, j]] = d[i + j * n] - minv * corr;
            }
        }
        *poly = poly.with_data(corrected);
    }
}

/// Solve a symmetric positive definite tridiagonal system by the Thomas
/// algorithm
fn solve_tridiagonal(diag: &[f64], off: &[f64], y: &[f64]) -> Vec<f64> {
    let m = diag.len();
    if m == 0 {
        return Vec::new();
    }
    let mut d = y.to_vec();
    let mut b = diag.to_vec();
    for i in 1..m {
        let w = off[i - 1] / b[i - 1];
        b[i] -= w * off[i - 1];
        d[i] -= w * d[i - 1];
    }
    let mut x = vec![0.0; m];
    x[m - 1] = d[m - 1] / b[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = (d[i] - off[i] * x[i + 1]) / b[i];
    }
    x
}

/// Canonicalize singular function signs
///
/// Fix the gauge freedom in SVD by demanding u[l](xmax) >= 0, where xmax is
/// the right end of the domain of u[l]. The pairs (u[l], v[l]) are flipped
/// together.
pub(crate) fn canonicalize_signs(
    u_polys: Vec<PiecewiseLegendrePoly>,
    v_polys: Vec<PiecewiseLegendrePoly>,
) -> (Vec<PiecewiseLegendrePoly>, Vec<PiecewiseLegendrePoly>) {
    u_polys
        .into_iter()
        .zip(v_polys)
        .map(|(u, v)| {
            if u.evaluate(u.xmax) < 0.0 {
                (u.negated(), v.negated())
            } else {
                (u, v)
            }
        })
        .unzip()
}

/// Singular functions and values of one SVD block: `(u, s, v)`
///
/// Plain vectors, unlike [`PiecewiseLegendrePolyVector`], can be empty.
pub(crate) type SvdBlock = (
    Vec<PiecewiseLegendrePoly>,
    Vec<f64>,
    Vec<PiecewiseLegendrePoly>,
);

/// Merge even and odd SVE results
///
/// Either block may be empty (a `PiecewiseLegendrePolyVector` built through
/// its public field): truncating an SVE can remove all singular values of one
/// parity.
///
/// # Arguments
///
/// * `result_even` - (u, s, v) for even symmetry
/// * `result_odd` - (u, s, v) for odd symmetry
/// * `epsilon` - Accuracy parameter
///
/// # Returns
///
/// Merged SVEResult with singular values sorted in decreasing order. The `l`
/// of each returned polynomial is its position in this merged result, not
/// its index within the even or odd block.
///
/// # Errors
///
/// [`Error::EmptyInput`] if both blocks are empty: an SVE result has at least
/// one singular value
pub(crate) fn merge_results(
    result_even: (
        PiecewiseLegendrePolyVector,
        Vec<f64>,
        PiecewiseLegendrePolyVector,
    ),
    result_odd: (
        PiecewiseLegendrePolyVector,
        Vec<f64>,
        PiecewiseLegendrePolyVector,
    ),
    epsilon: f64,
) -> Result<crate::sve::SVEResult, Error> {
    let (u_even, s_even, v_even) = result_even;
    let (u_odd, s_odd, v_odd) = result_odd;
    merge_blocks(
        (u_even.polyvec, s_even, v_even.polyvec),
        (u_odd.polyvec, s_odd, v_odd.polyvec),
        epsilon,
    )
}

/// [`merge_results`] on plain vectors
///
/// The SVE strategy keeps each block in plain vectors until this merge, so
/// that a block emptied by truncation is merged like any other: keeping only
/// the largest singular value (`max_num_svals = Some(1)`, or `cutoff =
/// Some(1.0)`) leaves the odd block empty.
///
/// # Errors
///
/// [`Error::EmptyInput`] if both blocks are empty
pub(crate) fn merge_blocks(
    result_even: SvdBlock,
    result_odd: SvdBlock,
    epsilon: f64,
) -> Result<crate::sve::SVEResult, Error> {
    use crate::sve::SVEResult;

    let (u_even, s_even, v_even) = result_even;
    let (u_odd, s_odd, v_odd) = result_odd;
    if s_even.is_empty() && s_odd.is_empty() {
        return Err(Error::EmptyInput {
            name: "singular values",
        });
    }

    // Create indices with symmetry info
    let mut indices: Vec<(usize, bool)> = Vec::new();
    for i in 0..s_even.len() {
        indices.push((i, true)); // true = even
    }
    for i in 0..s_odd.len() {
        indices.push((i, false)); // false = odd
    }

    // Sort by singular values (descending)
    indices.sort_by(|a, b| {
        let s_a = if a.1 { s_even[a.0] } else { s_odd[a.0] };
        let s_b = if b.1 { s_even[b.0] } else { s_odd[b.0] };
        s_b.partial_cmp(&s_a).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Build sorted arrays.
    //
    // Each polynomial still carries `l = idx`, its column in the even or odd
    // SVD block (see `svd_to_polynomials`). Renumber it to its position in the
    // merged result, so that `l` is the index of the singular function for
    // every SVE result (convention-matched with SparseIR.jl v1
    // `postprocess(::CentrosymmSVE)`, which sets `l = i - 1` after sorting).
    // `PiecewiseLegendreFT` takes the parity (-1)^l from it; that equals
    // `symm` because the even and odd singular values interlace.
    let mut u_polys = Vec::new();
    let mut v_polys = Vec::new();
    let mut s_sorted = Vec::new();

    for (l, (idx, is_even)) in indices.into_iter().enumerate() {
        let (u_block, s_block, v_block) = if is_even {
            (&u_even, &s_even, &v_even)
        } else {
            (&u_odd, &s_odd, &v_odd)
        };
        let l = l as i32;
        u_polys.push(PiecewiseLegendrePoly {
            l,
            ..u_block[idx].clone()
        });
        v_polys.push(PiecewiseLegendrePoly {
            l,
            ..v_block[idx].clone()
        });
        s_sorted.push(s_block[idx]);
    }

    // Canonicalize signs: ensure u[l](xmax) >= 0. The merged blocks are not
    // empty (checked above) and share their knots, so the vectors are built
    // through their field.
    let (canonical_u, canonical_v) = canonicalize_signs(u_polys, v_polys);
    SVEResult::new(
        PiecewiseLegendrePolyVector::from_polys_unchecked(canonical_u),
        s_sorted,
        PiecewiseLegendrePolyVector::from_polys_unchecked(canonical_v),
        epsilon,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_remove_weights() {
        let matrix = Mat::<f64>::from_fn([2, 2], |idx| (idx[0] * 2 + idx[1] + 1) as f64);
        let weights = vec![1.0, 4.0];

        let result = remove_weights(&matrix, &weights, true);

        // Both U and V: remove from rows (Gauss points)
        // First row: [1.0, 2.0] / sqrt(1.0) = [1.0, 2.0]
        // Second row: [3.0, 4.0] / sqrt(4.0) = [1.5, 2.0]
        assert!((result[[0, 0]] - 1.0).abs() < 1e-10);
        assert!((result[[0, 1]] - 2.0).abs() < 1e-10);
        assert!((result[[1, 0]] - 1.5).abs() < 1e-10);
        assert!((result[[1, 1]] - 2.0).abs() < 1e-10);
    }
}
