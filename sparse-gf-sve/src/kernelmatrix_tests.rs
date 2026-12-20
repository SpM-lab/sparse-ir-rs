//! Tests for kernel matrix discretization

use crate::gauss::legendre;
use crate::kernel::SymmetryType;
use crate::kernelmatrix::matrix_from_gauss;
use crate::test_kernels::ExpKernel;

// ========================================================================
// Basic matrix_from_gauss tests
// ========================================================================

#[test]
fn test_matrix_from_gauss_basic() {
    // 2x2の小さな行列で基本動作確認
    let kernel = ExpKernel::new(1.0);
    let gauss_x = legendre::<f64>(2).reseat(0.0, 1.0);
    let gauss_y = legendre::<f64>(2).reseat(0.0, 1.0);
    let matrix = matrix_from_gauss(&kernel, &gauss_x, &gauss_y, SymmetryType::Even);

    assert_eq!(matrix.matrix.shape().0, 2);
    assert_eq!(matrix.matrix.shape().1, 2);
}

#[test]
fn test_matrix_from_gauss_sizes() {
    let kernel = ExpKernel::new(1.0);

    for n in [2, 4, 8] {
        let gauss_x = legendre::<f64>(n).reseat(0.0, 1.0);
        let gauss_y = legendre::<f64>(n).reseat(0.0, 1.0);
        let matrix = matrix_from_gauss(&kernel, &gauss_x, &gauss_y, SymmetryType::Even);

        assert_eq!(matrix.matrix.shape().0, n);
        assert_eq!(matrix.matrix.shape().1, n);
    }
}

// ========================================================================
// DiscretizedKernel::new shape validation
// ========================================================================

#[test]
fn test_discretized_kernel_new_accepts_matching_shape() {
    use crate::kernelmatrix::DiscretizedKernel;
    use crate::matrix::Mat;

    let gauss_x = legendre::<f64>(3).reseat(0.0, 1.0);
    let gauss_y = legendre::<f64>(4).reseat(0.0, 1.0);
    let matrix = Mat::<f64>::from_elem([3, 4], 1.0);
    let dk =
        DiscretizedKernel::new(matrix, gauss_x, gauss_y, vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
    assert_eq!((dk.nrows(), dk.ncols()), (3, 4));
}

#[test]
fn test_discretized_kernel_new_rejects_wrong_rows_and_columns() {
    use crate::error::{ArrayRole, Error};
    use crate::kernelmatrix::DiscretizedKernel;
    use crate::matrix::Mat;

    let gauss_x = legendre::<f64>(3).reseat(0.0, 1.0);
    let gauss_y = legendre::<f64>(4).reseat(0.0, 1.0);
    // Wrong row count, then wrong column count, then transposed
    for (n, m) in [(2, 4), (3, 5), (4, 3)] {
        let matrix = Mat::<f64>::from_elem([n, m], 1.0);
        let err = DiscretizedKernel::new(
            matrix,
            gauss_x.clone(),
            gauss_y.clone(),
            vec![0.0, 1.0],
            vec![0.0, 1.0],
        )
        .unwrap_err();
        assert_eq!(
            err,
            Error::ShapeMismatch {
                which: ArrayRole::Input,
                expected: vec![3, 4],
                actual: vec![n, m],
            }
        );
    }
}
