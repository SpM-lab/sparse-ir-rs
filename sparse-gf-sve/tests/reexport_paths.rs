//! Public SVE paths kept after moving the matrix types to `sparse-gf-base`.

#[test]
fn matrix_paths_at_crate_root() {
    let m: sparse_gf_sve::Mat<f64> = sparse_gf_sve::mat![[1.0, 2.0], [3.0, 4.0]];
    assert_eq!(m[[1, 0]], 3.0);
    let _: Option<sparse_gf_sve::Mat3<f64>> = None;
}
