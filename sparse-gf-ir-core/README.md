# sparse-gf-ir-core

Core of [`sparse-gf`](https://crates.io/crates/sparse-gf): statistics and
Matsubara frequencies, the error type, GEMM dispatch, the least-squares
fitters, the `Basis` trait, and sparse sampling in imaginary time
(`TauSampling`) and Matsubara frequency (`MatsubaraSampling`) for any type
that implements `Basis`.

Most users should depend on [`sparse-gf`](https://crates.io/crates/sparse-gf),
which re-exports this crate together with the rest of the library under the
`sparse_gf::` paths used in the guide.

## Documentation

- [Rust User Guide](https://spm-lab.github.io/sparse-ir-rs/): tutorials and
  conventions, written against the current release.
- API reference: [docs.rs/sparse-gf-ir-core](https://docs.rs/sparse-gf-ir-core).
- Source: [SpM-lab/sparse-ir-rs](https://github.com/SpM-lab/sparse-ir-rs).

## License

Dual-licensed under the MIT license and the Apache License (Version 2.0), at
your option.
