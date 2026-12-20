# sparse-gf-ir-basis

The IR basis of [`sparse-gf`](https://crates.io/crates/sparse-gf): the
logistic and regularized Bose kernels, the Fourier transforms of the singular
functions, and `FiniteTempBasis`. It also builds a DLR from an IR basis
(`DlrFromIr`). The singular value expansion comes from
[`sparse-gf-sve`](https://crates.io/crates/sparse-gf-sve), which this crate
re-exports under its own paths.

Most users should depend on [`sparse-gf`](https://crates.io/crates/sparse-gf),
which re-exports this crate together with the rest of the library under the
`sparse_gf::` paths used in the guide.

## Documentation

- [Rust User Guide](https://spm-lab.github.io/sparse-ir-rs/): tutorials and
  conventions, written against the current release.
- API reference: [docs.rs/sparse-gf-ir-basis](https://docs.rs/sparse-gf-ir-basis).
- Source: [SpM-lab/sparse-ir-rs](https://github.com/SpM-lab/sparse-ir-rs).

## License

Dual-licensed under the MIT license and the Apache License (Version 2.0), at
your option.
