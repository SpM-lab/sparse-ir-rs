# sparse-gf-dlr

The discrete Lehmann representation (DLR) of
[`sparse-gf`](https://crates.io/crates/sparse-gf).
`DiscreteLehmannRepresentation::new(beta, wmax, eps)` and `DlrBuilder` choose
the poles by an interpolative decomposition of the logistic kernel, without
building an IR basis. A DLR implements the `Basis` trait, so the sampling
types of `sparse-gf-ir-core` work on it.

Most users should depend on [`sparse-gf`](https://crates.io/crates/sparse-gf),
which re-exports this crate together with the rest of the library under the
`sparse_gf::` paths used in the guide.

## Documentation

- [Rust User Guide](https://spm-lab.github.io/sparse-ir-rs/): tutorials and
  conventions, written against the current release.
- API reference: [docs.rs/sparse-gf-dlr](https://docs.rs/sparse-gf-dlr).
- Source: [SpM-lab/sparse-ir-rs](https://github.com/SpM-lab/sparse-ir-rs).

## License

Dual-licensed under the MIT license and the Apache License (Version 2.0), at
your option.
