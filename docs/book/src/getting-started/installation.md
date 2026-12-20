# Installation

`sparse-gf` requires **Rust 1.96 or newer**. Add it from crates.io:

```toml
[dependencies]
sparse-gf = "0.16.1"
```

This book is written against `sparse-gf` 0.16. The `sparse-gf` crate re-exports
the IR, DLR and sampling layer the book uses; it is built from crates you can
also depend on directly: `sparse-gf-base` (dense containers, checks and parallel
helpers), `sparse-gf-sve` (the singular value expansion of kernels),
`sparse-gf-ir-core` (statistics, sampling, fitting), `sparse-gf-ir-basis` (the
physical kernels and the IR basis) and `sparse-gf-dlr` (the DLR). ESPRIT and
MiniPole live in the separate `sparse-gf-minipole` crate (workspace only, not
published). To follow the development branch
instead, use the Git dependency, pinned to a tested `rev` for reproducible
projects:

```toml
[dependencies]
sparse-gf = { git = "https://github.com/SpM-lab/sparse-ir-rs", branch = "main" }
```

`sparse-gf` is pure Rust and needs no system libraries: its linear algebra goes
through [faer](https://github.com/sarah-quinones/faer-rs) by default. If you
would rather route the matrix products through the LP64 BLAS already installed
on your machine, turn on the `system-blas` feature:

```toml
[dependencies]
sparse-gf = { version = "0.16.1", features = ["system-blas"] }
```

Both backends implement the same transforms and memory-order contract; the
feature only changes which implementation multiplies the matrices. The
results are not guaranteed to be bit-identical: rounding can differ, and an
ill-conditioned step such as the DLR coefficient transforms can amplify the
difference (about 1e-12 was measured, SpM-lab/sparse-ir-rs#326).

The API reference is at
[docs.rs/sparse-gf](https://docs.rs/sparse-gf/) for the release and
[here](https://spm-lab.github.io/sparse-ir-rs/api/sparse_gf/index.html) for
`main`.
