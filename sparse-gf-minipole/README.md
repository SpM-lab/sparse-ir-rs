# sparse-gf-minipole

ESPRIT and MiniPole for [`sparse-gf`](https://crates.io/crates/sparse-gf):
compact pole representations of a Green's function from DLR coefficients or
from Matsubara data (L. Zhang and E. Gull, Phys. Rev. B 110, 035154 (2024);
L. Zhang, Y. Yu and E. Gull, Phys. Rev. B 110, 235131 (2024)).

This crate is in the workspace with `publish = false` and is not re-exported
by the `sparse-gf` facade. Use it directly as `sparse_gf_minipole` in the
guide's MiniPole example.

## Documentation

- [Rust User Guide](https://spm-lab.github.io/sparse-ir-rs/): tutorials and
  conventions, written against the current release.
- Source: [SpM-lab/sparse-ir-rs](https://github.com/SpM-lab/sparse-ir-rs).

## License

Dual-licensed under the MIT license and the Apache License (Version 2.0), at
your option.

The ESPRIT and MiniPole code is a port of
[Green-Phys/MiniPole](https://github.com/Green-Phys/MiniPole) (MIT License);
see `LICENSE-THIRD-PARTY`.
