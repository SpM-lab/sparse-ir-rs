# Release Workflow Evaluation for `sparse-ir-rs`

This document evaluates release orchestration and Julia binary distribution
options for `SpM-lab/sparse-ir-rs` (see issue `#172` and downstream discussion
in `SpM-lab/SparseIR.jl#122`) and records a single recommended direction.

## Current Release Facts

- **Crate naming (since 2026-12-20)**: The workspace publishes seven crates in
  dependency order under the `sparse-gf-*` family — `sparse-gf-base`,
  `sparse-gf-sve`, `sparse-gf-core`, `sparse-gf-dlr`, `sparse-gf-ir`,
  `sparse-gf`, and the C ABI crate `sparse-gf-capi` (producing
  `libsparse_gf_capi.{so,dylib}` / `sparse_gf_capi.dll`). `sparse-gf-minipole`
  is unpublished (`publish = false`).
- **Tag naming**: Release tags use `sparse-gf-vX.Y.Z` (for example,
  `sparse-gf-v0.16.1`).
- **Source of truth**: `crates.io` is the authoritative release record. The
  current published version is `0.16.1`.
- **Observed workflow/recipe drift (current baseline)**: As of this
  investigation, `.github/workflows/manual-release.yml` still creates
  `v${version}` tags and expects `secrets.CRATES_IO_TOKEN`;
  `.github/workflows/publish-libsparseir-reusable.yml` and
  `julia/update_build_tarballs.jl` still match `v*` tags; and upstream
  `JuliaPackaging/Yggdrasil/L/libsparseir/build_tarballs.jl` still references
  the pre-rename `v0.16.1` commit (`13ddd273`, `tag = "v$(version)"`) and
  `libsparse_ir_capi`, while in-repo `julia/build_tarballs.jl` already names
  `sparse-gf-capi` / `libsparse_gf_capi` and includes
  `require_macos_sdk("11.0")` but still pins `tag = "v$(version)"` and commit
  `13ddd273` (whose tree carries `sparse-ir-capi` / `libsparse_ir_capi`), so
  the in-repo recipe cannot build as written until the pinned source is bumped
  to a post-rename commit/tag. These gaps are noted here as follow-up work and
  are not modified by this document.

---

## Comparison of Release Options

The three options below span two coupled concerns: **release gating**
(Option (a)) and **Julia binary packaging and distribution** (Option (b) vs.
Option (c)).

| Dimension | (a) Manual `workflow_dispatch` gated on `cargo publish` | (b) BinaryBuilder.jl artifact tarballs only on GitHub Releases (no JLL) | (c) Existing `JuliaPackaging/Yggdrasil` (`libsparseir_jll`) |
| --- | --- | --- | --- |
| Primary role | Release gate & post-publish dispatch | Self-hosted binary distribution | Standard Julia ecosystem binary distribution |
| Time to binary availability | Immediate gate once crates are live | Minutes–hours (GHA build time + `SparseIR.jl` AutoMerge) | Hours–days median (human Yggdrasil PR review; tail of 1–2+ weeks) |
| Credential exposure | None in CI if publish runs via lead `crate_publish` (high risk if `CRATES_IO_TOKEN` lives in GHA) | GitHub Release write token; cross-repo bot token if opening `SparseIR.jl` bump PRs | App token scoped to `SpM-lab/sparse-ir-rs` and `SpM-lab/Yggdrasil` |
| Maintenance burden | Low (single workflow + preflight scripts) | High (GHA sandbox, 7-platform matrix, `Artifacts.toml` generator, `SparseIR.jl` loader/fallback) | Low (single `build_tarballs.jl` recipe; Yggdrasil owns runners & JLL registration) |
| Ecosystem integration | N/A (upstream Rust gate) | Custom `Artifacts.toml` in `SparseIR.jl`; manual `libblastrampoline` handling | Native JLLWrappers, Pkg server caching, automatic `libblastrampoline_jll` compat |

### Option (a): Manual `workflow_dispatch` Release Workflow Gated on `cargo publish`

A manually triggered GitHub Actions workflow (`workflow_dispatch`) checks out a
specified ref (`release_ref`), validates version/metadata consistency, and
advances to tagging (`sparse-gf-vX.Y.Z`) and downstream binary distribution
**only after** all seven `sparse-gf-*` crates at `X.Y.Z` are published on
`crates.io`.

- **Pros**:
  - Enforces `crates.io` as the single source of truth: tags and binary builds
    cannot precede or diverge from published Rust source.
  - Explicit human trigger with `release_ref`, `expected_version`, and
    confirmation prevents accidental releases from routine merges to `main`.
  - Natural place to run preflight checks (`check_version.py`,
    `scripts/check_publish_metadata.py`), crates.io visibility checks, tag
    creation, and downstream dispatch (Yggdrasil branch update, PyPI, conda).
- **Cons**:
  - Putting `cargo publish` directly inside GitHub Actions requires storing a
    long-lived `CRATES_IO_TOKEN` in repository secrets, widening the blast
    radius if CI credentials or workflow permissions are compromised.
  - Because `crates.io` publishes seven crates sequentially in dependency order,
    a mid-chain failure requires manual recovery (publishing only remaining
    crates or bumping the version).
  - Tag pushes made with `GITHUB_TOKEN` do not trigger tag-based workflows, so
    separate channels (`PublishPyPI.yml`, `publish_conda.yml`) still need
    explicit dispatch.
- **Required work**:
  - Decouple the `cargo publish` step from GHA secrets so that publication runs
    through the lead's `crate_publish` operation and the GHA workflow verifies
    crates.io visibility of all seven `sparse-gf-*` crates before tagging
    `sparse-gf-vX.Y.Z` and dispatching downstream jobs.
  - Update tag pattern handling from `vX.Y.Z` to `sparse-gf-vX.Y.Z` in
    `manual-release.yml`, `publish-libsparseir-reusable.yml`,
    `julia/update_build_tarballs.jl`, and `julia/build_tarballs.jl`.
- **Failure impact**:
  - **Preflight failure**: Stops cleanly with zero external side effects (no
    published crates, no tags, no binary releases).
  - **Mid-chain crates.io failure**: Previously published crates in the chain
    are immutable on `crates.io`; no tag or binary distribution runs until
    publication completes, preventing broken downstream artifacts, though the
    operator must finish publishing the remaining crates or bump the version.
  - **Downstream dispatch failure**: `crates.io` and the `sparse-gf-vX.Y.Z` tag
    remain valid; downstream jobs can be re-dispatched idempotently against the
    same tag.

### Option (b): BinaryBuilder.jl Artifact Tarballs Only on GitHub Releases (No JLL)

Run Yggdrasil's BinaryBuilder.jl pipeline inside GitHub Actions (pinned to a
Yggdrasil checkout so `platforms/macos_sdks.jl` and
`.ci/bb1_project/generate_platforms.jl` are available), build the 7 target
platforms in parallel, run `BinaryBuilder.rebuild_jll_package` to produce
`Artifacts.toml` (skipping `push_jll_package` and `register_jll`), and upload
only the platform tarballs, checksums, and `Artifacts.toml` to an immutable
GitHub Release (tagged e.g. `libsparseir-vX.Y.Z+N`). `SparseIR.jl` then
consumes `Artifacts.toml` directly.

- **Pros**:
  - Eliminates waiting for human Yggdrasil maintainer review on bug-fix
    releases; once tarballs upload, a `SparseIR.jl` patch release goes through
    General AutoMerge automatically.
  - Keeps BinaryBuilder.jl's reproducible cross-compilation environment across
    all 7 target platforms without maintaining a custom `_jll` package (which
    General AutoMerge rejects unless registered by `jlbuild`).
  - Pairs `SparseIR.jl`'s generated `C_API.jl` 1-to-1 with an exact
    `sparse-gf-capi` binary commit instead of a broad JLL compat range.
  - Additive in principle: the same `build_tarballs.jl` can still be submitted
    upstream to Yggdrasil.
- **Cons**:
  - **Unverified runner feasibility**: Stock GitHub-hosted `ubuntu-latest`
    runners (Ubuntu 24.04+) restrict unprivileged user namespaces.
    `BinaryBuilderBase`'s `UserNSRunner` falls back to privileged mode via
    `sudo`, which has not yet been validated end-to-end on GitHub Actions for
    this recipe (an external precedent, `RelationalAI/iceberg_rust_ffi_jll.jl`,
    had failing 2026 runs with expired logs; `EnzymeAD/ReactantBuilder` relies
    on self-hosted privileged runners).
  - **High maintenance and debugging cost**: `sparse-ir-rs` must maintain a
    pinned Yggdrasil runner harness and 7-platform matrix; `SparseIR.jl` must
    maintain custom `Artifacts.toml` loading, `libblastrampoline` preloading,
    and a `Scratch.jl` / `cargo` fallback.
  - **Weaker `libblastrampoline` lifecycle**: Without a JLL, `SparseIR.jl` must
    mirror `libblastrampoline_jll` compat manually; if a future Julia ships an
    incompatible `libblastrampoline` major version, old `SparseIR.jl` releases
    cannot be fixed by a Yggdrasil `+1` rebuild.
  - **Ecosystem friction**: Collaborator feedback in `SparseIR.jl#122` notes
    that `sparse-ir` is a mature scientific library where downstream users adopt
    updates cautiously for reproducibility, making a non-standard binary channel
    surprising and harder to support.
- **Required work**:
  - Run a feasibility spike building `x86_64-linux-gnu` and
    `aarch64-apple-darwin` on `ubuntu-latest` to verify sandbox behavior, disk
    usage, and wall-clock time.
  - Build and maintain a multi-job GHA workflow (pinned Yggdrasil checkout,
    `--meta-json` with `GITHUB_TOKEN=""`, per-platform jobs, asset upload,
    `rebuild_jll_package`, and checksum/audit verification).
  - Implement all `SparseIR.jl` migration items listed in the downstream section
    below, including macOS `@rpath` and Windows `libblastrampoline-5.dll`
    preload verification.
- **Failure impact**:
  - **Runner / sandbox breakage**: GitHub runner image updates can silently
    break BinaryBuilder's sandbox across all platforms until fixed.
  - **Asset mutability hazard**: Deleting or overwriting an uploaded GitHub
    Release tarball immediately breaks every installed `SparseIR.jl` version
    whose `Artifacts.toml` pins that `sha256` and `git-tree-sha1`.
  - **Partial platform failures**: A broken target either blocks the release or
    pushes users on that platform onto the `cargo` fallback (which requires a
    local C linker and Rust toolchain).
  - **Missing runtime dependency compat**: Surfaces at package load time
    (`dlopen` failure) rather than cleanly during `Pkg.resolve()`.

### Option (c): Existing `JuliaPackaging/Yggdrasil` Route (`libsparseir_jll`)

Continue distributing prebuilt Julia binaries through `JuliaPackaging/Yggdrasil`
(`L/libsparseir/build_tarballs.jl`), which builds `libsparseir_jll` on
Yggdrasil's own BinaryBuilder infrastructure and registers it in the General
registry.

What the current upstream Yggdrasil recipe
(`JuliaPackaging/Yggdrasil/L/libsparseir/build_tarballs.jl`) does:
- Builds `libsparseir` `v0.16.1` from `SpM-lab/sparse-ir-rs` commit
  `13ddd273ee0b151788f31008b7692e6b10574808` (`tag = "v$(version)"`) with
  `compilers=[:c, :rust]`, `julia_compat="1.10"`, and
  `require_macos_sdk("11.0")` (from `platforms/macos_sdks.jl`, needed for
  `x86_64-apple-darwin`).
- Compiles the C API using `cargo build --release --features system-blas,bundled-libm`
  with `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`,
  `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`, `CARGO_BUILD_JOBS=2`, and
  `RUSTFLAGS="-C target-feature=+fma ..."` linking `-lblastrampoline`
  (`-lblastrampoline-5` on mingw), depending on `libblastrampoline_jll`
  (`compat="5.4.0"`). Note that upstream Yggdrasil still installs
  `libsparse_ir_capi` from `sparse-ir-capi` (`v0.16.1`), whereas in-repo
  `julia/build_tarballs.jl` already targets `libsparse_gf_capi`
  (`sparse-gf-capi`).
- Filters `supported_platforms()` to drop `x86_64`/`aarch64`-linux-musl,
  `aarch64-freebsd`, `armv6l`, `armv7l`, `i686`, and `riscv64`, producing 7
  target platforms (`x86_64`/`aarch64`/`powerpc64le`-linux-gnu,
  `x86_64`/`aarch64`-apple-darwin, `x86_64-unknown-freebsd`,
  `x86_64-w64-mingw32`), exporting only `LibraryProduct("libsparse_ir_capi",
  :libsparseir)` in `products` (while copying `sparseir.h` to `includedir`).

- **Pros**:
  - Matches Julia user and maintainer expectations: standard JLL distribution,
    automatic Pkg server mirroring, and JLLWrappers handling of
    `libblastrampoline_jll` loading, `@rpath`, and Windows DLL paths.
  - Automatic install-time dependency resolution (`libblastrampoline_jll`
    compat); a Yggdrasil `+1` rebuild fixes older `SparseIR.jl` releases without
    touching `SparseIR.jl`.
  - Zero BinaryBuilder runner or sandbox infrastructure to operate in
    `sparse-ir-rs`.
  - Existing automation (`publish-libsparseir-reusable.yml`) already prepares
    the Yggdrasil fork branch from the release tag.
- **Cons**:
  - Human Yggdrasil maintainer review adds variable latency: the histogram
    measured in `SparseIR.jl#122` (`n = 963` non-new-package PRs) shows ~81%
    of updates merge within 2 days, ~11% take 2–7 days (75 PRs, ~8%, in
    3–7 days), and ~8% (73 PRs) exceed 1 week (~15% take 3 days or longer).
  - Copying an out-of-sync in-repo `julia/build_tarballs.jl` over upstream
    Yggdrasil can accidentally regress recipe fixes (for example, dropping
    `x86_64-apple-darwin` if `require_macos_sdk("11.0")` is missing).
  - Broad `libsparseir_jll` compat ranges in `SparseIR.jl` can pull in newer
    JLL releases not explicitly tested against that `SparseIR.jl` version
    (mitigable via tighter compat bounds when ABI changes occur).
- **Required work**:
  - Keep the in-repo `julia/build_tarballs.jl` synchronized with upstream
    `JuliaPackaging/Yggdrasil/L/libsparseir/build_tarballs.jl` (preserving
    `require_macos_sdk("11.0")` and updating `libsparse_gf_capi` /
    `sparse-gf-vX.Y.Z` for the next release).
  - Update `publish-libsparseir-reusable.yml` and
    `julia/update_build_tarballs.jl` for `sparse-gf-vX.Y.Z` tags.
  - Optionally add a lightweight, documented local-library override path in
    `SparseIR.jl` (e.g., via `Preferences.jl` or environment variable) so power
    users who cannot wait for a Yggdrasil PR can load a locally built
    `libsparse_gf_capi`.
- **Failure impact**:
  - **Yggdrasil review delay**: Delays Julia binary delivery only; `crates.io`,
    PyPI, conda, and local source builds remain unaffected.
  - **Build failure on a platform**: Caught in Yggdrasil CI before merge;
    existing `libsparseir_jll` versions stay intact and usable.
  - **Recipe sync drift**: Can drop a platform on the next automated branch
    push unless in-repo `julia/build_tarballs.jl` is audited against upstream
    before opening the Yggdrasil PR.

---

## Recommendation

**Adopt Option (a)'s `crates.io`-gated manual release discipline paired with
Option (c) (`JuliaPackaging/Yggdrasil` / `libsparseir_jll`) as the primary
Julia binary distribution channel, and defer Option (b) (GitHub-hosted
BinaryBuilder artifact tarballs without a JLL).**

This recommendation preserves the core invariant of `#172` — `crates.io` is the
release source of truth and binary distribution only starts after all seven
`sparse-gf-*` crates at `X.Y.Z` are published — without taking on the unverified
GitHub Actions BinaryBuilder sandbox risk, `Artifacts.toml` asset-immutability
burden, and `SparseIR.jl` loader complexity of Option (b). For a stable
scientific library like `sparse-ir`, Yggdrasil's typical hours-to-two-day merge
latency is a favorable trade-off for standard JLL tooling, automatic
`libblastrampoline_jll` compatibility management, and zero custom cross-build
runner infrastructure; rare urgent cases can be served by a simple local-library
override in `SparseIR.jl`.

### `cargo publish` Gate and Credential Boundary

Although successful `cargo publish` is the mandatory gate before tagging
`sparse-gf-vX.Y.Z` and triggering binary distribution, **GitHub Actions
workflows must not hold a `crates.io` publish token**. Instead, publishing the
seven `sparse-gf-*` crates (through `sparse-gf-capi`) is performed by the
release lead via `crate_publish`, using a token stored in the macOS Keychain
with mandatory owner approval for every publish. Once `crate_publish` succeeds
and `crates.io` serves the published version (currently `0.16.1` for the latest
release), the manual `workflow_dispatch` workflow treats `crates.io` visibility
as its preflight gate: it verifies that all seven `sparse-gf-*` crates are live
at `X.Y.Z`, checks that the `sparse-gf-vX.Y.Z` tag matches the released commit,
and only then dispatches downstream binary distribution (Yggdrasil fork branch
update, PyPI, and conda).

### Runtime Dependency Policy and CI Audit

Regardless of whether binaries ship via Option (c) or a future Option (b), the
runtime shared-library dependency contract for `libsparse_gf_capi` should be
explicit and enforced in CI:

- **Allowed runtime dependencies**:
  - Standard OS C runtime / system libraries (`libc`, `libm`/`libSystem`,
    `libdl`, `libpthread`, Windows UCRT/kernel32). Note that building with
    `bundled-libm` already isolates elementary-function numerics from host
    `libm` differences, and `[profile.release]` strips DWARF (`strip =
    "debuginfo"`).
  - `libblastrampoline` (`libblastrampoline.so.5` / `libblastrampoline.5.dylib`
    / `libblastrampoline-5.dll`) **only** when compiled with
    `--features system-blas`. (Because `SparseIR.jl` injects Julia's BLAS
    pointers at runtime via `spir_gemm_backend_new_from_fblas_*`, dropping
    `system-blas` from the Julia binary recipe in a future change would remove
    even this dependency and eliminate `libblastrampoline_jll` coupling.)
- **Enforcement**: Run an allowlist check in CI on every produced shared library
  (`readelf -d` on Linux, `otool -L` on macOS, `dumpbin /DEPENDENTS` on Windows)
  in addition to BinaryBuilder's built-in auditor, failing the job if an
  unexpected shared library (such as OpenBLAS, `libstdc++`, or an unpinned
  system library) appears in `DT_NEEDED` / load commands.

### When to Revisit Option (b)

Reconsider Option (b) only if all three conditions are met: (1) Yggdrasil merge
latency repeatedly blocks real, time-sensitive `SparseIR.jl` releases; (2) a
spike confirms that `build_tarballs.jl` runs reliably on `ubuntu-latest` (or a
committed self-hosted runner) across the full 7-platform matrix; and (3)
`SparseIR.jl` maintainers agree to own the `Artifacts.toml` loader,
`libblastrampoline` preloading (or `system-blas` removal), and fallback path.

---

## Downstream Impact: What `SpM-lab/SparseIR.jl` Needs to Consume Artifact Tarballs Directly

Today, `SpM-lab/SparseIR.jl` depends on `libsparseir_jll` (`compat = "0.16"`) in
`Project.toml`, resolves `const libsparseir = get_libsparseir()` at precompile
time in `src/C_API.jl` (falling back from a developer-built
`deps/libsparse_ir_capi.<dlext>` to `libsparseir_jll.libsparseir`), and uses
`__init__()` in `src/SparseIR.jl` only to verify CPU FMA support and register
Julia's `LinearAlgebra.BLAS` pointers.

If `SparseIR.jl` switches from `libsparseir_jll` to consuming GitHub Release
artifact tarballs directly (Option (b)), the required changes relative to
current JLL consumption are:

- **Replace JLL dependency with `Artifacts.toml` (`Project.toml` + `Artifacts.toml`)**:
  - Remove `libsparseir_jll` from `[deps]` and `[compat]` in `Project.toml`,
    and add stdlib `Artifacts` (plus `Scratch` if keeping a source-build
    fallback).
  - Commit an `Artifacts.toml` generated by `BinaryBuilder.rebuild_jll_package`
    listing each supported platform's `git-tree-sha1`, immutable GitHub Release
    tarball URL, and `sha256`. (Once registered in General, Pkg serves these
    through the Pkg server `/artifact/<tree-hash>` with fallback to the GitHub
    URL, just like JLL artifacts.)
  - Add an explicit `libblastrampoline_jll` entry in `[deps]` and `[compat]`
    mirroring the artifact recipe — unless the artifact recipe drops
    `system-blas`.
- **Move library resolution from precompile time into `__init__()`**:
  - Replace `using libsparseir_jll` and precompile-time
    `const libsparseir = get_libsparseir()` in `src/C_API.jl` with runtime path
    resolution in `__init__()` (also eliminating the stale-precompile-cache
    issue documented in `deps/README.md`).
  - Look up the artifact via `Artifacts.artifact_meta` → `artifact_exists` →
    `artifact_path` rather than `artifact"libsparseir"`, because the macro
    errors during precompilation on platforms absent from `Artifacts.toml`.
  - Update the expected shared-library basename from `libsparse_ir_capi` to
    `libsparse_gf_capi` (matching the 2026-12-20 rename).
- **Pre-load `libblastrampoline` explicitly before `dlopen`**:
  - `JLLWrappers` currently loads `libblastrampoline_jll` and sets up library
    search paths before opening `libsparseir`. Without a JLL, `SparseIR.jl`
    must load `libblastrampoline_jll` explicitly before opening the artifact
    library and verify behavior on macOS (`@rpath`) and Windows
    (`libblastrampoline-5.dll`) — or drop `system-blas` from the binary build
    so the shared library has no `libblastrampoline` dependency at all.
- **Handle unsupported platforms and local overrides**:
  - Without `libsparseir_jll.is_available()`, provide an explicit fallback path:
    either repurpose `deps/build.jl` to build the pinned `sparse-ir-rs` commit
    with `cargo build --locked` (without `system-blas`, adding
    `-C target-feature=-crt-static` on musl) into a `Scratch.jl` space keyed by
    `<commit>-<triplet>` (never writing into read-only package `deps/`), or
    expose an explicit user-configured library path override.
- **Adjust release coupling and enforce asset immutability**:
  - Every `sparse-gf-capi` update or `+N` platform rebuild requires a
    `SparseIR.jl` PR/release updating `Artifacts.toml` (unlike JLL compat ranges
    where Yggdrasil patch/rebuild releases reach users automatically). This
    gives exact 1-to-1 alignment between `src/C_API.jl` and the binary, at the
    cost of coupling `SparseIR.jl` patch releases to binary rebuilds.
  - Upstream GitHub Release assets referenced by any released `Artifacts.toml`
    must be strictly immutable (never deleted or overwritten); rebuilds of the
    same commit must use a new build-numbered tag (`+N`).
