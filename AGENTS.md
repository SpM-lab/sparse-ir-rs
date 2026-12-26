# Agent Instructions

## Authoritative Rules

The authoritative rule set for this project is
[`tensor4all-agent-rules`](https://github.com/tensor4all/tensor4all-agent-rules),
read with:

```sh
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

This repository's governing language rule file is `rust.md` (`rules/rust.md` in
`spm-agent-rules`, alongside `rules/rust/index.md` in
`tensor4all-agent-rules`).

If the command fails (for example, no `gh` or no network), read the sibling
checkouts instead: `../tensor4all-agent-rules/rules/index.md` for the shared
rules and `../spm-agent-rules/rules/index.md` for the SpM-lab rules, including
the language file. Say that you used a local copy, which may be stale. If a
rule file you need is not available from either source, stop and say so; do not
guess a rule.

Before acting, read the latest shared SpM-lab agent rules from the
[`spm-agent-rules`](https://github.com/SpM-lab/spm-agent-rules)
repository. Start from:

- `https://github.com/SpM-lab/spm-agent-rules/blob/main/rules/index.md`

If internet access is unavailable or the remote cannot be resolved, use the
sibling checkout:

- `../spm-agent-rules/rules/index.md`

Load only the rule files relevant to the task. For this repository, that
typically resolves to:

- `common.md` — for any implementation work.
- `ffi-boundary.md` — whenever a change touches `sparse-gf-capi`, an
  `extern "C"` function, a raw pointer, a dtype conversion, memory order, or a
  status code.
- `numerical-conventions.md` — whenever a change touches basis construction,
  sampling, DLR, statistics (fermionic/bosonic), `tau`/Matsubara domains, or
  real/complex handling.
- `testing.md` — for any new test or change to existing test coverage.
- `rust.md` — the sparse-ir-rs- and libsparseir-specific rules.

Provenance and scientific-credit requirements when code is written while
referencing third-party code are defined in the "Provenance And Scientific
Credit" section of `REPOSITORY_RULES.md` (see below); no shared-rules
counterpart exists yet.

Then read [`REPOSITORY_RULES.md`](REPOSITORY_RULES.md), which contains the
durable sparse-ir-rs-specific contracts. Repository-local rules override shared
rules when they are more specific. When `tensor4all-agent-rules` and
`spm-agent-rules` disagree for this repository, the SpM-lab file wins — the
repository's own canon wins over the shared rule set. Existing code that
predates a rule is not precedent; remediation outside the current task requires
the scope and approval defined in `REPOSITORY_RULES.md`.

[`sparse-gf/CODING_RULES.md`](sparse-gf/CODING_RULES.md) contains supplemental
crate implementation notes. Read it only after the root rules, and do not treat
it as an independent policy source. `REPOSITORY_RULES.md`, current source,
public documentation, and generated binding contracts are authoritative.

For any release work — a version bump, crates.io, the release tag,
`pylibsparseir` on PyPI or conda, Yggdrasil / `libsparseir_jll`, or the
downstream `SparseIR.jl` and `sparse-ir` wrappers — follow the shared
`sparse-ir-release` skill. It gives the cross-repository order, the gates
between steps, the channels that must be dispatched by hand, and the final
verification:

- `https://github.com/SpM-lab/spm-agent-rules/blob/main/skills/sparse-ir-release/SKILL.md`
- Offline: `../spm-agent-rules/skills/sparse-ir-release/SKILL.md`

Before changing release automation or version metadata, also read the
version-management section in [README.md](README.md).

Use these repo-local skills when the task matches:

- `agent-skills/semantic-version-suggestion/SKILL.md`
  Use when deciding the next sparse-ir-rs version under Semantic Versioning.
- `agent-skills/manual-rust-release/SKILL.md`
  Use when preparing or triggering the manual GitHub Actions workflow that publishes crates and pushes the release tag. This is one step of the shared `sparse-ir-release` skill above.
- `agent-skills/local-test-gate/SKILL.md`
  Use when running the local test layers — cargo, C++, Fortran, Python, header sync — one layer while iterating or all of them before pushing.
- `agent-skills/build-warning-baseline/SKILL.md`
  Use when a change must not introduce new compiler or rustdoc warnings.

Release invariants for this repository:

- Follow the [Release And Version Integrity](REPOSITORY_RULES.md#release-and-version-integrity)
  rules in `REPOSITORY_RULES.md`.
