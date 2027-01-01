<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — CI/CD workflows
-->

# CI/CD Workflows

This text was part of the repository README until the README became a short landing page.

35 GitHub Actions workflows (`.github/workflows/`), all third-party actions SHA-pinned:

| Workflow | Purpose |
|----------|---------|
| **audit-cadence.yml** | Scheduled repository, release-evidence, and policy audits |
| **ci.yml** | Lint (ruff format + ruff check + bandit) + Test (Python 3.14 with the coverage gate, Python 3.15 without coverage) + Build |
| **recorder-coverage.yml** | Native Linux/Windows recorder branch coverage, required artefacts, and portable gap enforcement |
| **compiler-e2e.yml** | Compiler end-to-end lowering, simulation, and evidence gates |
| **v3-engine.yml** | Rust engine tests, Clippy, feature combinations and [runtime checks](#rust-runtime-checks) |
| **v3-wheels.yml** | Engine wheels for Linux x86-64 and ARM64 (glibc 2.28 container), macOS and Windows, each for Python 3.14 and 3.15 |
| **docker.yml** | Build & push Docker image to GHCR on release tags |
| **docs.yml** | MkDocs → GitHub Pages, with the documentation of each release under `/releases/`; refuses a broken internal link or anchor (lychee, offline) and any WCAG 2.1 A/AA violation (axe-core over every page) |
| **publish.yml** | Check the base and CPU Studio installations against the same wheels, then publish `sc-neurocore`, engine wheels and the `engine/` crate. Retries skip versions already on PyPI or crates.io. |
| **pypi-downloads.yml** | Daily PyPI download history on the serialised `metrics` branch |
| **release.yml** | On a version tag or a tagged-release backfill, call `release-build.yml`, then attach the built and attested release assets to the GitHub Release |
| **release-build.yml** | Build the sdist, SBOMs and security packet, verify both installed Studio browser reports against the same wheels, and sign each release attachment's build provenance with this workflow's identity (SLSA Build Level 3). |
| **benchmark.yml** | Performance benchmarks, started by hand with a run reason and change reference |
| **brunel-parity.yml** | Weekly rerun of the dense NumPy Brunel lane against Brian2; fails when mean rates differ by more than the published 5% |
| **codeql.yml** | CodeQL security analysis (weekly + on push) |
| **dependency-audit.yml** | Complete audit of every committed dependency lock, per ecosystem |
| **change-review.yml** | Dependency review of each pushed or proposed change (known-vulnerable additions fail) the Conventional Commits subject of every commit it adds, and the [dead-code report](dead_code_triage.md), which is kept for review and fails nothing |
| **cflite.yml** | ClusterFuzzLite: builds every cargo-fuzz target with AddressSanitizer and fuzzes the targets an engine or fuzzing change affects (10 min), and every target weekly (1 h) |
| **devcontainer.yml** | Builds `.devcontainer/Dockerfile` and checks the Python, Rust, Node and Go versions inside it against `tools/toolchain_manifest.toml` |
| **hdc-reference.yml** | Hyperdimensional-computing reference comparison |
| **fuzz.yml** | Rust engine fuzzing with nightly cargo-fuzz targets |
| **hdl-toolchain.yml** | Shared Yosys, SBY, Z3, Yices and sv2v SDK for CI and synthesis: restores the one published archive the formal receipts bind, checked by its SHA-256; builds from source only on request |
| **meep-reference.yml** | The photonic Meep adapter against the real Meep, in a pinned conda-forge environment |
| **mlir-circt.yml** | Python MLIR round-trip and native IR numerical CIRCT/RTL comparisons |
| **nir-canary.yml** | Latest NIR compatibility canary |
| **python-next.yml** | Weekly check on the pre-release of CPython 3.16: compiles every Python file with warnings as errors, and names each test of the tools that passes on 3.14 but not on 3.16 |
| **scorecard.yml** | OpenSSF Scorecard |
| **security-scanners.yml** | pip-audit, cargo-audit, Semgrep, and release security scans |
| **pre-commit.yml** | Pre-commit hook validation |
| **studio-desktop-installation.yml** | Studio Linux installation acceptance on two complete bundles prepared elsewhere, by hand |
| **studio-desktop-runtime.yml** | Shared pinned inputs and standalone runtime assembly checks, required by CI |
| **studio-desktop-bundle.yml** | Two complete bundles of this source with every delivery and installer test, called by the runtime workflow |
| **uvm-bench.yml** | Compiles two generated UVM benches with Verilator 5.054 and the UVM library 2020.3.1 and runs their tests, weekly and after each change of the generator |
| **yosys-synth.yml** | Maps 50 Xilinx designs across eight jobs and checks the combined Yosys report. A manual run can also run and time every SymbiYosys job. |
| **stale.yml** | Auto-label and close stale issues |

A commit of a pull request starts each workflow once. A workflow that reacts to pull requests
reacts to a push only on `main` (`ci.yml`: on every branch except those of Dependabot).

## The jobs of `ci.yml`

`ci-result` is the one result to look at. It is green only when every other job passed: a
failed, cancelled or skipped job makes it red.

| Job | What it answers for |
|-----|---------------------|
| **Text and rules** | |
| `lint` | Format, lint, `mypy --strict`, import rules, changelog, generated pages and the recorded limits on documentation and complexity |
| `pyright` | The second type checker, see [Type checking](#type-checking) |
| `spdx-guard` | Licence header of every file |
| `dependency-declarations` | Each imported package is declared, and each declared one is imported |
| **Public interfaces** | |
| `python-api` | Python interface against the last release |
| `engine-semver` | Rust interface of the engine against the last release |
| `rust-documentation` | Documented items of the Rust crates, and the tools that count them |
| `doctests` | Examples in docstrings |
| `notebooks` | Every notebook from top to bottom |
| **Inputs that other jobs share** | |
| `hdl-toolchain` | Yosys, SymbiYosys and the solvers |
| `test-engine-wheels` | One engine wheel for each Python version |
| `test-timing-baseline` | Which shard runs which test module |
| **Tests** | |
| `test` | The Python tests in eight shards for each Python version, with the coverage of 3.14 |
| `frontend` | Studio in the browser: unit tests, and journeys against the real backend |
| `test-training` | Training tests with PyTorch |
| `test-optional-extras` | Tests that need one of the optional packages |
| `test-optics-extra` | Optics tests with gdsfactory |
| `test-meep-reference` | The photonic adapter against Meep |
| `test-hdc-reference` | Hyperdimensional computing against a reference library |
| `test-nir-interoperability` | Exchange of NIR graphs with snnTorch and Sinabs |
| `behaviour-tags` | The recorded behaviour of every neuron model |
| `lean-proofs` | The Lean proofs, and the check that reads them |
| `minimum-dependencies` | The base package on the oldest versions it allows |
| `studio-desktop-runtime` | The desktop runtime and two complete bundles |
| **Platforms and machines that lack something** | |
| `shd-non-linux-refusal` | Readers and Studio workers on Windows |
| `native-go-windows-refusal` | The Go coverage gate on Windows |
| `gpu-software-adapter-refusal` | The GPU encoder on a machine with only a software adapter |
| `storage-identity-acceptance` | Studio storage under two system accounts |
| `recorder-coverage` | The recorder on Linux and Windows |
| **Results over several jobs** | |
| `coverage-union` | The coverage of all jobs together reaches the required limit |
| `compatibility-union` | Every shard of the other Python version passed |
| `frontend-coverage-ratchet` | Changed frontend code is fully covered |
| `test-timings` | Each planned module ran, and how long it took |
| `build` | The package, built twice with the same bytes, and the engine wheel |
| `ci-result` | Every job above passed |
| `publish-test-timings` | On `main`, the durations for the next plan |

## Type checking

Two checkers read the annotations of the package. `mypy --strict` runs in the `lint`
job. pyright runs in the job of its name, with the packages of the `lint` job and the
CPU build of PyTorch. Its settings are in `pyrightconfig.json`: the basic mode, with one
change: a missing import is a warning, because many dependencies are optional.

No file of the package is left out: `tests/test_tools/test_pyright_gate.py` refuses an
`ignore` or `exclude` entry in the settings.

## Rust runtime checks

Two parallel jobs run `cargo-careful` with extra checks in the Rust standard library.
The engine job disables optional features. It runs tests one at a time to reduce
interference during host calibration and neuron timing tests.
The other job tests seven standalone crates,
the Rust safety library, the IF and QCFS kernels and the DVS and N-MNIST readers.

Loom exercises pool ownership, stop requests and verifier publication in the supervisor.
Separate jobs check concurrent DVS decoding with AddressSanitizer and ThreadSanitizer
and the C conversion with UndefinedBehaviorSanitizer. AddressSanitizer also runs four
standalone Rust suites without default features.

Two jobs check all engine feature combinations with `cargo hack`. Splitting by waveform
compression lets each runner build bundled Z3 once. The smaller job also checks four
standalone crates and runs TinySC host tests for each combination to catch assembly
errors that type checking misses.

## MLIR bundle tests

For each Python version the shard plan assigns `tests/test_mlir_emitter.py` to one
runner. That runner installs `circt-opt` for the bundle tests, and so does the one with
`tests/test_docs_tutorials_in_order.py`, which runs the example of `docs/api/compiler.md`.
The dedicated `mlir-circt.yml` job uses the same installer on every run. The toolchain manifest pins
the CIRCT version and the SHA-256 digest of the Linux archive. The installer checks
the digest before extraction and verifies the tool version. Both jobs set
`SC_NEUROCORE_REQUIRE_CIRCT=1` so a missing executable fails the tests.

## Rust line coverage

The engine job runs the default features, including Z3 and waveform compression.
The standalone job measures the seven crates under `crates/`, the safety library,
its five native packages and the Rust documentation parser. The SHD test writes
variable-length HDF5 recordings with Python, NumPy and h5py, then reads them
through Rust and the C interface. The learning crate also runs its four explicit
shader tests using Mesa software Vulkan. Set `VK_DRIVER_FILES` to the Lavapipe ICD
and `XDG_RUNTIME_DIR` to a private runtime directory for local runs.
The statistics library and its integration
test use separate profiles because their exported C symbols have different
instrumentation in the two builds.

The evolution library has two independent coverage reports. Cargo runs
the Rust tests. A separate Python process loads the instrumented library,
exercises its Python methods and calls its C functions. The two reports
count different sets of lines. Each must reach its own recorded fraction
in `tools/rust_coverage.toml`.

Run `python3 tools/rust_coverage.py engine` or `python3 tools/rust_coverage.py standalone`
from the repository root with the Linux dependencies and Rust versions in
`v3-engine.yml`. Set `RUST_TEST_THREADS=1` to match CI. Each run lists files with
uncovered lines. Pull requests and pushes to main compare every recorded
fraction with its base revision, including the engine profile the runner
cannot execute.

The engine selects SIMD kernels at runtime. Measure the same revision on
both Linux processor classes before updating `tools/rust_coverage.toml`:

1. On a host with AVX2, FMA and POPCNT and none of the three AVX-512 flags
   below, run `python3 tools/rust_coverage.py engine` for `engine:avx2`.
2. On a host with those base features plus `avx512f`, `avx512bw` and
   `avx512_vpopcntdq`, run the same command for `engine:avx512`.
3. Compare the printed covered and total counts. Both profiles must have
   the same total. Record the exact pair for each in the same change and
   rerun on both hosts. Investigate regressions before updating the file.
   The standalone command keeps its own per-crate thresholds.

The check reads every processor block in `/proc/cpuinfo` before starting
Cargo. Incomplete or mixed feature sets are refused. If a hosted runner
lacks the required CPU features, rerun the job on another runner. Keep
the recorded counts unchanged. The engine job first checks the coverage
tool on a small Rust crate with the pinned nightly and cargo-llvm-cov.
To diagnose a saved processor listing, run
`python3 tools/rust_coverage.py engine --inspect-cpuinfo FILE`.
This prints the selected record or the missing flags without measuring
coverage. A saved listing cannot override runtime dispatch.
