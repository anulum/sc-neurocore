# Acceleration

Backend modules for high-performance SC operations.

The shipped acceleration contract is the Python package plus maintained
optional Rust engine paths and explicitly documented optional backends. The
Julia, Go, Mojo, and WGSL sources in the repository form a research-only
polyglot benchmark layer: they are used for parity checks, timing studies, and
future backend evaluation, but they are not installed by default and are not
required for deployment.

Do not treat the presence of a language mirror under `src/sc_neurocore/accel/`
as a shipped runtime guarantee. A backend becomes part of the supported user
surface only when a maintained Python entrypoint, install profile, tests, and
documentation all name that path explicitly.

| Module | Purpose |
|--------|---------|
| `backend` | Runtime selector for the shipped stochastic-inference backend |
| `vector_ops` | Packed uint64 bitwise AND, popcount, pack/unpack |
| `gpu_backend` | CuPy GPU dispatch (transparent NumPy fallback) |
| `jax_backend` | JAX JIT-compiled LIF step for TPU/GPU scaling |
| `jit_kernels` | Numba-accelerated inner loops |
| `mpi_driver` | MPI-based distributed simulation |
| `mojo.runner` | Optional pixi-launched Mojo kernel-suite build/benchmark runner; scalar helpers are explicit Python fallbacks with no per-call Mojo IPC |

## Rust Safety Mirrors

`src/sc_neurocore/accel/rust/` is a nested Rust crate for safety and contract
mirrors of higher-level Python modules.  It is separate from the PyO3 engine:
the mirror crate is tested directly with Cargo, while the Python modules keep
their NumPy/Python path importable when optional engine submodules are absent.

Current documented mirrors:

| Mirror | Python surface | Verification |
|---|---|---|
| `safety/analysis.rs` | `studio.analysis` | Rust unit tests plus `tests/test_studio_analysis*.py` |
| `safety/dna_mapper.rs` | `bridges.dna_mapper` | 6 standalone Rust tests plus 316 focused Python/consumer tests |
| `safety/l7_symbolic.rs` | `scpn.layers.l7_symbolic` | Rust unit tests plus L7 and cross-layer contract tests |
| `safety/predictive_model.rs` | `world_model.predictive_model` | Rust unit tests plus dedicated Python filter, smoother, EM, backend, architecture, and benchmark contracts |

Safety-evidence report assembly is not an acceleration kernel. Former
safety_cert Rust, Julia, Go, and Mojo files were generated scaffolds without a
runtime dispatcher or parity contract and have been removed. The distinct
SafetyMonitor files remain a separate research/verification chain; their
presence does not accelerate CertificationGenerator.

Cargo command:

```bash
cargo test --manifest-path src/sc_neurocore/accel/rust/Cargo.toml --lib --no-default-features
```

## Optional LGSSM forward-filter runtimes

The predictive-model forward filter is a maintained optional polyglot surface,
not an inferred mirror. `KalmanFilter.filter` names and validates each runtime
explicitly:

| Backend | Runtime boundary | Source |
|---|---|---|
| Mojo | raw-address C ABI | `mojo/world_model/lgssm.mojo` |
| Go | typed-pointer C ABI | `go/lgssm/lgssm.go` |
| Rust | PyO3 engine | `engine/src/lgssm.rs` |
| Julia | `juliacall` | `julia/world_model/predictive_model.jl` |
| Python | NumPy fallback | `world_model/_lgssm_filter.py` |

Automatic dispatch follows the source-bound availability and initialisation
policy Mojo, Go, Rust, Julia, then Python. Rust precedes the lazily initialised
Julia runtime even when Julia's warm median is lower. An explicit missing
backend raises rather than silently selecting another language. All returned
moments cross the same finite shape, symmetry, covariance, and likelihood
validation boundary.

The Mojo gain workspace is dimensioned `d x p` and its row-wise solve is
covered for `p > d`; the five-backend regression uses `d = 1, p = 3` to guard
the native buffer boundary as well as numerical parity.

RTS smoothing and EM learning are Python-only responsibilities. The
[predictive-model page](world_model/predictive_model.md) documents the
mathematics and evidence boundary; `benchmarks/results/bench_predictive_model.json`
contains raw timing samples, parity deltas, source hashes, binary hashes, host
load, and isolation disclosure.

## Backend Selector

::: sc_neurocore.accel.backend

## Vector Operations

::: sc_neurocore.accel.vector_ops

## GPU Backend

::: sc_neurocore.accel.gpu_backend

## JAX Backend

The module can be imported without JAX. `HAS_JAX` is then `False`, `jnp` is
NumPy, and every function that needs JAX refuses. The refusal says whether JAX is
not installed or is installed but cannot be loaded on the host, and the error of
the import is its cause. The published wheels of `jaxlib`, for example, need a
processor with AVX2 and raise a `RuntimeError` on others.

::: sc_neurocore.accel.jax_backend

## JIT Kernels

::: sc_neurocore.accel.jit_kernels

## MPI Driver

`sc_neurocore.accel.mpi_driver.MPIDriver` is an optional `mpi4py` integration
for distributing stochastic-computing arrays across MPI ranks. When `mpi4py` is
unavailable, or when the communicator is absent, the driver stays in
single-rank mode (`rank == 0`, `size == 1`) and returns the caller's array with
the same values; what several ranks could not send is refused there as well. In
multi-rank gathers, only root receives the concatenated
buffer; non-root ranks return an empty array that preserves the local result
dtype.

An array is split along its first axis and may have further ones. Where the rows
cannot be shared out evenly, the first ranks get one more: ten rows on four ranks
become 3, 3, 2 and 2. Only rank 0 needs the array to scatter; the others pass
`None`. All ranks call a method together, and an array that cannot be sent (one of
Python objects, or without an axis) is an error on every rank.
`tests/test_mpi_driver_real.py` runs these cases under `mpirun`.

::: sc_neurocore.accel.mpi_driver
