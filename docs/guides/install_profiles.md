<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Install profiles and dependency boundaries
-->

# Install Profiles

SC-NeuroCore keeps the default install small. Start with the base package, then
add extras only for the workflows you actually run.

## Base install

```bash
pip install sc-neurocore
```

For scripts, Dockerfiles, or lab SOPs that want every install command to name a
profile explicitly, `minimal` and `core` are stable aliases for the same base
dependency set:

```bash
pip install "sc-neurocore[minimal]"
pip install "sc-neurocore[core]"
```

The base wheel installs the public Python package surface and the core numeric
dependencies declared in `pyproject.toml`: `numpy` and `scipy`. It does not
install PyTorch, JAX, Qiskit, PennyLane, Lava, FastAPI, MPI, Vivado, Yosys, or
other hardware toolchains.

The base path is enough for:

- core stochastic-computing layers and bitstream utilities;
- Python simulation and many model-zoo examples;
- HDL generation and project scaffolding;
- CPU-side report parsing and JSON planning tools.

### Base install evidence

The base profile includes `typing-extensions` because MAT factories and storage
protocols import its `Self` type at runtime. A developer installation is not
required to import or step the reference MAT model. The measured install smoke
checks this model as well as the root package import.

The metadata audit identifies packaged event-dataset, ANN/QCFS conversion and
adaptive-threshold neuron adapter resources, the Mojo kernel suite with its Pixi
files, and the Julia script of the fusion solver. Its eighteen bounded Julia, Go
and Mojo runtime patterns follow the installed wheel contract; other native
neuron research sources remain outside that boundary. Broader native patterns,
undeclared runtime patterns and missing matching files fail the audit. The
report lists both the allowed patterns and their actual files.
Shipping these sources does not install or qualify their external toolchains.

The install-profile audit in `benchmarks/results/install_profile_audit.json`
derives the current base boundary from metadata and packaged files. Its
`install_measurement.measured` field is `false`; this report contains no fresh
timed installation. The historical 2026-06-27 measured run installed the local
`sc-neurocore` wheel with its declared base dependencies, imported the public
package, and verified that PyTorch, JAX, Qiskit, PennyLane, Lava, FastAPI, MPI,
NIR, HTTP client, plotting, GPU, and Studio stacks were not pulled into the base
environment.

Historical measured evidence (2026-06-27):

| Field | Value |
| --- | --- |
| Command | `python -m pip install <repo>` |
| Explicit profile command | `pip install "sc-neurocore[minimal]"` |
| Elapsed time | 12.942 s |
| Installed packages | `defusedxml`, `numpy`, `pip`, `sc-neurocore`, `scipy` |
| Heavy optional packages installed | None |
| Public import smoke | `sc_neurocore.__version__ == "3.15.35"` and 44 public exports |

The root package import and distribution contracts are enforced by
`tests/test_public_api_lazy_facades.py`, `tests/test_public_api_install_profiles.py`,
and `tests/test_public_api_packaged_resources.py`.
The 2026-06-27 scoped verification passed Ruff, Ruff docstring checks, strict
mypy, `11 passed` public API tests, and 100% isolated coverage for
`src/sc_neurocore/__init__.py`. That test surface covers the lazy public symbol
facade, invalid attribute handling, `dir()` membership, version metadata,
install extras, packaged HDL resources, and exclusion of research-only
polyglot source trees from the base wheel.

The 30-second smoke path is:

```bash
python examples/minimal_smoke_demo.py
```

It uses the same dependency-light surface as `pip install
"sc-neurocore[minimal]"`: root public API imports, deterministic stochastic
bitstream generation, a `StochasticLIFNeuron` bitstream pass, and packaged
Verilog primitive discovery. It does not import quantum, Lava, gdsfactory,
PyTorch, JAX, or hardware-only dependencies.

## Reproducible source workstation

Use the workstation lock when a source checkout needs the contributor tools,
Julia bridge, Rust build frontend, plotting stack, and Jupyter surface in one
environment:

```bash
uv venv --python 3.14.11 .venv
uv pip install --python .venv/bin/python --require-hashes \
  -r requirements/workstation.txt
uv pip install --python .venv/bin/python --no-deps --no-build-isolation \
  --editable .
source .venv/bin/activate
command -v python pip pip-compile maturin mojo julia go rustc pixi node
```

`requirements/workstation.txt` is compiled from `pyproject.toml` with the
`dev` and `julia` extras, `requirements/build.in`,
`requirements/maturin.in`, and the notebook-only
`requirements/workstation.in`. The lock pins every Python package and archive
hash. Activating `.venv` puts its Python tools and the locked Mojo executable
on `PATH`. Rust, Go, Julia, Pixi, Node, and HDL executables must also be
available on `PATH` at the versions pinned by the CI workflows and project
toolchain manifests.

The packaged `juliapkg.json` constrains JuliaCall to Julia 1.11.9, matching
the required CI runtime. This prevents JuliaUp from silently selecting a newer
installed release during first import.

## Execution lanes in each distribution

The published wheel is pure Python. What each execution lane needs:

| Lane | Provided by | Needs |
| --- | --- | --- |
| Python | every distribution | nothing further |
| Rust | the separate `sc_neurocore_engine` package | installing that package |
| Julia | selected sources in every distribution | JuliaCall (the `julia` extra) for the packaged adaptive-threshold model; a source checkout for the wider model catalogue |
| Go | a source checkout | shared libraries built from the Go sources |
| Mojo | a source checkout | shared libraries built with the Mojo toolchain |

The wheel does carry the dense IF conversion sources for Rust, Go, Mojo and
Julia and the event-dataset Julia sources, which those public APIs load or
build on their own (see [ANN-to-SNN conversion](../api/conversion.md)). They
are not model kernels, so they do not by themselves make a model lane present.
Adaptive-threshold model sources are also packaged for Julia, Go and Mojo.
Go and Mojo still require built shared libraries; the wheel contains none.

Installing the `julia` extra enables the wheel's adaptive-threshold Julia model.
It does not supply the remaining catalogue sources: explicitly requesting a
missing model kernel, such as Alpha, is refused. `sc-neurocore info` reports, for
each lane, whether this installation holds its resources and, when it does
not, what is missing. The report reads the installed files; it does not start
Julia or load a native library, and an individual kernel still checks its own
artefact before use. A present Julia lane therefore means some model resources
are available, not that every model can run there.

## Rust engine

The Rust engine is optional acceleration. If an engine wheel or local source
build is present, SC-NeuroCore detects `sc_neurocore_engine` at import time and
uses it for supported hot paths. If it is absent, Python/NumPy fallbacks remain
available.

Release automation builds pre-built `sc_neurocore_engine` wheels with `maturin`
for CPython 3.14 and 3.15 on Linux x86_64/aarch64, macOS on Apple silicon, and
Windows x86_64. The Linux wheels up to release 4.3.0 need glibc 2.39 or newer,
which Ubuntu 24.04 and Debian 13 have; RHEL 9, Debian 12 and Ubuntu 22.04 do not.
Prefer a matching release wheel:

```bash
python -m pip install sc_neurocore_engine
```

If no matching wheel exists for the active platform or Python version, use a
source checkout and a local Rust toolchain:

```bash
git clone https://github.com/anulum/sc-neurocore.git
cd sc-neurocore
python -m pip install --require-hashes -r requirements/maturin.txt
cd bridge
python -m maturin develop --release
```

Check what the current environment can use:

```bash
sc-neurocore info
```

The report tells three cases apart: the engine is not installed, its compiled
library is missing (a source checkout before the build), or the library is there
and this Python cannot load it, for example because the host has an older glibc.

Contributor environments must keep the editable Python package, Rust engine
wheel, and checked-in release metadata on the same version. After changing
release metadata or rebuilding the engine, refresh the editable install and run
the version audit. Refresh it as well after a change to the
`sc_neurocore.simulators` entry points in `pyproject.toml`: models resolve their
simulators from the installed metadata, and an install made before the change
refuses the new model ids. The commands:

```bash
python -m pip install -e ".[dev]"
python tools/version_surface_audit.py
```

The audit checks installed distribution metadata as well as `pyproject.toml`,
`src/sc_neurocore/_version.py`, `engine/Cargo.toml`, and
`bridge/pyproject.toml`; stale `.dist-info` or `.egg-info` metadata must be
refreshed rather than ignored. It also holds the release metadata to the
project version: `.zenodo.json`, which an archived release records,
`CITATION.cff`, and `conda/meta.yaml`. A file among these that states no
version is refused by name. A stale checked-in file is fixed by editing it
to the project version; reinstalling only refreshes installed metadata.
The package version is stated once, as `VERSION` in `_version.py`; the
package root `src/sc_neurocore/__init__.py` re-exports it as `__version__`
and is refused if it states a version of its own.

## Supported versions

The package supports CPython 3.14 and 3.15. The lower bounds of the base
dependencies are the oldest versions that work there:

| Dependency | Lower bound | Reason |
|---|---|---|
| `numpy` | 2.3.2 | The first release with wheels for CPython 3.14 |
| `scipy` | 1.16.1 | The first release with wheels for CPython 3.14 |
| `defusedxml` | 0.7.1 | The latest release |
| `tomli-w` | 1.0 | The first stable release |
| `typing-extensions` | 4.0 | The first release of the 4.x series; 5 is not admitted |

The `minimum-dependencies` job of `ci.yml` installs exactly these versions from
`requirements/ci-minimum.txt` and runs the numerical tests of the base package on
them.

[SPEC 0](https://scientific-python.org/specs/spec-0000/) of the Scientific Python
project recommends that a package supports each Python version for three years and
each release of the core packages for two years. We follow it for the core
packages: every NumPy and SciPy release of the last two years that has wheels for
CPython 3.14 is admitted. We depart from it for Python, because we support only
the two newest versions. Python 3.12 and 3.13 need SC-NeuroCore 4.3.0 or older.

## Python 3.15

The base package and most extras install on Python 3.15 from wheels. Two packages
had no wheel for it on 2026-12-22, so `pip` builds them from source:

| Package | Extras that need it | Needed for the build |
|---|---|---|
| `h5py` 3.16.0 | `studio`, `nir`, `sonata`, `interop-snntorch`, `interop-sinabs`, `full` | A C compiler and the HDF5 headers, for example `libhdf5-dev` and `pkg-config` on Debian and Ubuntu |
| `numexpr` 2.14.2, through PyTables | `neuroml` | A C++ compiler |

An `h5py` built this way uses the HDF5 library of the system. The one of Debian and
Ubuntu needs the system's `libcurl`, and Julia brings its own. Import `h5py` before the
first computation in Julia: later, the same process refuses it with
``version `CURL_OPENSSL_4' not found``.

On Python 3.14 every extra installs from wheels. The Studio desktop bundle and the
locked workstation environment use CPython 3.14.

## Python 3.16

Python 3.16 is a pre-release and is not supported. NumPy and SciPy have no wheels for
it, so the package cannot be imported there. The weekly workflow `python-next.yml`
compiles every Python file of the repository on it with warnings as errors. It also runs
the tests of the repository's tools that need pure Python only, on 3.14 and on 3.16, and
fails when one passes on 3.14 alone. It fails as well as soon as NumPy and SciPy publish
wheels, so that the tests of the package join it.

## Recording codec installation

Use the same Python environment for the base package, the optional engine
and the `sc-neurocore` command. Both packages require Python 3.14 or newer.
A native wheel must match the operating system, architecture and Python ABI.
Use matching package versions for the current whole-container codec.

| Install profile | Recording codecs |
| --- | --- |
| Base wheel | Python encoding and decoding for all 18 catalogue variants. |
| Base and matching default Rust engine wheels | Python and Rust CPU encoding and decoding for all variants. All five WFC2 modes support complete Rust containers. |
| Base and matching engine built with the Cargo `gpu` feature | The CPU paths plus GPU encoding for `lossless_stream` on a compatible graphics adapter. Decode with a CPU backend. |
| Base with the `compression` extra | Zstandard and PyWavelets for WFC2. PyWavelets enables db4 background processing in `full` mode. |

Set `BASE_WHEEL` and `ENGINE_WHEEL` to the paths of the downloaded wheels
before running the commands. Start in a clean environment for the
Python-only profile.

```bash
python -m pip install "$BASE_WHEEL"
sc-neurocore codec inspect waveform --variant lossless
```

For the matching native profile, install the engine in the same
environment, then inspect it in a new process.

```bash
python -m pip install "$ENGINE_WHEEL"
sc-neurocore codec inspect waveform --variant lossless
```

To build a GPU-capable engine, install the locked maturin requirements
and run the release build from a checkout at the matching release or
commit.

```bash
python -m pip install --require-hashes -r requirements/maturin.txt
cd bridge
python -m maturin build --locked --release --features gpu --out ../dist-gpu
```

Install the resulting engine wheel in the environment with the matching
base wheel. The `sc-neurocore[gpu]` extra supplies CuPy for CUDA
experiments. The lossless waveform encoder uses the engine's Cargo
`gpu` feature and initialises its graphics adapter when constructed.

The standard wheel pair supports zlib WFC2 sections. Python can read
Zstandard sections with the standard library's `compression.zstd` when
available. Otherwise install the `compression` extra for `zstandard`.
The default Rust engine includes Zstandard support. Install the extra in
both environments when comparing the optional compression profile,
which also enables PyWavelets for full-mode background processing.

The GitHub Release and PyPI builds verify their base wheel on Linux with
CPython 3.14. Each build runs every catalogue variant in a base-only environment
and in an installation with its matching Rust engine wheel. The build
stores the wheel-bound reports and the installed CLI backend inspection
in the `installed-release-codecs` workflow artefact. It also saves one
`codecs-aer-<sender>-<receiver>.json` report for each local UDP transfer
test. The Python to Python test runs without the engine installed. The
other three combinations use the matching wheel pair.

Both builds compare the installed `codec discover` and `codec discover --probe`
output with the Python API in each environment. Download
`codecs-python-discovery.json` and `codecs-native-discovery.json` to inspect
the descriptors and variant availability. Each environment also writes
ten SCPN packets and their original waveform and AER streams. The opposite
environment reads those bytes. The build compares the four
`codecs-paired-*.json` reports described below and fails on any difference.

Before publishing the Rust wheel, the PyPI workflow also runs the full
installed native catalogue against each engine wheel from the release
matrix on its matching platform and Python version. These reports are
stored as `installed-engine-codecs-<platform>-py<version>` artefacts.

### Check installed codec wheels locally

Use Bash on Linux or Git Bash with native Python on Windows. Start in
the repository root. Install the locked runtime requirements and the
matching base and engine wheels into a fresh virtual environment. Set
`BASE_WHEEL` and `ENGINE_WHEEL` to those files, `NATIVE_PYTHON` to
the absolute Bash path to that environment's interpreter and `REPORTS`
to a new directory outside the checkout. Git Bash accepts paths such as
`/c/venvs/codec/Scripts/python.exe`.

```bash
bash .github/scripts/accept-release-codecs.sh --installed-only \
  "$NATIVE_PYTHON" "$BASE_WHEEL" "$ENGINE_WHEEL" "$REPORTS"
```

The command creates a second environment with the base wheel and runtime
dependencies only. It checks both CLI launchers, discovery, historical
decoding, stream resets, simulation recordings, all four UDP directions
and both directions of paired packet exchange. Use a fresh report
directory for each run. The script writes 20 JSON files under
`installed-only/` and refuses to overwrite that directory.

This local check omits Studio export. Both release workflows use the
default invocation on Linux, where the native profile must also export
recordings through Studio before publication. Local reports cannot
establish release readiness.

The Linux release check also writes `codecs-studio-dataset.json`. Follow
[the signed dataset instructions](studio.md#verify-a-signed-dataset-during-release-checks)
to run against installed providers and a test catalogue. The status
`unconfigured` means the release run supplied no signed dataset. Only
`passed` qualifies that additional check.

### Check historical decoding in wheel CI

The [wheel workflow](https://github.com/anulum/sc-neurocore/blob/main/.github/workflows/v3-wheels.yml)
runs on pushes to `main` and on manual dispatch. Each platform and Python
version in its wheel test matrix replays 28 historical workloads from
version 4.3.0. The base installation uses the Python decoder. The matched
installation checks both Python and Rust against the same packets and
expected decoded fields. This checks whether new readers can still open
existing recordings. It does not require new encoders to produce identical
bytes.

Download `installed-codecs-<os>-py<version>` from the workflow run.
Compare `acceptance_sha256` in each replay report with the SHA-256 of
the corresponding acceptance file. Both replay reports should have the
same `fixture_sha256`.

| Installation | Acceptance file | Replay report |
| --- | --- | --- |
| Base wheel | `codecs-python.json` | `codecs-python-wire.json` |
| Base and engine wheels | `codecs-native.json` | `codecs-native-wire.json` |

A replay failure stops that wheel test. To reproduce it, use the same
wheel files and the matching checkout with the commands below.

### Verify a wheel pair before release

Run this from the matching source checkout in a fresh virtual environment
for the Python version on the engine wheel tag. Set `BASE_WHEEL` and
`ENGINE_WHEEL` to absolute paths. Set `REPORT_DIR` to an existing directory
outside the checkout.

```bash
checkout=$(pwd -P)
python -m pip install --require-hashes -r requirements/wheels-test.txt
python -m pip install --no-deps "$BASE_WHEEL" "$ENGINE_WHEEL"
python -m pip check

(
  set -e
  cd "$REPORT_DIR"
  python -I -B "$checkout/tools/installed_codec_acceptance.py" \
    --checkout "$checkout" --profile native --base-wheel "$BASE_WHEEL" \
    --engine-wheel "$ENGINE_WHEEL" --output engine-codec-acceptance.json
  python -I -B "$checkout/tools/installed_codec_wire.py" \
    --checkout "$checkout" --acceptance engine-codec-acceptance.json \
    --output engine-codec-wire-replay.json
  python -I -B "$checkout/tools/installed_codec_stream_reset.py" \
    --checkout "$checkout" --acceptance engine-codec-acceptance.json \
    --output engine-codec-stream-reset.json
  python -I -B "$checkout/tools/installed_simulation_recording.py" \
    --checkout "$checkout" --acceptance engine-codec-acceptance.json \
    --base-wheel "$BASE_WHEEL" --engine-wheel "$ENGINE_WHEEL" \
    --output engine-codec-simulation.json
  python -I -B "$checkout/examples/simulation_aer_loopback.py" --sender python --receiver python \
    > "engine-codec-aer-python-python.json"
  python -I -B "$checkout/examples/simulation_aer_loopback.py" --sender python --receiver rust \
    > "engine-codec-aer-python-rust.json"
  python -I -B "$checkout/examples/simulation_aer_loopback.py" --sender rust --receiver python \
    > "engine-codec-aer-rust-python.json"
  python -I -B "$checkout/examples/simulation_aer_loopback.py" --sender rust --receiver rust \
    > "engine-codec-aer-rust-rust.json"
)
```

The acceptance report binds the imported modules to the supplied wheel
bytes and exercises all 18 variants. The replay report checks that the
Python and Rust decoders reconstruct the historical packets and records
the exact acceptance report it used. The stream reset report verifies
that a new capture after reset matches fresh endpoints for both stateful
families, including mixed Python and Rust directions when installed.
The report lists two additional checks under `recovery`. For `framing_retry`,
the receiver rejects incomplete group headers, an incomplete body, an
oversized length, an invalid start and a repeated final group. It then
reads the intact packet without a reset, including at an empty window.
For `content_failure_reset`, a damaged range-coder tail breaks the decoder.
It must refuse the intact packet until reset. After both endpoints reset,
the packet hashes, decoded fields and event positions must match a fresh
capture. This check does not guarantee detection of arbitrary bit changes.

Use a fresh report path for each run. A failed check can leave an older
report in place. Require a successful exit and compare the report's
`acceptance_sha256` with the SHA-256 of the exact acceptance file supplied
to this run before using the result.

The simulation report checks each lossless raster variant against the
events observed by a seeded network. It reopens the saved descriptor,
verifies the recording and compares each decoded NPY file with the
monitor. The three windows cover a full run, a monitor attached after
nine steps at 3 ms per step, and a silent population. The late window
keeps its exact step duration and absolute offset in the descriptor.
The file header leaves the nonintegral sample rate unset.

The four `engine-codec-aer-<sender>-<receiver>.json` reports cover the
same transfers on each engine wheel. The `simulation_aer_loopback.py`
example sends a full window, a late window and a silent window over local
UDP. It compares the received events with the monitor, including absolute
ticks and channel IDs. The silent window sends no datagrams. Its transfer
description supplies the duration used to calculate zero firing rates.
The analysis requires an observed zero or one in each cell. Absolute ticks
remain integers even when they exceed the width of a NumPy origin counter.

The matched wheels exercise all four Python and Rust encoder/decoder
pairs. To check a base wheel alone, run the acceptance command with
`--profile python` in an environment without the engine. Omit
`--engine-wheel "$ENGINE_WHEEL"` from both the acceptance command
and the simulation check. Run only the Python to Python loopback command
in that environment. Keep reports from each profile separate.
Repeat the procedure for each wheel tag you intend to distribute.

[Select and verify a backend](spike_codec_cli.md#select-an-installed-backend).
[Measured installation and hardware profiles](../benchmarks/BENCHMARKS.md#installed-codec-catalogue).

### Exchange camera recordings between wheels

The wheel test job runs the [camera recording example](spike_codec_cli.md#record-a-camera-crop-with-separate-polarities)
in two installations before adding HDF5. One contains the base wheel alone.
The other pairs it with the Rust engine. Each installation writes a
recording and the other replays it against the original projection and
report. Both recordings must match byte for byte.

A synthetic camera fixture spans two NPY batches. Two events of the same
polarity occupy one cell across the batch boundary. Another event at the
same pixel has the opposite polarity. A final event lands in the one-row
tail of the second codec frame. The crop selects four occurrences and
keeps three occupied cells. Both installations also run the damaged-batch
test, including a silent selection that ends before the damaged batch.

The installed codec artefact contains `codecs-dvs-python.json` and
`codecs-dvs-rust.json` from the writers, plus `codecs-dvs-python-rust.json`
and `codecs-dvs-rust-python.json` from the readers. The job compares all
four reports, including the source digest, clock, crop, event counts,
raster digest and file digest.

### Recover a mixed verification batch

Each installation runs its own [batch verification command](spike_codec_cli.md#verify-several-recordings-in-one-process)
on a Spike Log recording and a camera recording from the other writer.
The five requests include a missing file, a copy with a damaged final
checksum and a repeated path. The command must return status 1, identify
both failures and finish the remaining requests in order.

The test restores both files and repeats the same command. All five
receipts must match independent single-file checks and the command must
return status 0. The wheel job retains `codecs-batch-python.json` and
`codecs-batch-rust.json` with both input digests and both sets of results.

### Exchange SCPN datastreams between wheels

The wheel job exercises the [SCPN recording example](spike_codec_cli.md#exchange-an-scpn-datastream)
with all eight lossless raster variants. Each installation writes a 16-layer
stream at 500 Hz, a stream with a 3 ms step and a silent stream with the
same 3 ms step. Each has 130 rows, including a final three-row frame.
The writer removes its temporary source JSON before the other installation
reconstructs it from `context.json` and `spikes.sc-codec` alone.

In the installed codec artefact, `codecs-scpn-python.json` and
`codecs-scpn-rust.json` record the SHA-256 digests of the original
datastream and both transfer files for each case. The receiving wheels
produce `codecs-scpn-python-rust.json` and `codecs-scpn-rust-python.json`
using the reconstructed JSON. The job requires all four reports to match.
These checks cover NeuroCore's file exchange. Running downstream quantum
and phase applications requires their own installations.

### Exchange waveform and event packets between wheels

Before adding the checkout to the import path, the wheel job checks
that both Python packages resolve inside the active environment. It runs
`sc-neurocore codec discover` with and without `--probe` and compares all
eight families and 18 ordered availability reports against the installed
API. Both profiles run the [paired receiver](../api/scpn_neurocore.md#decode-both-streams-together)
tests, including inconsistent metrics, rolling telemetry, sample limits and
rejection of masked observations before the sender publishes either stream.
They also verify that reusing a sender's clock record or editing a receiver's
copy preserves the original packet and its channel order.

The separate [SCPN bridge](../api/scpn_neurocore.md#retain-and-verify-both-compressed-streams)
check transfers only `packet.json`, `waveform.bin` and `events.bin` for each
case. It exercises all five waveform modes with active and silent AER
rasters. Each window has 65 rows and four channels, starting at tick 17
with a 1 µs period. Active events occur in the first two channels every
eight rows, including the last row.

Each writer reopens its own files. The other installation then decodes
the same files. Both verify the packet, clock and event positions.
The two lossless modes must reproduce every signed 16-bit sample,
including both extremes. In the other three modes, an active window
has one waveform detection at row 32 in the fourth channel, independent
of the AER events. Spike mode returns no waveform. The waveform and
full modes also report hashes of the finite float32 reconstructions.

Reports use little-endian samples and one byte per raster cell.
Matching reconstruction hashes establish agreement on these inputs.
They do not imply lossless sample recovery in either lossy mode.
The job compares `codecs-paired-python.json` and `codecs-paired-rust.json`
with each other and with the corresponding `codecs-paired-python-rust.json`
and `codecs-paired-rust-python.json` readbacks. These reports cover local
wheel interoperability. They do not establish who produced a packet.

### Verify simulation recordings through Studio

Both Linux release builds repeat the AER check through Studio in the
installation with the engine. The release job uses the packaged application
in process and runs the export in a supervised worker. It uploads the same
files that passed the simulation check. For each of the three windows and
four backend pairs, it checks the job receipt, the downloaded NPZ digest
and every raster cell against the monitor. The seed, absolute step range
and exact step duration stay in the simulation descriptor.

To reproduce the check, use the Linux wheel pair and native acceptance
report from the [wheel verification](#verify-a-wheel-pair-before-release).
In the same environment, run the following from the checkout.

```bash
checkout=$(pwd -P)
python -m pip install --require-hashes -r requirements/hub.txt
(
  cd "$REPORT_DIR" || exit 1
  python -I -B "$checkout/tools/installed_simulation_recording.py" \
    --checkout "$checkout" --acceptance engine-codec-acceptance.json \
    --base-wheel "$BASE_WHEEL" --engine-wheel "$ENGINE_WHEEL" \
    --studio --output studio-simulation.json
)
```

Inspect `studio_export` on the twelve AER cases in `studio-simulation.json`.
The release builds retain these fields in `codecs-native-simulation.json`.
Compare `raster_sha256` across runs. ZIP timestamps can change the digest
of the NPZ archive even when the raster is identical.

### Cross-build a Linux ARM64 engine wheel

On an x86-64 Linux build host, use the pinned Rust toolchain, its
`aarch64-unknown-linux-gnu` standard-library target, and the AArch64 GNU
C and C++ cross-compilers. Create and activate a virtual environment
using the CPython minor version you want the wheel to support, then run
these commands from the checkout.

```bash
interpreter=$(python -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')
python -m pip install --require-hashes -r requirements/maturin.txt
(
  cd bridge
  CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
    python -m maturin build --release --locked --target aarch64-unknown-linux-gnu \
    --interpreter "$interpreter" --out ../dist-arm64
)
```

Repeat for each required CPython minor version. For each resulting wheel,
run the [wheel-pair verification](#verify-a-wheel-pair-before-release) in
a Linux ARM64 environment with the matching CPython minor version.
The release workflow runs that check on a native ARM64 runner.

## Optional extras

| Install command | Use when | Adds |
| --- | --- | --- |
| `pip install "sc-neurocore[minimal]"` | Explicit v4 minimal install for 30-second smoke demos, Dockerfiles, and lab SOPs | No additional packages beyond base `numpy` / `scipy` |
| `pip install "sc-neurocore[core]"` | Explicit base install for reproducible scripts and Dockerfiles | No additional packages beyond base `numpy` / `scipy` |
| `pip install "sc-neurocore[training]"` | Training PyTorch-backed models; `auto_device()` skips CUDA GPUs unsupported by the installed PyTorch build | `torch`, `safetensors` |
| `pip install "sc-neurocore[nir]"` | Importing/exporting Neuromorphic Intermediate Representation graphs | `nir` |
| `pip install "sc-neurocore[neuroml]"` | Writing NeuroML 2 documents and validating them against the schema | `libNeuroML`, `tables` |
| `pip install "sc-neurocore[sonata]"` | Reading SONATA circuits through the reference library | `libsonata` |
| `pip install "sc-neurocore[hdl]"` | Equation-to-HDL workflows, unit-checked equations, packaged HDL primitives | `pint`; bundled `.v` / `.sv` / OpenROAD helper artefacts |
| `pip install "sc-neurocore[optics]"` | Source-checkout photonic-layout and GDSII round-trip checks | `gdsfactory` |
| `pip install "sc-neurocore[gpu]"` | Research-grade CuPy CUDA experiments; requires local CUDA compatibility and does not change PyTorch CUDA architecture support | `cupy-cuda12x` |
| `pip install "sc-neurocore[jax]"` | Research-grade JAX experiments; requires local accelerator/runtime compatibility | `jax`, `jaxlib` |
| `pip install "sc-neurocore[annealing]"` | D-Wave `neal` parity checks for the quantum-annealing bridge | `dwave-neal`, `dimod` |
| `pip install "sc-neurocore[quantum]"` | Research-grade quantum-circuit experiments; Qiskit/PennyLane are optional and never installed by default | `qiskit`, `pennylane`, `qiskit-aer` |
| `pip install "sc-neurocore[quantum-cognition]"` | Fisher-Posner experiments and the content watcher | everything of `quantum`, `watchdog` |
| `pip install "sc-neurocore[studio]"` | Web studio / local design UI | `fastapi`, `uvicorn`, `httpx`, `httpx2`; `nir` for the canvas's NIR export and import; `pint` and `sympy` for candidate-model units and equation diffs |
| `pip install "sc-neurocore[bioware]"` | Biological closed-loop and spike-sorting prototypes | `scikit-learn` |
| `pip install "sc-neurocore[docs]"` | Building this documentation locally | `mkdocs`, `mkdocs-material`, `mkdocstrings` |
| `pip install "sc-neurocore[dev]"` | Contributor lint/test work | `pytest`, `ruff`, `mypy`, `bandit`, docs helpers |

The `studio` and `full` extras require FastAPI 0.141.1 or later, AnyIO 4.17.0 or later
in the 4.x series, Pydantic 2.12 or later in the 2.x series, Starlette 1.11.2 or later in
the 1.x series and HTTPX2 2.18.4 or later in the 2.x series. The hosted job API uses
FastAPI's discriminated request schemas and AnyIO worker threads, and the storage protocol
uses Pydantic's conditional field omission to keep existing request formats. With an older
FastAPI the application does not start.

Use `full` only for local research environments where large optional packages
are acceptable:

```bash
pip install "sc-neurocore[full]"
```

The `hdl` and `full` profiles use the same wheel artefact set as the base
package: source RTL primitives under `hardware/`, baseline offline HDL
primitives under `hdl/primitives/`, safety SystemVerilog under
`hdl_gen/safety/`, and OpenROAD helper scripts under `hdl_gen/openroad_flow/`.
Those files are bundled with the wheel so install-time extras only decide which
Python dependencies are added; external synthesis tools still produce
device-specific bitstreams or routed reports locally.

## Offline HDL shipping profile

The `hdl-offline` shipping profile is the audited baseline for machines where
Vivado is unavailable or intentionally excluded from the install image. It
ships the static primitive RTL used by the baseline stochastic-computing FPGA
path:

- `sc_bitstream_encoder.v`
- `sc_bitstream_synapse.v`
- `sc_dense_layer_core.v`
- `sc_dense_matrix_layer.v`
- `sc_dotproduct_to_current.v`
- `sc_firing_rate_bank.v`
- `sc_lif_neuron.v`
- `sc_dcls_layer_core.v`
- `sc_dcls_tent_kernel.v`
- `sc_dcls_axonal_delay.v`
- `sc_graph_forward.v`
- `sc_softmax_attention.v`
- `sc_kuramoto_step.v`

Python consumers can enumerate or read those files from the installed wheel:

```python
from sc_neurocore.hdl.resources import baseline_primitive_text, list_baseline_primitive_rtl

for name in list_baseline_primitive_rtl():
    rtl = baseline_primitive_text(name)
```

Docker and conda consume the same wheel-contained resources:

```bash
docker build -f deploy/Dockerfile --build-arg INSTALL_EXTRAS=hdl -t sc-neurocore:hdl .
conda build conda/
```

The install-profile audit fails if the package-data pattern, static primitive
files, Docker HDL profile hook, or conda base runtime dependencies drift from
the release contract. Current audit evidence is recorded in
`benchmarks/results/install_profile_audit.json`.

The `full` profile is the CPU-side union for training, NIR, Studio, HDL, codec,
bioware, and quantum workflows. It is a local research environment profile, not
the standard user install. It deliberately does not pull GPU-, MPI-, Lava-,
Julia-, Go-, Mojo-, WGSL-, JAX-, or D-Wave-annealing-specific stacks because
those depend on local hardware, drivers, external runtimes, or reference
samplers used only by focused parity tests.

For the architecture-level classification of every optional extra, package
discovery exclude, and Cargo workspace exclude, see the
[Package Boundary Decision](../architecture/package_boundary_decision.md).
For the CI/dev install boundary of optional stacks such as `gdsfactory`,
`dwave-neal`, ONNX, Lava, snnTorch, SpikingJelly, CuPy, and MPI, see the
[Optional Dependency Matrix](optional_dependency_matrix.md).

Heavy backends are always opt-in. Qiskit, PennyLane, CuPy, JAX, Lava, MPI,
Julia, Go, Mojo, and WGSL tooling are research-grade integration surfaces until
their target environment, install profile, and verification artefacts are named
explicitly in the relevant docs. A default installation must not require them.

## Research-only polyglot layer

The source tree contains Julia, Go, Mojo, and WGSL implementations for selected
kernels. Treat this as a research and benchmarking layer, not as the shipped
runtime shape.

This layer exists to compare implementation strategies under controlled parity
and timing harnesses. It supports internal acceleration research only; it is
not a user-facing install profile, not part of the default wheel contract, and
not a prerequisite for standard simulation, training, NIR export, HDL
generation, or FPGA deployment.

Rules of thumb:

- A base `pip install sc-neurocore` does not require Julia, Go, Mojo, or WGSL
  tooling.
- `pip install "sc-neurocore[full]"` still does not imply a Julia, Go, Mojo, or
  WGSL toolchain; those runtimes remain source-checkout research dependencies.
- FPGA deployment emits SystemVerilog and tool scripts; it does not ship the
  polyglot benchmark matrix to the device.
- A polyglot file is authoritative only when a maintained Python loader uses it
  and tests cover that path.
- Mirror or transcript files under `src/sc_neurocore/accel/` are not evidence
  that a feature is shipped.

See [Acceleration Mirror Authority](accel_mirror_authority.md) for the
authoritative-entrypoint list.

## Hardware toolchains

FPGA and ASIC tools are external to Python packaging:

- Yosys / nextpnr are needed only when you want open-source synthesis or
  place-and-route.
- Vivado is needed only for Xilinx implementation and power/timing reports.
- Quartus is needed only for Intel FPGA implementation and reports.

The deploy command can still scaffold a project without those tools. Synthesis
and power reports appear only after an external toolchain has produced them.

### Version evidence for hardware reports

Hardware reports must name the EDA tool version that produced them. Current
release evidence uses:

| Tool | Version status | Scope |
| --- | --- | --- |
| AMD Vivado | `v2025.2` | SHD / PYNQ-Z2 synthesis evidence in `docs/CHANGELOG.md`. |
| OpenROAD | Not release-pinned yet | The ASIC flow can generate OpenROAD-compatible decks, but no committed OpenROAD place-and-route report is release evidence yet. |
| Yosys | Report-specific | Existing reports name the Yosys version beside the numbers because generic-cell counts vary by release. |

Do not quote OpenROAD area, power, timing, or GDS results until the exact
OpenROAD binary or container digest and PDK revision are recorded with the
report.

Before publishing a hardware report, capture the local toolchain inventory:

```bash
python tools/eda_toolchain_versions.py --pretty --out build/eda-toolchain.json
```

Release gates can also require specific tools and version substrings:

```bash
python tools/eda_toolchain_versions.py \
  --require vivado --expect vivado=v2025.2 \
  --require yosys --expect yosys=0.63
```

The JSON inventory records Vivado, OpenROAD, Yosys, nextpnr, IceStorm,
Trellis, Quartus, Lattice Diamond/Radiant, PYNQ, and OpenROAD/PDK pin fields.
