<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Optional dependency matrix
-->

# Optional Dependency Matrix

The base package must stay usable without heavyweight accelerator, vendor, or
interop stacks. Optional dependencies are grouped by the workflow that needs
them. This matrix records the declared install profile, the import checked by
tests, and the current CI/dev boundary.

| Dependency | Import surface | Install profile | CI/dev boundary | Evidence |
| --- | --- | --- | --- | --- |
| `torch-hd==5.8.4` | `torchhd` | `pip install "sc-neurocore[hdc-reference]"` | Required main-CI job `test-hdc-reference` uses the hash-pinned Linux/Python 3.14 CPU profile and runs `tests/test_hdc/` with `SC_NEUROCORE_REQUIRE_TORCHHD=1`. Genuine reference absence skips only outside that profile; broken installed references fail. | `tests/test_hdc/test_hdc_torchhd_reference.py`, `.github/workflows/hdc-reference.yml`, [semantic contract](../api/hdc_contract.md) |
| `gdsfactory>=9.0` | `gdsfactory` | `pip install "sc-neurocore[optics]"` | Dedicated CI job `test-optics-extra` installs `.[dev,optics]` and runs `tests/test_optics -q -rs` so GDSII round-trip tests execute with `gdsfactory`; default CPU jobs still skip GDSII tests when the extra is absent. | `tests/test_optics/test_gdsii_*.py`, `tests/test_optics/test_photonic_emitter_branches.py`, `.github/workflows/ci.yml` |
| `pymeep==1.36.0` | `meep` | Not on PyPI, so not declared in `pyproject.toml`: `pixi install --locked --manifest-path tools/meep/pixi.toml` installs it from conda-forge | Main-CI job `test-meep-reference` runs the adapter with the real Meep in that locked environment and hands its coverage to the union; elsewhere the simulation tests skip, and the tests of the requests run. | `tests/test_optics/test_photonic_meep_simulation.py`, `tests/test_optics/test_photonic_meep_requests.py`, `.github/workflows/meep-reference.yml` |
| `dwave-neal` + `dimod` | `neal`, `dimod` | `pip install "sc-neurocore[annealing]"` | Dedicated CI matrix lane `test-optional-extras (annealing)` installs `.[dev,annealing]` and runs `tests/test_bridges/test_quantum_annealing_neal_parity.py -q -rs`; default CPU jobs still skip the parity selector when either package is absent. | `tests/test_bridges/test_quantum_annealing_neal_parity.py`, `.github/workflows/ci.yml` |
| `onnx` | `onnx` | `dev`, `full`, `research` | Dedicated CI matrix lane `test-optional-extras (onnx-protobuf)` installs `.[dev]` and runs `tests/test_export/test_onnx_exporter_protobuf_graph.py -q -rs`; JSON export tests run without ONNX, while protobuf export tests skip when ONNX is absent outside that lane. | `tests/test_export/test_onnx_exporter_protobuf_graph.py`, `tests/test_export/test_onnx_export*.py`, `.github/workflows/ci.yml` |
| `lava-nc` | `lava` | Not declared in `pyproject.toml`: the latest `lava-nc` (0.10.0) requires Python `<3.11`, and SC-NeuroCore requires Python `>=3.14`, so the two cannot be installed together. | Loihi/Lava adapter packages are handoff artefacts; the dependency is recorded in generated adapter manifests rather than imported by default CI. | `tests/test_nir_neuromorphic_adapters.py` |
| `snntorch==1.0.0` | `snntorch`, `nirtorch` | `pip install "sc-neurocore[interop-snntorch]"` | Required CI job `test-nir-interoperability (snntorch)` uses separate hash-pinned Linux/Python 3.14 CPU dependencies, tests an installed wheel in both inference directions, and rejects any supported-profile skip. The public FX adapter normalises scalar parameters. | `tests/test_nir_bridge/test_snntorch_bridge.py`, `tests/test_nir_bridge/test_snntorch_bridge_export.py`, `tests/test_nir_bridge/test_scalar_broadcast.py`, `.github/workflows/ci.yml`, `docs/guides/nir_integration.md` |
| `sinabs==3.1.3` | `sinabs`, `nirtorch` | `pip install "sc-neurocore[interop-sinabs]"` in a separate environment | Required CI job `test-nir-interoperability (sinabs)` pairs `nir==1.0.4` with `nirtorch==2.0.2`, exercises actual upstream export/file boundaries, and rejects supported-profile skips. Native exponential/inclusive Sinabs dynamics are distinct from the Euler/strict SC reference. | `tests/test_nir_bridge/test_sinabs_runtime.py`, `.github/workflows/ci.yml`, `docs/guides/nir_integration.md` |
| `spikingjelly` | `spikingjelly.activation_based` | Not declared in `pyproject.toml`; install upstream commit `2797c5575515b59d7f09a3d5b732d6d25e148d13` manually for NIR export support. | Verified with `nir==1.0.7`. NIR 1.0.8 removed `input_type`/`output_type` from `nir.LIF` while this upstream exporter still supplies them, so the latest/latest pairing fails before SC-NeuroCore receives a graph. The test skips when SpikingJelly is absent outside an explicit interop run. | `tests/test_nir_bridge/test_spikingjelly_interop.py`, `docs/guides/nir_integration.md` |
| `cupy-cuda12x>=12.0` | `cupy`, `cupyx` | `pip install "sc-neurocore[gpu]"` | GPU path depends on local CUDA compatibility; default and CI CPU paths must not import CuPy. PyTorch training uses its separate `training` extra, and `auto_device()` falls back when the installed PyTorch build does not support the local GPU compute capability. | `pyproject.toml`, `docs/guides/faq.md`, `docs/api/training.md` |
| `mpi4py>=3.0` | `mpi4py` | `pip install "sc-neurocore[mpi]"` | Dedicated CI matrix lane `test-optional-extras (mpi)` installs Open MPI plus `.[dev,mpi]` and runs `tests/test_mpi_runner_real.py tests/test_mpi_driver_real.py -q -rs`; distributed execution outside CI requires a local `mpirun` runtime. | `tests/test_mpi_runner_real.py`, `tests/test_mpi_driver_real.py`, `tests/_mpi_helpers/network_ranks.py`, `tests/_mpi_helpers/driver_ranks.py`, `.github/workflows/ci.yml` |
| `jax` + `jaxlib` | `jax`, `jaxlib` | `pip install "sc-neurocore[jax]"` | Dedicated CI matrix lane `test-optional-extras (jax)` installs `.[jax]` from the hash-pinned lock `requirements/ci-jax.txt` (`jax==0.12.2`, on the processor) and runs `tests/test_jax_*.py tests/test_accel/test_jax_custom_vjp.py tests/test_brunel_translator_v15_jax.py -q -rs`, so the backend and the dense layer are measured there. The engine workflow runs a part of these tests on Linux, macOS and Windows; the other CPU jobs have no JAX. The published wheels of `jaxlib` need a processor with AVX2. | `tests/test_jax_layer.py`, `tests/test_accel/test_jax_custom_vjp.py`, `requirements/ci-jax.txt`, `.github/workflows/ci.yml` |
| `qiskit` + `qiskit-aer` + `pennylane` | `qiskit`, `qiskit_aer`, `pennylane` | `pip install "sc-neurocore[quantum]"` | Main CI `test` job installs the hash-pinned local CPU simulator lock `requirements/ci-quantum.txt` (`qiskit==2.6.3`, `qiskit-aer==0.18.4`, `pennylane==0.45.1`) on Python 3.14 and 3.15 so local simulator regressions execute without skips; cloud IBM Quantum credentials/services remain outside CI. | `src/sc_neurocore/quantum/hardware_bridge.py`, `requirements/ci-quantum.txt`, `.github/workflows/ci.yml` |
| `qiskit-ibm-runtime` | `qiskit_ibm_runtime` | `pip install "sc-neurocore[quantum]"` | Dedicated CI matrix lane `test-optional-extras (quantum-cognition)` installs `.[quantum-cognition]` from the hash-pinned lock `requirements/ci-quantum-cognition.txt` and runs `tests/test_quantum_cognition_ibm_client.py -q -rs` in the local testing mode of the client, which needs no account. The other CPU jobs do not have the client, and there these tests skip. | `tests/test_quantum_cognition_ibm_client.py`, `requirements/ci-quantum-cognition.txt`, `.github/workflows/ci.yml` |
| `watchdog>=7.1.1,<8` | `watchdog` | `pip install "sc-neurocore[quantum-cognition]"` | Main CI `test` job installs it with the hash-pinned lock `requirements/ci-quantum.txt`, so the native file events of the content watcher are tested on Python 3.14 and 3.15. Where it is absent the watcher polls, and only the tests of native events skip. | `tests/test_quantum_cognition_file_watcher.py`, `requirements/ci-quantum.txt` |

## Rules

- Do not add a package to the base dependency set just to satisfy an optional
  test.
- If a test uses `pytest.importorskip`, the matrix must name the import and the
  install profile or state that the dependency is manual.
- If an optional dependency becomes part of a declared profile, update
  `pyproject.toml`, this matrix, and the focused matrix contract test together.
- CI jobs that install optional profiles must name the profile explicitly and
  run the matching focused test selector.
