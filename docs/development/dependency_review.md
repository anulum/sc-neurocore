<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — declared dependency review
-->

# Declared dependency review

[deptry](https://deptry.com/) checks four things:

- every third-party module the package imports from `src` is declared in `pyproject.toml` (**DEP001**);
- every declared dependency is imported (**DEP002**);
- no module is imported only because another dependency brings it in (**DEP003**);
- no development dependency is imported by the package (**DEP004**).

The `dependency-declarations` job of `ci.yml` runs it on every change. It runs in an environment that holds only
deptry and its hash-locked dependencies (`requirements/deptry.txt`), so the result depends on `pyproject.toml` and
`src`, not on what happens to be installed. The build gate requires the job.

On 2026-12-09, deptry 0.25.1 reported 170 findings in 53 modules in the full development environment. It
reported 187 in a deptry-only environment; the difference is module names guessed for packages that were not
installed. Every one of them has a verdict below. Nothing was removed on the strength of this review. Removing a
declared dependency or an import is a separate, reviewed change, listed under follow-ups.

## Fixed in `pyproject.toml`

| Module or distribution | Finding | Change |
|---|---|---|
| `pydantic`, `starlette`, `anyio` | Studio imports them in 62 places, 61 at module level; they came only through `fastapi` (DEP003). | Declared in the `studio` extra, within the bounds `fastapi` sets. |
| `h5py` | The NIR interchange notes, the SONATA importer and the dataset readers import it inside functions; it came only through `nir` (DEP003). | Declared in the `nir` and `sonata` extras. |
| `cupy-cuda12x` (`cupy`, `cupyx`), `dwave-neal` (`neal`), `libNeuroML` (`neuroml`), `torch-hd` (`torchhd`), `basis-set-exchange`, `PyWavelets` (`pywt`), `scikit-learn` (`sklearn`), `PySide6-WebEngine` (`PySide6`), `pyyaml` (`yaml`), `opentelemetry-api`, `qiskit-aer`, `qiskit-ibm-runtime`, `scpn-studio-platform`, `tomli-w`, `typing-extensions` | The distribution and import names differ, so deptry reported a used dependency as unused and its module as undeclared. | `[tool.deptry.package_module_name_map]`. |
| The `dev`, `dev-full` and `docs` extras (pytest and its plugins, mypy, ruff, bandit, hypothesis, filelock, pyyaml, mojo, the documentation tools, the full development stack) | Tools, never imported by the package (DEP002). | `optional_dependencies_dev_groups`. |

## Optional modules the package does not declare (DEP001, and DEP003 where installed)

| Module | Where it is imported | How | Verdict |
|---|---|---|---|
| `dwave` | `bridges/annealing_backends.py` | under a guard | D-Wave's cloud sampler (`dwave-system`) needs an account; the `annealing` extra provides the local samplers. |
| `gdstk` | `bridges/photonic_noc.py` | under a guard | Installed with `gdsfactory` by the `optics` extra. Follow-up: declare it when that extra is next revised. |
| `lava` | `integrations/lava_bridge.py` (9) | under a guard | The Intel Lava bridge is optional and not offered as an extra. |
| `llm` | `quantum_cognition/gotm_brain.py`, `quantum_cognition/__main__.py` | under a guard | The research module's language-model client. |
| `meep` | `optics/_photonic_meep.py` | inside functions | Meep is distributed through conda, not PyPI. |
| `nupack` | `bridges/dna_mapper.py` | under a guard | NUPACK is not distributed on PyPI. |
| `psutil` | `quantum_cognition/bridge_adapter.py` | inside a function, under a guard | Falls back to `/proc/meminfo`. |
| `pynq` | `drivers/sc_neurocore_driver.py` | inside a function, under a guard | Comes with the PYNQ board image. |
| `sc_neurocore_engine` | 28 files | under a guard, inside functions, or by `importlib.import_module` | The companion Rust wheel, installed separately. |
| `scpn_cross_layer_integration_L1_L7` | `experiments/l7_symbolic_coupling.py` | **at module level, without a guard** | A private research package the script puts on `sys.path`. The module cannot be imported without it. Follow-up. |
| `scpn_evo2_real_interface`, `scpn_opentrions_verify` | `drivers/verify_hardware_link.py` | inside a function, under a guard | Private laboratory interfaces. |
| `setuptools` | `src/build_support.py` | at module level | The build backend helper; `setuptools` is a build requirement, not a runtime one. |
| `tomli` | `compiler/platforms/registry.py`, `conversion/if_julia_configuration.py`, `neurons/schema_validator.py`, `neurons/universal_dsl.py` | fallbacks | Fallbacks for Python before 3.11, which `requires-python = ">=3.14"` never reaches. Kept for now: co-simulation receipts bind three of these files, and the coverage exclusion ratchet admits only deletions in the omitted `if_julia_configuration.py`. Follow-up. |
| `tonic` | `sensors/dvs.py` | inside a function, under a guard | The optional event-camera dataset loader. |
| `torchvision` | `src/sc_neurocore/studio/_training_datasets.py` | inside a function, under a guard | The MNIST source; its absence is refused by name. |
| `wandb` | `learning/callbacks.py` | inside a function, under a guard | The optional experiment-logger callback. |
| `watchdog` | `quantum_cognition/fs_watcher.py` | under a guard | Falls back to polling. |

## Declared distributions the package does not import (DEP002)

| Distribution | Extra | Verdict |
|---|---|---|
| `nirtorch` | `interop-snntorch`, `interop-sinabs` | Used: `nir_bridge/snntorch_bridge.py` loads it through the bare `import_module` alias, a form deptry does not follow. |
| `jaxlib` | `jax`, `dev-full` | The runtime backend `jax` needs. |
| `sinabs` | `interop-sinabs` | The interop target that the NIR interoperability lane and its tests exercise. |
| `opentelemetry-api` | `studio`, `full` | Bounds on FastAPI's telemetry dependency: one release refuses its calls, and later minor releases are untested. |
| `httpx2` | `studio`, `full` | Starlette's TestClient transport, which the `studio` extra provides on purpose. |
| `torch-hd` | `hdc-reference` | The reference implementation of the HDC parity tests. |
| `dwave-neal` | `annealing` | The reference sampler of the annealing parity tests. |
| `libNeuroML` | `neuroml` | The NeuroML importer uses only the standard library; the tests use `libNeuroML` to validate documents. Follow-up. |
| `networkx` | `full`, `research` | Not imported by the package; the install-profile audit lists it. Follow-up. |
| `ase`, `basis-set-exchange`, `cclib`, `periodictable` | `chemistry` | Not imported anywhere in the repository. Follow-up. |

## Follow-ups

Each is a separate change with its own review; none is made automatically.

1. `experiments/l7_symbolic_coupling.py`: guard the private import, or move the script out of the package.
2. The `chemistry` extra, `networkx` in the `full` and `research` extras, and `libNeuroML` in the `neuroml` extra:
   remove, or document what installs them for.
3. The four `tomli` fallbacks: remove them, renewing the co-simulation receipts that bind three of those files.
4. `gdstk`: declare it in the `optics` extra.
