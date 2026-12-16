<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Validation and coverage scope -->

# Validation

## Test Matrix

| Suite | Count | Scope |
|-------|------:|-------|
| Python unit/integration | — | `pytest tests/` over every tracked test module; the README's generated capability table gives the current test-file count |
| Rust engine | CI-listed | `cargo test --manifest-path engine/Cargo.toml` |
| Bridge (PyO3) | — | Maturin build + Python import smoke test |
| HDL formal verification | 92 proof jobs | SymbiYosys `.sby` jobs under `hdl/formal/` (catalogue model checks and legacy SC cores; the README's count is test-bound) |

CI runs tests on Python 3.11–3.14 (Ubuntu) and the Rust engine tests on Ubuntu, Windows and macOS.

## CI Validation Gates

All gates must pass before merge.

| Gate | Workflow | What it enforces |
|------|----------|------------------|
| ruff format | `ci.yml` | `ruff format --check` |
| ruff | `ci.yml` | `ruff check` (import hygiene, code quality) |
| bandit | `ci.yml` | Security static analysis (SAST) |
| test + coverage | `ci.yml` | `pytest --cov-fail-under=100` on Python 3.11, 3.12, 3.13, 3.14 |
| installed NIR interoperability | `ci.yml` | Separate hash-pinned snnTorch and Sinabs profiles, real conversions, nonempty JUnit results and zero supported-profile skips |
| spdx-guard | `ci.yml` | SPDX license headers on all `.py`, `.rs`, `.v` files |
| build | `ci.yml` | `python -m build` + smoke import |
| rust-lint | `v3-engine.yml` | `cargo fmt --check` + `cargo clippy -D warnings` |
| rust-test | `v3-engine.yml` | `cargo test` on Ubuntu, Windows and macOS |
| bridge-build | `v3-engine.yml` | Maturin build + v3 integration tests |
| wheels | `v3-wheels.yml` | Cross-platform wheel builds (Linux, macOS, Windows) |
| installed engine ABI | `v3-wheels.yml` | Capture facade/extension identities from site-packages outside the checkout and retain the measured inventory |
| default ABI reference | `v3-wheels.yml` | Compare every interface field with the qualified Linux x86-64 / CPython 3.12 / NumPy 2.2.3 default-feature reference |
| ABI proof tool coverage | `ci.yml` | 100% statement and branch coverage of inventory/comparison tools, including actual CLI subprocesses |
| pre-commit | `pre-commit.yml` | Trailing whitespace, YAML/TOML, typos, ruff format |
| codeql | `codeql.yml` | GitHub CodeQL security analysis |
| scorecard | `scorecard.yml` | OpenSSF Scorecard supply-chain audit |
| docs | `docs.yml` | MkDocs build verification |

## Studio optional engine typing

The E-I and model simulator getter annotations match the native bridge callable
contract in both dependency profiles. Focused HTTP tests exercise model and
network requests; a separate isolated interpreter without the engine SDK verifies
health, real NumPy E-I simulation and adaptive-threshold model simulation.
The annotation change preserves simulation bodies and numerical behavior.

## Studio input identity

Model-run contracts check exact Python and NumPy constructor integers,
including seeds above 2^53, and reject fractional, boolean and non-finite
inputs. HTTP experiment checks exercise both explicit and legacy parameter
seeds against direct model steps, cache receipts and replay packs.
The installed-wheel browser gate checks Poisson controls and full-domain
seeds through both catalogue and equation workspaces, saved sessions and
a separate replay interpreter. See the [installed browser gate](CONTRIBUTING.md#installed-studio-browser-acceptance).

## Coverage Policy

The installed snnTorch job measures `execution_metadata.py`, `graph_identity.py`
and `snntorch_bridge.py` with 100% statement and branch coverage. It uses an
independent coverage configuration, so the package-wide NIR omission below
does not exclude these modules from that required gate. The separate Sinabs
profile exercises its compatible legacy NIR reader and exporter.

The desktop configuration checks also exercise an actual reader-only FIFO in
a separate interpreter and retain regular-file symlink compatibility. Profile
coverage includes that child through the configured subprocess and immediate-exit
patches; these checks do not qualify the full desktop installation.

`tests/test_studio_desktop_paths.py` and
`tests/test_studio_desktop_configuration.py` exercise the desktop profile
contract on real filesystems: XDG defaults and overrides, private new
directories, legacy project preservation, symlink cycles, bounded schema
refusal and atomic configuration replacement. These focused checks cover
the profile modules; desktop window, installer and lifecycle qualification
remain separate.

Engine interface capture and comparison have dedicated tests under
`tests/test_tools/test_engine_abi_inventory*.py` and
`tests/test_tools/test_engine_abi_contracts.py`. These exercise the real CLI,
live global pickle identities, editable-installation refusal and damaged
inventory rejection. [Engine bridge contracts](docs/guides/engine_bridge_contracts.md)
describe the evidence scope and the additional per-binding behavioral proof.

`tests/test_mckean_source_engine_binding.py` exercises the canonical installed
McKean class and complete native batch: numerical traces, array dtype/layout,
input preservation, atomic failure, configured reset, instance-pickle refusal
and the public Rust dispatcher. `tests/test_mckean_engine_binding.py` covers the
distinct retained SC triangular profile. These contracts keep both model
identities explicit; they do not substitute for the other binding owners.

- Threshold: 100% (enforced by `pytest --cov-fail-under=100`) of the measured
  files. The scope below is generated from `pyproject.toml
  [tool.coverage.run] omit` and checked on every commit; the reason for each
  pattern stands next to it in that file.

<!-- coverage-scope:begin (generated by tools/coverage_scope.py; do not edit) -->

The coverage threshold applies to 1,469 of 1,971 Python files under
`src/sc_neurocore` (295,993 of 407,029 source lines, 72.7 %). The remaining
502 files (111,036 lines) are omitted by the patterns below and are not part of
the percentage. An omitted file may still have tests; the gate does not measure them.

| Omission pattern | Files | Source lines |
| --- | ---: | ---: |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/quantum/hardware_bridge.py` | 1 | 148 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/quantum_cognition/bridge_adapter.py` | 1 | 551 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/integrations/lava_bridge.py` | 1 | 164 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/safety_cert/_vivado_runner.py` | 1 | 118 |
| `*/training/*` | 14 | 4,117 |
| `*/conversion/*` | 31 | 4,782 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/qat/torch_qat.py` | 1 | 367 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/qat/lsq.py` | 1 | 301 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/qat/pact.py` | 1 | 123 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/qat/observers.py` | 1 | 349 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/adapters/sonata.py` | 1 | 375 |
| `*/src/sc_neurocore/nir_bridge/[efghinpqs]*.py` | 30 | 9,781 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/jax_backend.py` | 1 | 663 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/layers/jax_dense_layer.py` | 1 | 240 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/julia/neurons/__init__.py` | 1 | 643 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/julia/solvers/__init__.py` | 1 | 65 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/julia/scpn/__init__.py` | 1 | 115 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/julia/mixed_dense/__init__.py` | 1 | 94 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/julia/adc_to_spike/__init__.py` | 1 | 103 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/go/rk4_neurons/__init__.py` | 1 | 163 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/go/dcls_tent/__init__.py` | 1 | 134 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/go/mixed_dense/__init__.py` | 1 | 118 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/go/adc_to_spike/__init__.py` | 1 | 124 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/mojo/rk4_neurons/__init__.py` | 1 | 164 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/mojo/dcls_tent/__init__.py` | 1 | 137 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/mojo/mixed_dense/__init__.py` | 1 | 119 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/mojo/adc_to_spike/__init__.py` | 1 | 125 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/adaptive_threshold_if.py` | 1 | 213 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/adaptive_threshold_moe.py` | 1 | 140 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/adex.py` | 1 | 708 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/aihara_map_neuron.py` | 1 | 224 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/alpha_motor_neuron.py` | 1 | 209 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/amari_field.py` | 1 | 178 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/astrocyte.py` | 1 | 108 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/atype_k_neuron.py` | 1 | 165 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/balanced_resonate_and_fire.py` | 1 | 333 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/benda_herz.py` | 1 | 103 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/bertram_phantom.py` | 1 | 214 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/bk_neuron.py` | 1 | 178 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/booth_rinzel.py` | 1 | 200 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/brainscales_adex.py` | 1 | 84 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/brunel_wang.py` | 1 | 293 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/butera_respiratory.py` | 1 | 218 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/cazelles_map.py` | 1 | 370 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/cerebellar_basket_neuron.py` | 1 | 168 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/chandelier_neuron.py` | 1 | 155 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/chay.py` | 1 | 160 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/chay_keizer.py` | 1 | 233 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/chay_keizer_minimal.py` | 1 | 189 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/chialvo_map.py` | 1 | 512 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/clif.py` | 1 | 102 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/coba_lif.py` | 1 | 430 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/cochlear_hair_cell.py` | 1 | 145 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/compte_wm.py` | 1 | 374 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/connor_stevens.py` | 1 | 469 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/courage_nekorkin_map.py` | 1 | 387 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/dcn_neuron.py` | 1 | 253 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/de_schutter_purkinje.py` | 1 | 362 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/dendritic_nmda.py` | 1 | 208 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/direction_selective_rgc.py` | 1 | 140 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/dpi_neuron.py` | 1 | 464 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/durstewitz_dopamine.py` | 1 | 320 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/ermentrout_kopell_map_neuron.py` | 1 | 360 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/escape_rate.py` | 1 | 230 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/expif.py` | 1 | 648 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/fitzhugh_nagumo.py` | 1 | 429 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/fitzhugh_rinzel.py` | 1 | 482 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/gamma_motor_neuron.py` | 1 | 101 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/gamma_renewal.py` | 1 | 89 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/glif.py` | 1 | 585 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/golgi_cell.py` | 1 | 401 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/golomb_fs.py` | 1 | 289 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/granule_cell.py` | 1 | 269 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/gutkin_ermentrout.py` | 1 | 196 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/hay_l5.py` | 1 | 437 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/hill_tononi.py` | 1 | 287 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/hindmarsh_rose.py` | 1 | 476 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/hodgkin_huxley.py` | 1 | 397 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/ibarz_tanaka_map.py` | 1 | 427 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/izhikevich2007.py` | 1 | 464 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/jansen_rit.py` | 1 | 242 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/lapicque.py` | 1 | 428 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/larter_breakspear.py` | 1 | 186 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/lugaro_cell.py` | 1 | 103 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/marder_stg.py` | 1 | 323 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/martinotti_neuron.py` | 1 | 370 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/mat.py` | 1 | 166 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/mcculloch_pitts.py` | 1 | 221 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/mckean.py` | 1 | 103 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/medvedev_map.py` | 1 | 615 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/mihalas_niebur.py` | 1 | 440 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/morris_lecar.py` | 1 | 301 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/motor_unit.py` | 1 | 308 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/multicompartment_mcn.py` | 1 | 390 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/neurogrid.py` | 1 | 202 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/nlif.py` | 1 | 134 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/non_resetting_lif.py` | 1 | 137 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/perfect_integrator.py` | 1 | 298 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/pernarowski.py` | 1 | 491 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/pinsky_rinzel.py` | 1 | 310 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/pospischil.py` | 1 | 341 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/pv_fast_spiking_neuron.py` | 1 | 327 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/quadratic_if.py` | 1 | 286 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/rall_cable.py` | 1 | 141 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/renshaw_cell.py` | 1 | 265 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/rulkov_map.py` | 1 | 425 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_chaotic_map_neuron.py` | 1 | 112 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_clipped_logistic_bursting_map.py` | 1 | 486 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_clipped_rational_recovery_map.py` | 1 | 347 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_decoupled_adaptation_ion_mass.py` | 1 | 112 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_four_state_glif.py` | 1 | 508 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_non_resetting_adaptive_lif.py` | 1 | 98 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_resetting_wilson_hr.py` | 1 | 456 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_scaled_reset_adaptive_if.py` | 1 | 377 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_sigma_delta_accumulator.py` | 1 | 55 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_six_state_thalamocortical.py` | 1 | 404 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_stochastic_rate_adaptation.py` | 1 | 121 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_triangular_mckean.py` | 1 | 424 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_upward_crossing_rulkov_map.py` | 1 | 385 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sc_wb_nmda_magnesium_block.py` | 1 | 153 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sfa.py` | 1 | 156 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sherman_rinzel_keizer.py` | 1 | 134 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/siegert.py` | 1 | 105 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sigma_delta.py` | 1 | 91 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sigmoid_rate.py` | 1 | 183 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/spinnaker_lif.py` | 1 | 116 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/srm0.py` | 1 | 177 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/sst_neuron.py` | 1 | 386 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/stellate_cell.py` | 1 | 199 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/terman_wang.py` | 1 | 454 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/theta.py` | 1 | 234 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/threshold_linear_rate.py` | 1 | 155 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/unipolar_brush_cell.py` | 1 | 118 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/upper_motor_neuron.py` | 1 | 185 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/vip_neuron.py` | 1 | 312 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/wang_buzsaki.py` | 1 | 131 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/wendling.py` | 1 | 172 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/wilson_cowan.py` | 1 | 245 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/wilson_hr.py` | 1 | 436 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/wong_wang.py` | 1 | 294 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/yamada.py` | 1 | 159 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/network/mpi_runner.py` | 1 | 293 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/__main__.py` | 1 | 16 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/dsl_cli.py` | 1 | 383 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/quantum_cognition/__main__.py` | 1 | 460 |
| `*/experiments/*` | 27 | 3,084 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/quantum_cognition/fs_watcher.py` | 1 | 264 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/viz/plots.py` | 1 | 285 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/accel/julia/studio/__init__.py` | 1 | 7 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/__init__.py` | 1 | 9 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_event_training_runtime.py` | 1 | 85 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_ice40_route_replay.py` | 1 | 99 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_attach.py` | 1 | 217 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_control.py` | 1 | 398 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_conversion.py` | 1 | 255 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_datasets.py` | 1 | 98 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_events.py` | 1 | 207 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_evidence.py` | 1 | 97 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_job.py` | 1 | 671 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_live_attach.py` | 1 | 143 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_stream.py` | 1 | 129 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/_training_weight_capture.py` | 1 | 114 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/analysis_contract.py` | 1 | 125 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/analysis_manifest.py` | 1 | 224 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/app.py` | 1 | 188 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/behavior_probe.py` | 1 | 370 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/benchmark_contribution.py` | 1 | 316 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/benchmark_databank.py` | 1 | 106 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/dcls.py` | 1 | 261 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/graph_job.py` | 1 | 164 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/hardware_catalogue.py` | 1 | 149 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/templates.py` | 1 | 121 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/trace_import.py` | 1 | 104 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/trace_projection.py` | 1 | 334 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/training.py` | 1 | 325 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/training_contract.py` | 1 | 533 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/training_preregistration.py` | 1 | 196 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/training_refusals.py` | 1 | 20 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_catalogue.py` | 1 | 118 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_diff.py` | 1 | 271 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_document.py` | 1 | 53 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_expressions.py` | 1 | 78 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_job_contract.py` | 1 | 106 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_job_tasks.py` | 1 | 113 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_package.py` | 1 | 519 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_run.py` | 1 | 259 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_unit_expressions.py` | 1 | 257 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_unit_functions.py` | 1 | 188 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_unit_values.py` | 1 | 279 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/candidate_units.py` | 1 | 175 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/catalogue_query.py` | 1 | 262 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/catalogue_readiness.py` | 1 | 97 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/compile_work_bound.py` | 1 | 201 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/compiler.py` | 1 | 99 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/models.py` | 1 | 50 |
| `*/src/sc_neurocore/studio/model_co*.py` | 3 | 1,201 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/model_guarantee.py` | 1 | 308 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/model_introspection.py` | 1 | 249 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/model_scan.py` | 1 | 280 |
| `*/src/sc_neurocore/studio/eq*.py` | 3 | 893 |
| `*/src/sc_neurocore/studio/evi*.py` | 5 | 1,467 |
| `*/src/sc_neurocore/studio/event_t*.py` | 3 | 377 |
| `*/src/sc_neurocore/studio/fre*.py` | 1 | 272 |
| `*/src/sc_neurocore/studio/project_[mp]*.py` | 3 | 432 |
| `*/src/sc_neurocore/studio/ru*.py` | 1 | 277 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/readiness_seal.py` | 1 | 115 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/synthesis_capacity.py` | 1 | 128 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/synthesis_cell_costs.py` | 1 | 122 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/synthesis_profiles.py` | 1 | 95 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/synthesis_provenance.py` | 1 | 306 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/simulation_manifest.py` | 1 | 237 |
| `*/src/sc_neurocore/studio/network_hardware*.py` | 2 | 733 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/network_notebook.py` | 1 | 354 |
| `*/src/sc_neurocore/studio/nir_*.py` | 2 | 185 |
| `*/src/sc_neurocore/studio/notebook_*.py` | 1 | 82 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/nullclines.py` | 1 | 243 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/workspace_lock.py` | 1 | 245 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/adaptive_precision.py` | 1 | 129 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/audit_archive_jobs.py` | 1 | 97 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/candidate_jobs.py` | 1 | 210 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/candidates.py` | 1 | 104 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/common.py` | 1 | 133 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/compiler.py` | 1 | 325 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/compiler_result.py` | 1 | 56 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/cosim.py` | 1 | 52 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/fit_jobs.py` | 1 | 245 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/frontend.py` | 1 | 215 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/graph_jobs.py` | 1 | 248 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/identity.py` | 1 | 493 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/jobs.py` | 1 | 75 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/model_scan_jobs.py` | 1 | 61 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/training.py` | 1 | 131 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/training_weight_jobs.py` | 1 | 76 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/training_weights.py` | 1 | 242 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/evidence_jobs.py` | 1 | 241 |
| `*/src/sc_neurocore/studio/api/pre*.py` | 2 | 641 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/deploy.py` | 1 | 48 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/synthesis.py` | 1 | 210 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/api/system.py` | 1 | 62 |
| `*/src/sc_neurocore/studio/api/ha*.py` | 1 | 33 |
| `*/src/sc_neurocore/studio/desktop/*` | 13 | 2,264 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/__init__.py` | 1 | 755 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/action_evidence.py` | 1 | 206 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/api_process_lock.py` | 1 | 111 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/audit_quarantine_archive.py` | 1 | 880 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/auth_throttle.py` | 1 | 296 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/capabilities.py` | 1 | 360 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/compile_process.py` | 1 | 206 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/deployment_profiles.py` | 1 | 288 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/equation_ir_process.py` | 1 | 253 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/evidence_bundle.py` | 1 | 599 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/evidence_bundle_payloads.py` | 1 | 340 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/evidence_classification.py` | 1 | 30 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/evidence_limits.py` | 1 | 57 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/model_compile_process.py` | 1 | 55 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/model_cosim_process.py` | 1 | 85 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/nir_compile_process.py` | 1 | 79 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/operator.py` | 1 | 318 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/training_checkpoint.py` | 1 | 321 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/training_config_storage.py` | 1 | 115 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/training_evidence.py` | 1 | 328 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/training_process.py` | 1 | 198 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/training_weight_loader.py` | 1 | 116 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/training_weights.py` | 1 | 931 |
| `*/src/sc_neurocore/studio/platform/pi*.py` | 1 | 166 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/policy.py` | 1 | 78 |
| `*/src/sc_neurocore/studio/platform/policy_[agm]*.py` | 4 | 885 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/policy_routes.py` | 1 | 48 |
| `*/src/sc_neurocore/studio/platform/policy_routes_[cdpr]*.py` | 4 | 673 |
| `*/src/sc_neurocore/studio/platform/pre*.py` | 1 | 670 |
| `*/src/sc_neurocore/studio/platform/stu*.py` | 1 | 122 |
| `*/src/sc_neurocore/studio/platform/storage_[cgmopqrtv]*.py` | 29 | 4,731 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_event_admission.py` | 1 | 257 |
| `*/src/sc_neurocore/studio/platform/storage_ar*.py` | 5 | 912 |
| `*/src/sc_neurocore/studio/platform/storage_admission_[cpr]*.py` | 3 | 616 |
| `*/src/sc_neurocore/studio/platform/storage_di*.py` | 1 | 295 |
| `*/src/sc_neurocore/studio/platform/storage_isolated_r*.py` | 1 | 81 |
| `*/src/sc_neurocore/studio/platform/storage_li*.py` | 2 | 568 |
| `*/src/sc_neurocore/studio/platform/storage_launcher_[eps]*.py` | 3 | 404 |
| `*/src/sc_neurocore/studio/platform/storage_launcher_cl*.py` | 2 | 207 |
| `*/src/sc_neurocore/studio/platform/storage_names*.py` | 1 | 102 |
| `*/src/sc_neurocore/studio/platform/storage_named_a*.py` | 2 | 332 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_seed_ingress.py` | 1 | 288 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_service.py` | 1 | 170 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_snapshot.py` | 1 | 40 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_supervision.py` | 1 | 215 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_supervision_client.py` | 1 | 178 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_supervision_protocol.py` | 1 | 213 |
| `*/src/sc_neurocore/studio/platform/storage_spo*.py` | 1 | 306 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_worker_bootstrap.py` | 1 | 264 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_worker_launcher.py` | 1 | 348 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/storage_worker_tree.py` | 1 | 257 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/backup_plan.py` | 1 | 374 |
| `*/src/sc_neurocore/studio/platform/identity_*.py` | 3 | 220 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs.py` | 1 | 95 |
| `*/src/sc_neurocore/studio/platform/jobs_[acfpr]*.py` | 16 | 2,128 |
| `*/src/sc_neurocore/studio/platform/jobs_mo*.py` | 1 | 284 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_manager_custody.py` | 1 | 186 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_manager_state.py` | 1 | 126 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_worker_custody.py` | 1 | 68 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_worker_guard.py` | 1 | 114 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_worker_recovery.py` | 1 | 66 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_ledger_creation.py` | 1 | 140 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_ledger_public_error.py` | 1 | 33 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_ledger_reads.py` | 1 | 152 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_ledger_recovery.py` | 1 | 154 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_ledger_rows.py` | 1 | 203 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_ledger_schema.py` | 1 | 279 |
| `${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/studio/platform/jobs_ledger_supervisor.py` | 1 | 108 |
| `*/src/sc_neurocore/studio/platform/jobs_sn*.py` | 1 | 74 |
| `*/federation/*` | 5 | 1,120 |

<!-- coverage-scope:end -->

- Excluded lines: `pragma: no cover`, `if __name__`, `raise NotImplementedError`,
  conditional imports (`HAS_MPI`, `HAS_CUPY`, `HAS_NUMBA`)

## Installed codec catalogue

The wheel test job runs the catalogue consumer from outside the checkout in
isolated Python mode. It checks the base distribution by itself and alongside
the matching engine wheel. The receipt binds each imported public codec and
the compiled extension to bytes in the installed wheel. It exercises all 18
catalogue variants through 28 workloads and requires exact packet equality
and cross-decoding for each available Python and Rust pair.

The same consumer accepts a kernel-only engine with `--profile legacy` for
compatibility checks. This profile exercises the remaining Python or mixed
paths and checks that an explicit Rust request fails when the full container
is unavailable. See the [reproduction commands](benchmarks/README.md#installed-codec-catalogue).

The wheel test job also launches the installed `sc-neurocore codec` console
script and exercises the file commands against the base and native wheels.
The tests cross-read encoded variants, reject invalid metadata and truncated
inputs, and check that a failed decode preserves the previous output.

## Recorded spike-event stream

The installed Python and Rust codecs must produce identical packets and
cross-decode events, sample offsets and band-power values on the original
mono challenge recordings and simultaneous multichannel EEG. The API tests
cover partial bins, original ADC and layout refusal, malformed packet state
and restart. Resetting both endpoints starts a separate stream at sample zero.

The [benchmark reproduction steps](benchmarks/README.md#recorded-spike-event-and-band-power-streams)
use the same packet sizes and recorded samples for both backends.

## Kuramoto Coupling Correctness

The UPDE solver implements `dθ_n/dt = ω_n + Σ_m K_nm sin(θ_m − θ_n)` with
phase-difference coupling. Tests verify:

- Two identical oscillators with K > 0 converge to phase lock
- N oscillators reach order parameter R → 1 for strong coupling
- Coupling term is zero when all phases are equal

## Holonomic Layer Adapters (L1–L16)

Each adapter in `src/sc_neurocore/adapters/holonomic/` has a corresponding
test file. Adapters implement the `HolonomicAdapter` protocol with:

- `adapt()` — transform state through the layer
- `inverse()` — reverse transform (where applicable)
- Round-trip property: `inverse(adapt(x)) ≈ x` within tolerance

## HDL Verification

Verilog modules in `hdl/` are verified via:

- Formal assertions (SystemVerilog `assert property`)
- Testbenches in `tb/` with golden-vector comparison
- Co-simulation parity checks against Python reference


## Typed scalar native IR

Local Linux qualification exercises the default-feature Rust graph API, normal
release-wheel Python calls, persisted text, direct RTL and pinned CIRCT 1.152.0.
The focused native regression cohort has 69 passing tests. The installed graph
and tool cohort has 113 passing tests, and the retained CPU codec cohort has 67.
The numerical CIRCT corpus contains 94 circuits and 9,095 exact observations.
Direct RTL and CIRCT are each compared with independent encoded-integer references.
Signed/unsigned widths through 128 bits, division by zero, signed minimum,
oversized shifts, rounding ties, casts and saturation bounds are included.
Unused malformed declarations, bounded vector nesting and parser ID exhaustion
are refused before hardware dimensions or wrapped identifiers can be emitted.
Six seeded arithmetic/type/admission faults are caught by public numerical or refusal
gates. Source-leaf instrumentation is separate from default-crate execution;
LLVM branch counts of zero are not branch coverage evidence.

The public API and dedicated tests are documented in [the native IR contract](docs/api/sc-ir.md).
These results cover scalar graph circuits. Equation/state/integrator lowering,
full compiler acceptance and physical board measurements have separate evidence.

## Function-call numeric contracts

The [per-call contract](docs/guides/function_call_domains.md) reports conservative
encoded argument hulls and separate numerical measurements. Tests execute twenty
expressions over every signed input pair at six and eight bits through generated
C with undefined-behaviour checks and Rust with overflow checks. Critical
32-bit Q3.29 operands exercise wide products and narrowing. Clocked RTL checks
banker rounding over 4,096 input pairs, including exact singleton bounds.

Mathematical-domain exclusions and empty domains are explicit. Numerical tests
compare real unit outputs with the model's functions or independent Decimal power
references and reject corrupted bounds. The three numeric-analysis modules have
complete measured statement and branch coverage. The source-bound benchmark
separates a fresh interpreter's first collector invocation from cached calls,
records runtime dependencies and loaded-host context, and checks complete
contract equality outside timing.

These checks establish bounded regression evidence. Conservative hulls do not
prove state reachability, operand correlations or model-level error propagation;
analysis timings do not establish hardware throughput or board behaviour.
