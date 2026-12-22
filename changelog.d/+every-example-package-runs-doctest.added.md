<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every `>>>` example in the package runs as a doctest. `tools/run_doctests.py` finds each tracked package module
with an example and runs them with `pytest --doctest-modules`, and refuses a `+SKIP` that does not name the
optional framework it waits for (only the JAX layer's example does). The `doctests` job of `ci.yml` runs it
and the build gate requires it. Nine examples that failed are corrected: NumPy 2 scalar results are wrapped
in `bool`, loops no longer echo return values, the Arcane Zenith example states its output, and the NIR
bridge and spike tracer examples build a real network instead of naming undefined ones. The three of those
modules the docstring policy did not yet cover (`arcane_zenith`, `synapses/r_stdp`, `synapses/sc_synapse`)
join it with complete NumPy docstrings.
The NIR bridge package file leaves the coverage omit list, so its corrected example is measured: the
`*/nir_bridge/*` rule becomes `*/src/sc_neurocore/nir_bridge/[efghinpqs]*.py`, and
`tests/test_nir_bridge_package_paths.py` reaches every line and branch of `nir_bridge/__init__.py` with and
without the optional NIR library. The empty `accel/julia/nir_bridge/__init__.py` the old rule also matched is
measured too.
