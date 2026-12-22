<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

SC-NeuroCore and its engine support CPython 3.14 only: both packages require `>=3.14`, and 3.14 is the only
version classifier. CPython 3.15 is already released, but not every optional dependency ships wheels for it yet
(h5py, which the `nir` and `sonata` extras need); 3.15 follows in one step once they do.
- CI runs the complete instrumented suite once, on CPython 3.14.11 in eight shards, instead of on 3.11, 3.12,
  3.13 and 3.14. The coverage union carries the required check `test (3.14)`, and the aggregate jobs for the
  other versions are removed. Every other workflow, the development and deployment images (`python:3.14.11-slim`
  by digest; the GPU image takes CPython 3.14 from deadsnakes) and the toolchain manifest use 3.14.11.
- The wheel and release workflows build and test 3.14 wheels on Linux, macOS and Windows; the Windows 3.14 wheel
  test, excluded for a NumPy MinGW crash, runs again.
- The 39 lock files are compiled for 3.14 with their recorded commands; pins are kept, and only markers and
  dependencies for older versions drop out. The GPU image moves to CuPy 14.3.0, because 13.6.0 has no 3.14 wheel;
  its lock gains CuPy 14's CUDA Python dependencies `cuda-bindings`, `cuda-core`, `cuda-pathfinder` and
  `nvmath-python` (Apache-2.0) and drops `fastrlock`.
- The Studio desktop runtime bundles the portable CPython 3.14.11 build (python-build-standalone 20261211) and
  the published 3.14 wheels of its qualification set. The foreign-platform input is the published 4.1.0 engine
  wheel for CPython 3.14 on Windows.
- The default engine ABI reference is the hosted 3.14 capture. The engine's own interface is unchanged; CPython
  3.14 adds `__firstlineno__`, `__static_attributes__` and the dataclass `__replace__`, names properties, and
  describes the inherited `__init_subclass__` and `__subclasshook__`.
- The five Studio desktop runtime path lines in the omitted `bundle.py`, `archive.py` and
  `installation_registration.py` consume the owner's licences, which leave the inventory.
- The Lapicque replay profile admits CPython 3.14, and its refusal check uses CPython 3.15.3.
- The 21 notebooks that keep outputs are executed again on CPython 3.14.11 with the inline plot backend; all run
  through. Notebook 24 prints only the checkpoint's file name, not its temporary path. Six notebooks without
  outputs drop the Python version their metadata still named. Notebook 17's reservoir now emits no spikes and
  scores at chance; it does the same on CPython 3.12, so the cause predates this switch and is tracked
  separately.
- The version checks, `tomli` and `importlib.abc` fallbacks for older Pythons are removed from 17 modules,
  with their three coverage pragmas and the test that replaced the configuration validator's TOML loader. Sphinx
  links to the Python 3.14 documentation. Five modules keep their fallbacks, and their tests keep the old
  substitutes that reach them, for the modernisation series: the omitted `conversion/if_julia_configuration.py`,
  where the exclusion ratchet admits only deletions; `compiler/platforms/registry.py`,
  `neurons/schema_validator.py` and `neurons/universal_dsl.py`, whose digests five co-simulation receipts bind;
  and `tools/docstring_policy_scope.py`, whose change also runs the native Go and Rust documentation ratchets.
- The ruff target stays `py310` until a separate series applies the Python 3.14 rules, because every file those
  rules change must first meet the docstring policy. The test suite's own `tomli` fallbacks go with that series.
