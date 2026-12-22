<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hosted balanced-network coverage step measures its engine-free and legacy-engine runs again. The root
`conftest.py` puts `bridge/` ahead of the import path and the job's native engine build sits there, so pytest in
the interpreter without the engine, and in the one given the legacy 4.1.0 wheel, loaded the checkout's engine
anyway and the Python-only run never reached its fallback. Both runs now collect without the conftest. The
scientific replay coverage step names two documentation route tests by their current names (it found no tests)
and runs the sweep span refusal tests, the only ones that reach that refusal in `api/schemas.py`. The Python-only
wheel clock step's pin of `model_run_contract.py` follows the guard against unreadable descriptors, with its
measured 377 statements and 134 branches.
