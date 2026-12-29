<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore_engine.py_lgssm_kalman_filter` raises a `ValueError` that names the argument when a flat matrix or the
initial mean does not hold as many values as the given sizes ask for, and when the model has no observation or no
state. Before, the engine panicked, and the caller got a `PanicException`, which `except Exception` does not catch.
