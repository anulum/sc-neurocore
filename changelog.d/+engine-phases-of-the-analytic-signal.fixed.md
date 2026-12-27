<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`py_phase_locking_value` and `py_spike_phase_histogram` of the Rust engine read the phase of the local field potential
from its analytic signal, as the Python functions do. They took the sign of the signal, so a phase was 0 or half a
turn: spikes at 18 and at 72 degrees had the phase-locking value 1 and not 0.89. A constant signal has no phase and is
refused.
