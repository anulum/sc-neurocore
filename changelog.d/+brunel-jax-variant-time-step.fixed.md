<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The JAX variant (V15) of `benchmarks/snn_comparison.py` counts the same spikes as the NumPy variant for the same seed.
It gives its layer the current that has the effect of a jump of the potential before the leak, as the time step now
applies to the input of `JaxSCDenseLayer` too. A JAX that is installed and does not load is no longer reported as
missing.
