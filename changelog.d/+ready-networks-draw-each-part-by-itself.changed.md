<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The networks of `sc_neurocore.model_zoo` draw every random input and every connection with a seed of its own. Until
now all of them used seed 42, so the inputs of one network were the same train of spikes and connections between
populations of equal sizes joined the same pairs. Both pools of `decision_making_circuit` fired at the same steps and
could never decide, and the orientations of `visual_cortex_v1` did not differ. The number of spikes of a ready network
differs from the one in 4.3.0.
