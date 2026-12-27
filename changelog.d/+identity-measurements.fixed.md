<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`IdentitySubstrate.health_check` and `DirectorController.monitor` measure the rate, the CV and the Fano factor of each
cortical neuron and average them. They took a step in which any neuron fired as a spike, so a network of 60 neurons at
16 Hz was reported with 642 Hz and got more inhibition. `connectivity_too_dense` is found when nearly all pairs of
neurons are connected; before, every new network had it. The health is `None` before anything is measured, and the
noise that the Director adds to weights can be repeated.
