<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A circuit compiled from a NIR graph now computes the steps of the simulation. Each connection between two populations
took a clock that the graph does not have, so paths of different length met in different steps and every loop came
back later. Shorter paths now wait for the longest, all populations show the same step on `spike_bus`, and the folded
circuit has no latency at all. The spikes of an existing design can therefore come in other steps than before.
