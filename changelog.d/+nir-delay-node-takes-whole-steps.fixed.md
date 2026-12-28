<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCDelayNode` refuses a delay that is negative or no whole number of steps, with a `NirRefusal` that names the node.
A node built with a delay of 1.7 steps held its input back for one step, in the simulation and in the circuit, and a
negative delay passed the input on at once. `from_nir` still rounds the times of a NIR file to whole steps.
