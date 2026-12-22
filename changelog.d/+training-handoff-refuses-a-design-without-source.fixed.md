<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`write_stochastic_backprop_handoff_bundle` refuses a design that has no generated source: the `bernoulli` and `halton`
generators, the 32-bit register, and register seeds whose hardware streams depend on each other. It writes nothing
then. The export describes the 32-bit register with its own tap mask, and a negative trained correlation gives valid
Verilog.
