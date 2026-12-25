<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A neuron plugin can state its dynamics as `NeuronEquations` (`sc_neurocore.model_zoo.neuron_equations`): equations,
threshold and reset in units that fit a fixed-point word, with the integer bits and the time step they need. The
new method `NeuronPlugin.equations` returns None by default, and `VerilogGenerator` refuses such a plugin by name.
`VerilogGenerator.generate` accepts `module_name` and the time step `dt` in seconds.
