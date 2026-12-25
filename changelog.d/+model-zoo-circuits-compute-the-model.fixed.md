<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.model_zoo.model_zoo.VerilogGenerator` writes a circuit that computes the model. The former module
held registers and no dynamics, its spike output was constant 0, and no Verilog tool accepted it, because negative
values were written as `16'sd-16640`. The equations of the plugin are compiled now. In simulations with stepped
currents LIF (Q8.8), Izhikevich (Q10.20) and AdEx (Q12.28) spiked in the same clocks as `simulate()`, and
Hodgkin-Huxley (Q10.16) at most three clocks apart. The ports are those of every compiled neuron, `I_t`,
`spike_out` and `<state>_out`, instead of `i_current`, `o_spike` and `o_<state>`. The default format Q8.8 holds
only LIF; for the other models `generate` raises `ValueError` and names the integer bits they need: 10 for
Izhikevich and Hodgkin-Huxley, 12 for AdEx. The documented units of the two conductances of AdEx are
microsiemens, not nanosiemens; the values are unchanged.
