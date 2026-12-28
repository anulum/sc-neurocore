<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`BrunelWangNeuron` no longer takes each synaptic current for a thousand times its size. Its conductances are in
nS and its voltages in mV, so a current is in pA, but up to 4.3.0 it was divided by a capacitance in nF as if it
were in nA. Every form of the model is repaired: Python, the engine, Go, Julia, Mojo, the equation schema and the
fixed-point circuit. Voltages, spike times and rates of this model from 4.3.0 change whenever a gate is above zero.
A gate is the sum over all synapses of one kind: the 800 external synapses of the paper at 3 Hz give 4.8, and
that input now holds the cell at -50.02 mV, just below its threshold. A model that was tuned to 4.3.0 with small
gates keeps its results when each gate is multiplied by 1000. In Studio the general starting drive of 10 ended
this model with an error; now the cell fires. Studio and the hardware path refuse the model at Q8.8, whose range
of 128 cannot hold the factor of 1000 between nS·mV and nF·mV/ms; Q16.16 holds it.
