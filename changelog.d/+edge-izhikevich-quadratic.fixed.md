<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`edge.IzhikevichNeuron` fires only when its current asks for it. Its quadratic term was 100 times too large, so every
preset fired without input and even under an inhibiting current: 89 spikes instead of none in 200 ms for
`regular_spiking`. The neuron follows the published equation now, in steps of 1/256 ms: for constant currents of 5, 10
and 20 it gives as many spikes in 300 ms as the same steps in double precision, each within 0.5 ms. Compute again what
you did with this class.

`tinysc_riscv::neuron::IzhikevichNeuron` takes the same steps on the device, number for number. It had a quadratic term
three times too large, a step for `u` that was 16 times longer than the one for `v`, and 2 instead of 8 for `d` of
regular spiking. Its fields are Q16.16 numbers of type `i32` now, no longer Q8.8 of type `i16`, one tick is 1/256 ms
instead of about 1/16 ms, and `tick_current` takes a current in Q16.16. A count above 32,767 in `tick` no longer wraps
to a negative current.
