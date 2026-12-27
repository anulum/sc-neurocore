<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Five variants of the Brunel network in `benchmarks/snn_comparison.py` ran another network than Brian2 beside them. The
two for the hardware neuron (V3, V11) rested for two steps after a spike and cut the jump of 0.1 mV to 25/256 mV. The
two with bitstream synapses (V4, V14) multiplied each spike by a random number, so half of the input was missing. The
one for JAX (V15) had the leak of a step of 1 ms and stayed silent. All but V3 now fire at the rate of the version in
floating point, within 5 %; V3 fires about 17 % more often because its leak of 1.28/256 has to be 1/256. The benchmark
page says which numbers of March 2026 these faults and another input had made, and no longer explains them by
bitstreams and rounding. The documentation of `FixedPointLIFNeuron` now says that it rests for two steps unless told
otherwise, while the Verilog module `sc_lif_neuron` rests for none.
