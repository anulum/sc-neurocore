<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A network of more than 64 neurons that draws random numbers gives every neuron its own stream. The address-event
circuit, which such a network receives when no interconnect is named, let all neurons of a population draw the same
numbers, so equal neurons spiked together. The folded circuit now refuses a network whose last stream does not fit in
32 bits, as the other two do; it let that neuron share the numbers of stream zero. The circuit builders refuse stated
module defaults that leave out a parameter of a population; the neuron ran with the module's value.
