<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The NIR bridge no longer runs or compiles a network with numbers that mean nothing. `ConnectionSpec` refuses a delay
that is no whole number of steps, where 1.7 became 1 without a word, and takes a NumPy number, which failed.
`from_nir` names the node whose parameter is not a number, whose time constant is zero or negative, or whose delay is
negative, infinite or too long to count. It also names an infinite weight, resistance, leak or reset value, which
becomes no number as soon as it meets a zero. Before, a neuron with such a value stayed silent for ever, and an endless
delay passed its input on at once. `compile_network_to_fpga` names the connection or parameter that holds an infinite
value or no number. Both refuse complex numbers and texts, of which the circuit held the real part or the number read.
