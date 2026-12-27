<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCIzhikevichNeuron.step` refuses a step after which the potential or the recovery variable is not finite. It raises a
`FloatingPointError` and keeps the state from before the step. The neuron went on with NaN or infinity, or counted an
infinite potential as an ordinary spike and set it back. Where Python raised an `OverflowError` within the second
half-step of the default integrator, the neuron was left with the state of the first one. Steps with a finite state are
unchanged.
