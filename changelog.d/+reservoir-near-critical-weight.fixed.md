<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`AutoCriticalReservoir` sets the mean of its recurrent weights to 0.9 of the critical value `threshold / (leak *
n_neurons * connectivity)`. It drew weights around zero with half of this value as spread: with standard normal
inputs at most 0.3 % of 100 to 1,000 neurons fired in a step, and one spike more or less changed no other. With
inputs from 0 to 5, 200 and 400 neurons remember about twice as much of the past inputs as before.
`relative_weight=0` gives the former network, weight for weight. `w_critical` is twice the former number.
