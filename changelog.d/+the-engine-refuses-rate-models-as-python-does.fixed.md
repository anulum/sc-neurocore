<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The engine refuses three rate models where Python does. `py_benda_herz_simulate` and
`py_sc_stochastic_rate_adaptation_simulate` raise the `ValueError` they already had for a lost state also when the
adaptation falls below zero at a stage within a Runge-Kutta step. The stochastic model with a time constant of 1 ms and a
step of 10 ms gave an adaptation of 2910 after one step from 10. The probability of a tiny hazard is no longer rounded to
zero. A Benda-Herz neuron at rest whose drive lies a few millionths above the rheobase is refused as well, because the
Python model counts such a step among those.

`py_sc_triangular_mckean_simulate` raises a `FloatingPointError` when the state leaves the finite numbers and a
`ValueError` for a parameter, state or current out of the contract. It returned the old potential for every sample, as if
the neuron were at rest, and for a time step of zero a flat trace.
`SCTriangularMcKeanNeuron::try_step` and `try_simulate` are the checked calls of the Rust crate; `step` and `simulate` are
unchanged.
