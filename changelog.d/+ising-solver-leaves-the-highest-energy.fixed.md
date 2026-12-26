<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.solvers.StochasticIsingGraph` could not leave alternating spins, because it flipped all spins
of a step at once: a chain of three equal couplings ended at the highest energy in 200 of 200 runs and at the
lowest in none. The spins take their turn now, in a random order, and at a constant temperature the
configurations follow the Boltzmann distribution. The method `solve` and the optional bias, which the
documentation already showed, exist now, and a `seed` fixes a run. A coupling matrix that is not symmetric
or has a diagonal, values that are not finite, a temperature that is not above zero, an annealing rate
outside (0, 1] and a negative number of steps are refused.
