<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The identity substrate uses all six of its projections. `IdentitySubstrate.step` computed the inhibitory and the
memory feedback and dropped both, and it never propagated E->E and I->I. It now runs its `Network` for one timestep, so
each projection delivers the spikes of one step in the next. Runs with the same seed therefore give other spikes than
before. More currents than cortical neurons are refused, and so is another `dt` once the substrate has run.

A restored checkpoint continues exactly as the saved substrate. Before, the file held no gating and recovery
variables, and loading set the memory neurons to 0. Files of earlier versions load with a warning, with their neurons
at rest.

`Network` gains `elapsed_steps`, `clock_dt`, `last_spikes` and `continue_from`, and `TimedArray` takes a current for
each neuron.
