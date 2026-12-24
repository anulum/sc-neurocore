<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`RewardModulatedLearner` and `HomeostaticPlasticity` change the weights of a running network. They
had read spikes from the membrane voltage, which is reset after one, and never did anything.
`HomeostaticPlasticity.attach(network, population)` names what to scale; `scale` takes the spikes
and the projections of a single step. `update(population)` never scaled a network and is deprecated;
for a population of your own that names its projections, it keeps the rule of 4.3.0.
