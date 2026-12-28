<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`gs_degeneracy` of `SampleAggregator.aggregate()` and `degeneracy` of `EnergyLandscape.analyze()` count the different
states at the lowest energy. They counted the readings, so one ground state that a solver found a hundred times was
reported as a hundred. `success_probability` still counts readings.
