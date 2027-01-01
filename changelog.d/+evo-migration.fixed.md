<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`IslandModel.migrate` sends the fittest organism of an island. It sent the first one of the list. `Island.best_fitness` is
computed from the population; it was a field that nothing set, and the constructor no longer takes it.
