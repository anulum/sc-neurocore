<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`HierarchicalPartitioner` holds each neuron in one part also when neurons feed themselves. An edge of a neuron to itself
could put the neuron twice into its part, and the refinement and `repartition_incremental` counted the edge as one that
a move would cut, so that the neuron stayed away from its neighbours. The parts are now the same with and without such
edges.
