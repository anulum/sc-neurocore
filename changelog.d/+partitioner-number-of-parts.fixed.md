<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`HierarchicalPartitioner.partition` returns as many parts as were requested. Of a graph with more vertices than
`coarsen_threshold` it returned one part too few, or an empty one, when almost as many parts as vertices were
requested, for example 97 instead of 98 parts of 100 vertices.
