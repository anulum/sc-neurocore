<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.graphs.StochasticGraphLayer` takes numbers of any type for the features and the adjacency
matrix. It raised an error of NumPy when both were whole numbers. Features of another shape are refused by
name. Its page and its description say now that it computes with floating-point numbers, and that the class of
the engine passes messages as bitstreams.
