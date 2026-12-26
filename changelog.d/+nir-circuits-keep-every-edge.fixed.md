<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A NIR graph that becomes a circuit keeps every one of its edges. The conversion followed one path from each weight and
dropped the rest without a word: a second weight into the same population, a skip connection past a layer, a
population linked to the next one without weights, the direct input beside a feedback loop, the first of two weights
in a row, the second input of a weight, the links of a nested graph in the middle of a network, and weights behind the
last population. Some feedback loops and every scale with two inputs were refused although a circuit can compute them.

`from_scnetwork()` now computes everything that lies between two populations into the weights, biases, delays and
thresholds of their connections, and a graph that no such circuit computes is refused with the name of the node. A
graph that was converted completely before keeps its connections.
