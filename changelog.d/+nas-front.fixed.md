<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`nas.nas` follows the paper of NSGA-II. A network over the LUT budget no longer stands in the front: with 784 inputs
on an iCE40 the search returned 50 networks, and each needed five times the LUTs of the chip. Its accuracy is what the
accuracy function returned and is not divided by the overuse. Every network is evaluated once, where the search
evaluated copies again and counted them, and the front holds each pair of accuracy and energy once. Parents are
compared by the crowding distance too. A change can now add or remove a hidden layer, so the number of layers is
searched as well. `SearchSpace` refuses an empty choice and an impossible number of layers, `crossover` refuses
parents of different depth, and `space_size` counts exactly.
