<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`compile_for_chip` shares the cores of a chip between layers. It gave every layer cores of its own, so a chip with one
core refused every network of two layers. It also names what it never checked: more inputs of a neuron than the chip
allows, more weights than a core stores, delays (`max_delays`), learning rules (`learning_rules`) and weight matrices
of the wrong shape. Weights of zero are no connections. The descriptions follow the makers of the chips: a Loihi 2
core holds 8192 neurons instead of 128, a Speck has nine cores with 8-bit weights instead of one with 4 bits, an Akida
holds 1.2 million neurons instead of 20,480, and Xylo has no delays.
