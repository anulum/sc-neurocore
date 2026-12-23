<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FPGAMismatchModel.quantize` ends at the limits of the number format. A Q8.8 number holds -128 to 127.996, but a weight
of 200 stayed 200, so a network with weights too large for the hardware passed the test. The texts now say which
hardware varies: a digital circuit only rounds, random differences belong to analogue and mixed-signal chips. Tutorial
48 trains, rounds and disturbs a small network on the page and prints the accuracy it measures.
