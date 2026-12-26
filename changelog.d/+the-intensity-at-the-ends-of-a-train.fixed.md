<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`conditional_intensity` divides by the time that its window covers. Near the ends of a train, and everywhere in a train
shorter than the window, it divided by the whole window and gave too low an intensity: a steady train of 30 ms had 60 %
of its rate at the default window of 50 ms. It also returned 50 values for the 30 steps; there is one for each now.
