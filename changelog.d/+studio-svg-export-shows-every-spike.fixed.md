<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A figure from `POST /api/export/svg` and `traces_to_svg` held the first 200 spikes of a run and left out the others
without a word: a run with 3333 spikes seemed to fall silent after 60 of its 1000 ms. It shows every spike now, one
mark for those of one pixel column, and states their number. The labels of the state axis have as many decimals as
they need to differ, where a trace in volts had the same label several times. A constant state is drawn in the middle
of the figure and no longer on its lower edge, and states near the largest finite numbers no longer put `nan` into the
file.
