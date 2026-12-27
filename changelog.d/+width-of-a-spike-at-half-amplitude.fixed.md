<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `waveform_halfwidth` measures between the crossings of half of the depth, on straight lines
between the samples. It counted whole samples below half: a trough with the width of 3.5 samples had 2, and a second
dip after the spike made the width longer.
