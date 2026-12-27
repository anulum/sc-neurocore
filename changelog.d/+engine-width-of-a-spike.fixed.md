<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the Rust engine `py_waveform_halfwidth` measures between the crossings of half of the depth, on straight lines
between the samples, as the Python function does: a trough with the width of 3.5 samples had 2, and a second dip
after the spike made it longer. The width and the recovery slope take the first of equal peaks and not the last. A
waveform of one sample has no repolarisation slope; it was minus infinity. An empty waveform raises `ValueError`, and
a sample that is not a number no longer stops the engine with a panic.
