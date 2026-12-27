<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikeFIR` and `spike_convolve` answer from the first step on; they were silent for as many steps as they have
weights. `spike_power_spectrum` returns the one-sided power spectral density, whose height does not depend on the
length of the recording; it returned the squared sums. A train with one channel in a column keeps that shape. Filters,
spectra and scales refuse values without a meaning, such as a decay above 1 or a window of 0 steps.
