<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The spike-triggered average of the Studio follows the same rule as the Python function. Its window was cut to 200 steps
without a word: at a step of 0.01 ms it reached 2 ms to each side of a spike, and Python averaged over 10 ms. It
reaches 10 ms at any step now, or a quarter of a shorter run. The plot and its description name the window, the number
of spikes that were averaged and that of all spikes. Two spikes are enough, and a refusal says how many the run has.
