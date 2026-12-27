<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sigma_delta_encode` gives one spike for each threshold that the signal moves. It used to add up its own error: a jump
of five thresholds gave 17 spikes. `threshold * np.cumsum(spikes, axis=0)` of the signed spikes now follows the
signal.

`delta_encode` and `sigma_delta_encode` have a new option `signed`. With it a fall gives -1 instead of 1.

`EncodingOptimizer.recommend` reads each code the way it was written: `info_preserved` was 0 for latency, phase and rank
order although their values can be read back. It now encodes values from the whole of the data, not only from the first
row, and it no longer makes NumPy warn of a division by zero. Scores and order change accordingly.
