<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`py_noise_correlation` and `py_joint_psth` of the Rust engine take the trials of each neuron, an array of trials by
steps, and subtract the mean over the trials. The first subtracted the mean over the neurons, so any two neurons had
the correlation -1; the second multiplied the counts of two single trains. `py_signal_correlation` takes the same
arrays or single trains. Fewer than two trials are refused where a function needs them.
