<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`brunel_balanced_network` now uses its parameter `eta`. Before, the external input was fixed and gave every neuron a
strong pulse in every step, so that nearly all neurons fired in every step whatever `g` and `eta` were. The input now
consists of 1,000 random sources with the weight of an excitatory connection, whose rate is `eta` times the threshold
rate; reset and rest after a spike follow Brunel (2000). The counts of spikes change: 449 instead of 7,676 in the
example of tutorial 35.

`PoissonInput` has a new parameter `sources`, the number of independent sources for each neuron. A rate above one
spike per source and step now raises `ValueError`; before, the missing spikes went unnoticed. So does a negative or
unlimited rate.
