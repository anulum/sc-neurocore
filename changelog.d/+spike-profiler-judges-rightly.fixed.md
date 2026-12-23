<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikeProfiler` judges a batch like its samples: it added the spikes of a batch up, so 32 samples with a rate of 0.05
were reported as saturated. `dead_threshold` and `saturated_threshold` have an effect. Voltages that were not recorded
are no longer called collapsed. `gradient_vanishing` means that little gradient reaches the first layer; it was
reported in the opposite case only. Tutorial 53 is written again and runs.
