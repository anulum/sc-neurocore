<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`instantaneous_rate` with the exponential kernel starts at the spike. It was shifted by half of the kernel, so the rate
began to rise 24 ms before a spike at the default width, although a causal kernel depends on past spikes only. Results
with this kernel change; the Gaussian and the rectangular one are as before.

`instantaneous_rate` and `population_rate` return one value for each step also when the train is shorter than the kernel.
They returned more values, and `instantaneous_rate_plot` ended in an error for such a run.
