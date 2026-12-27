<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`spike_trains_to_bitstreams` and `spike_trains_to_population_input` leave out spikes before 0 and after the duration;
they put them into the first and the last bin. `firing_rates_to_sc_probs` no longer counts them. A spike at a multiple
of the bin width stands in the bin that begins there, where rounding moved some of them one bin back: with bins of
0.1 ms the spike at 0.3 ms went into bin 2. A duration, a width or a largest rate that is not positive is refused.
