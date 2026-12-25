<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.studio.analysis.spike_triggered_average` answered with the average of one window although it asks for
two, and gave none for a run shorter than its window. It needs two whole windows now, and each side of the window is
at most a quarter of the run. The answer also states the requested and the used window, how many spikes were left out,
and the reason when there is no average. A `dt` or `window_ms` that is not finite and positive is refused.
