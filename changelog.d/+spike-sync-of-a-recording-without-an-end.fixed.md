<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

With the native helper `spike_stats_core`, `spike_sync` answers a recording without a start or an end as Python does.
The helper gave NaN for it, although the pairs of spikes do not depend on where the recording ends.
