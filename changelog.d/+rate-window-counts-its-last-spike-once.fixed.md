<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The generated monitor of a rate bound (`compile_network_rate_bound_sva`, `sc-neurocore formal verify-network`) counted a
spike in the last sample of a window a second time in the next window. It reported a violation for networks that keep
their bound, for example four spikes in eight samples for a network that spikes in every second one. The monitor now
finds the same first violation as `replay_rate_bound_counterexample`.
