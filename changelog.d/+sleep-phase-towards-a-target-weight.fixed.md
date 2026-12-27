<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SleepConsolidation` draws every weight towards a target size, as the paper it names does (Massey et al. 2026,
equation 4). Before, it had no target and made every weight smaller, the small ones too. `target_weight` is new
(0.2, as in the paper). `decay_exponent` is now the exponent of the paper, from 0 (all weights take the target size) to
1 (no change), with the default 0.9; `duration_fraction` sets only how often the network sleeps.
