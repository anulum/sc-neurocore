<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`PySpikingControllerPool.start()` raises `RuntimeError` if another run owns the same pool.
A second start could clear a stop request or a verifier failure from the first run.
Separate pools can still run concurrently, and the same pool can start again after a run ends.
A stop requested after the run becomes active now counts even before the first step.
Calling `force_shutdown()` on an idle pool leaves the next run unaffected.
