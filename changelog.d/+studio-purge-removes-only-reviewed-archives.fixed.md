<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A purge of audit quarantine archives could remove an archive that the reviewed plan showed as retained: the route made
the plan anew, and an archive written since the review pushed an older one out of the newest. The request takes
`reviewed_job_ids` now, the job ids of the reviewed candidates, and removes no other archive. Without them it works as
before.

One archive that the job service refused to remove, or that another purge had removed a moment earlier, ended the purge
halfway with a bare server error. The others go now, and the answer names each remaining one under `not_purged` with
its reason.
