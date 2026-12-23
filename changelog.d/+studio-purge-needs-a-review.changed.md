<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/studio/audit/quarantine/archive/purge` requires `reviewed_job_ids`, the job ids of the prune candidates that
were reviewed, and answers HTTP 422 without them. A removed archive cannot be brought back, so no request removes one
that it does not name. A script that keeps the newest archives reads the candidates from
`GET /api/studio/audit/quarantine/archive/retention` first.
