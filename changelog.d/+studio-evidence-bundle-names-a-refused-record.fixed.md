<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/studio/evidence/bundle` answered a record that it could not accept with HTTP 500 and the code
`studio_job_failed`, after a job had been started for it. It now answers HTTP 422 before a job starts, with
`evidence_record_refused`, the reason, the field of the request and the position of the record. The same holds for
records that contradict each other. If the stored evidence of a selected job is damaged, the error of the export job
says so instead of "Studio job failed."
