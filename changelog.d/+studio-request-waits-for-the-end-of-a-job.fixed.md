<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio request that waits for a job now waits long enough for the job's own end. It went on for one second beyond the
job's limit, while stopping the worker may take seven and recording the end waits for other writers of the ledger; on a
loaded host a job that had run out of time was answered with `503 studio_job_wait_exceeded` in place of its timeout.
The time is 27 seconds and can be set with `SC_NEUROCORE_STUDIO_JOB_END_SECONDS`; an answer still comes as soon as the
job has ended. This holds for reading NIR files, compiling, synthesis, evidence bundles, quarantine archives and the
restoring of training weights.
