<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/studio/training/weight-restore` answers a failed restore job with an object: the code
`studio_job_failed`, the public reason of the job and its id. It used to answer the bare code. The
reason names stored weights that cannot be loaded, a worker that ended without a result, or a
cancelled job. An attach whose stored weights cannot be loaded gives the same reason as the error
of its job.
