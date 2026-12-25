<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every Studio route that waits for a job answers a failed one with its public reason and its id. The `detail` of the
HTTP 500 answer was the string `studio_job_failed`; it is an object now, with that code as `error`, the reason as
`message` and the `job_id`, as a failed weight restore already had it. This concerns the compile, synthesis,
co-simulation, evidence and quarantine routes. The answers of a job that is still running (503) or that ran out of
time (504) stay as they were.
