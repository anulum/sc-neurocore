<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio job worker waits up to 15 s for its parent's registration grant, the job ledger's 10 s lock wait
plus 5 s, instead of 3 s. A registration that waited behind another ledger writer and then committed no longer
fails the job with "Worker registration timed out."; a refusing or closed parent still ends the wait at
once. The storage worker grant uses the same wait. `jobs_ledger_connections.py`,
`jobs_worker_registration.py` and `storage_worker_grant.py` leave the coverage omissions and are measured by
the package gate.
