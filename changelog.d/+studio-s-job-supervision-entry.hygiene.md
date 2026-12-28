<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's job-supervision entry and ledger writes, `platform/jobs_manager_supervision.py` and
`platform/jobs_ledger_writes.py`, leave the coverage omit list and are measured by the full-suite gate: the
tests that drive them already execute every statement and branch the gate counts. The ledger reads a stored
status through a typed table of the status names instead of a `type: ignore`, and the supervision entry keeps
its reason as a plain comment instead of a `noqa` for a lint rule the repository does not enable.
