<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Six more Studio files leave the coverage omit list and are measured by the full-suite gate: `api/audit.py`,
`api/schemas.py`, `compile_traceability.py`, `hardware_path.py`, `platform/jobs_manager_access.py` and `synthesis.py`.
Each had gained lines while it was omitted. New tests reach the refusals of the synthesis module that a healthy
host never produces: malformed sources and evidence fields, tools lost after they were resolved, a router that
times out or reports success without a routed design, and netlists that grow or cannot be inspected. The omit
globs that hid these files are narrowed to the files they already excluded. Two imports used only for type
checking are removed instead of being excluded from coverage.
