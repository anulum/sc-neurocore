<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The monthly Audit Cadence failed on 2026-12-01, 2026-12-07 and 2026-12-08: since 2026-11-06 the Julia-lane
parity modules skip at collection unless `SC_NEUROCORE_REQUIRE_JULIA=1` is set, and the audit job set
neither it nor the Julia runtime the CI test job installs, so twelve modules were uncollected. The job now
installs Julia 1.11.9 and requires Julia as `ci.yml` does, `tools/test_inventory_audit.py` names each
uncollected module in the job log, and the evidence is uploaded also when the audit fails.
