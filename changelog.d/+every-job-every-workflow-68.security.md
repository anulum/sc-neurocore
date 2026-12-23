<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every job of every workflow (68 jobs in 27 workflows) starts with StepSecurity Harden-Runner v2.24.1, pinned
by commit, in egress audit mode: each job's outbound network calls are recorded, so an unexpected destination
of a build or test step is visible. `tests/test_tools/test_workflow_harden_runner.py` keeps it the first step
of every job; a later change narrows each job to the destinations its audit shows.
