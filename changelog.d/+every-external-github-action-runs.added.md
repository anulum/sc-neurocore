<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every external GitHub Action runs at one commit across all workflows and local actions: the docs
workflow's `actions/setup-node` moves from 7.1.0 to the 7.2.0 commit the six other uses pin, and
`tests/test_tools/test_workflow_action_pins.py` refuses an action pinned to two commits or to anything but a
full commit name, so a per-file update cannot leave a workflow behind.
