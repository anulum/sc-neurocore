<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hosted step that holds candidate jobs and storage custody at exact coverage runs two more test files,
`tests/test_studio_project_dataset_export.py` and `tests/test_studio_event_recording_bridge.py`. The signed
recording and dataset export work added branches to three files of that step which its own selection did
not execute, so the step reported 99 %.
