<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's in-process job runner, `platform/jobs_manager_thread.py`, leaves the coverage omit list and is
measured by the full-suite gate: the tests that drive it already execute every statement and branch (105 and 26).
Its broad failure handler keeps its reason as a plain comment instead of a `noqa` for a lint rule the
repository does not enable.
