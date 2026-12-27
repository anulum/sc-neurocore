<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio stopped Yosys after a fixed 60 seconds and nextpnr after a fixed 120, whatever the
host and however long the job was allowed to run. On a slower machine that was too short for
the design of the Studio's own default equation on an iCE40, and nothing could raise it. The
tools of one request now share nine tenths of the job's time limit,
`SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS`, so a design that takes too long is answered before
its job ends. When a tool reaches a limit, the error says which one and which setting raises
it; before, a tool that had used up its processor time ended with the last lines of its log
and no reason. Python callers set the limit with `wall_seconds` of `EdaProcessLimits`, and an
evidence packet's synthesis keeps the limit given for its place and route.
