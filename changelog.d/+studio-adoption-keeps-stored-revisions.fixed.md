<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio: opening a project no longer replaces a stored revision with the project's file from before
revisions. It happened when the record of the current revision (`head.json`) was lost and the old
file still lay beside the project: every read, and even a refused save, then wrote the old file
over revision 1. The old file is now taken over only when nothing else is stored under that name.
Otherwise nothing is written, the project is listed without a current revision, and opening or
saving it is refused with HTTP 409 `workspace_recovery_needed`, which names the stored revisions.
Each of them can be opened by its number and copied to a new project.
