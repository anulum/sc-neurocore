<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Restoring a deleted project whose name is in use is refused with a message of its own. It says that both projects are
kept and how to restore the deleted one. Before, the refusal spoke of an edit of "revision None", and an unreadable head
of the live project gave "Invalid input". The error code is now `workspace_name_taken` instead of `workspace_conflict`,
with HTTP 409 as before; `WorkspaceNameTaken` is a `WorkspaceConflict`.

A project that was saved before revisions existed and not opened since has its name as well. Before, a restore under
that name succeeded, and the older project no longer appeared in the Studio, although its file stayed on disk.
