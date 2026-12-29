<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/project/import` answers a document that is no Studio project like every other project that cannot be opened:
HTTP 422 with `workspace_unreadable` and the reason. It answered with a sentence of its own that held the text of the
exception. `import_project` raises `WorkspaceSchemaError` for such a document and no longer returns a dictionary with
`error`, as `load_project` and `export_project` already do.
