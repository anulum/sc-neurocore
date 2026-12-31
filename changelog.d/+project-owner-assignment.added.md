<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An administrator of a Studio server can see who owns each stored project and give a project to an account.
Projects from versions before 4.3.0 name no owner, so only administrators reached them after an upgrade, and
their authors did not. `GET /api/studio/projects/owners` lists the owners and
`POST /api/studio/projects/{name}/owner` records one. The revisions, comments and recordings stay as they are,
and the audit log receives each change.
