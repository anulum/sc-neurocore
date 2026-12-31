<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio server with accounts copies the projects that name no owner before its first start changes anything.
The copy lies in `.before-project-owners` of the project folder with the digests of its files. A version before
4.3.0 checks no owners and must not be started on the folder of a newer one; it is started on this copy.
`docs/studio/workspaces.md` describes the upgrade and the way back.
