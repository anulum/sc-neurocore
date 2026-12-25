<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The history of a project that does not exist is answered with HTTP 404 for every account. An administrator and the
local user got HTTP 200 with an empty list, so a deleted or mistyped project looked like one without revisions.
`project_revisions` raises `KeyError` for such a name, as it already did for an account without access.
