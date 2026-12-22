<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio workspace that names no owner, saved before owner ACLs or by the
local single-user profile, now belongs to no principal: only an
administrator reaches it or restores it from the trash. Its recorded owner
`local` used to match a principal of that name, so an account called
`local` could read and change every such workspace. Identity creation, the
first-deployment admin bootstrap and the development principal header now
refuse `local` in any letter case.
