<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio no longer keeps an identity change it could not audit: when recording the outcome of creating a browser
user, changing a service account or browser user, or rotating a password fails after the change was written, the
identity store is put back as it was and the authenticator reloaded from it before the request answers 503
`audit_append_failed`. Before, the change stayed in force (a rotated password replaced the old one, a created user
could sign in) while the caller was told it had failed, and the audit held no record of it. The identity routes
are now measured by the full-suite coverage gate.
