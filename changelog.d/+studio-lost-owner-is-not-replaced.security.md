<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio: an account can no longer take over a project whose `head.json` is lost. The file records the
owner. Without it, an account that saved a new project of the same name became the owner of the
revisions, comments and datasets still stored there and could read them, while the former owner was
refused. Such a save is now refused with HTTP 403, also for the former owner and for an account whose
first save was interrupted between the revision and `head.json`. To return the work, an administrator
exports the revision and deletes the project, and the account imports the document. An installation
with a single local user is not affected.
