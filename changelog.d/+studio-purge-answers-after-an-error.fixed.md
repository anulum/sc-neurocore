<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A disk error or a lost storage service during a purge of audit quarantine archives ended it with a bare server error,
although archives had already gone for good. The purge stops at such an error and answers now: `not_purged` names the
archive with the error under the reason `failed`, and each reviewed archive after it under `not_tried`. The answer
holds neither the text of the error nor a path of the host; the log has the error itself.

With the separate storage service, a refusal of one archive ended the purge in the same way. It is named under
`refused` now, as without the service, and the others go.

An archive whose record was gone, while something had exchanged its folder during the removal, was called retained. It
is named under `failed` too, and the list of pending purges shows it. `studio.storage.purge.v3` has a status for this;
upgrade the storage service and the API together.
