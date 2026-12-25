<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A comment on a project revision can be sent again when its answer was lost. A connection that ended after the comment
was stored could not be told from one that ended before, so a retry stored the same words twice. `POST
/api/project/{name}/revisions/{revision}/comments` takes a `submission_key` of 16 to 64 letters, digits and hyphens:
the same request with the same key answers with the stored comment, and the key of another comment is refused with
HTTP 422. Requests without a key work as before.
