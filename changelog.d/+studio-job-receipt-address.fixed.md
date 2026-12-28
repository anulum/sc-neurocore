<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio now follows the status link for an analysis job even when the address starts with `api/` without a leading
slash. If the address is empty or ends at the API root, the client explains that the job receipt has no status address.
The client also identifies the source archive and the number of files produced by an audit restore.
