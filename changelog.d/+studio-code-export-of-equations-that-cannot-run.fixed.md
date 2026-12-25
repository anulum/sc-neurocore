<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/codegen` writes no script for equations that cannot run. It exported a script and a digest for a text that
could not be read or for a name without a value, and the script failed for its user. The service now computes the
first step of the experiment before the export and answers HTTP 422 with the reason that a run gives.
