<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`POST /api/cohorts/replay` computed the whole sweep again before it looked at the exported `result_sha256`. Without one
the work ended in a refusal that named no field, and a value that is no digest was answered with `reproduced: false`. A
missing or malformed digest is now refused before the sweep, as the replay of a fit does.
