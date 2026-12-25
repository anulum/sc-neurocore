<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A characterisation says which parameters it did not vary. The sensitivity stops after the first 15 parameters of a
request, and 16 of the 185 catalogue models have more; until now neither `/api/characterize` nor the progress stream
said that others were left out, and the result called its domain complete. `sensitivity_untried` names them now, and
the domain is `partial` while there are any.
