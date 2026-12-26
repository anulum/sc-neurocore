<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`resolve_experiment` and `build_replay_pack` refuse a field that the run would not use and name it. They used to drop
it: a request with `"method": "rk4"`, `"detection": "crossing"` or a misspelt `"curent"` got the run, the digest and the
matching replay of the request without that field. The HTTP routes refused such a request already. A script that adds
fields of its own to a request has to keep them beside it.
