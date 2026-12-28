<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The limits after which a test gives up follow the load of the host that runs it, so a busy machine is less likely to
turn a correct test red. `tools/time_limit_ratchet.py` refuses a fixed limit in a new or changed line of a test, in
Python and in the page's TypeScript, and CI runs it on every push.
