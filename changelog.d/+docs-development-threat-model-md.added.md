<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`docs/development/threat_model.md` is the project's threat model: the assets, the attackers, the five trust
boundaries (untrusted files, Studio's HTTP and WebSocket server, native code, generated hardware, the supply
chain and releases) with the STRIDE threats and the control that stands against each, the risks that remain
and what is out of scope. `SECURITY.md` and the documentation navigation link it, and
`tests/test_tools/test_threat_model.py` holds every control it cites to a tracked file.
