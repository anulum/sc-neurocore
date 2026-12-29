<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The **Replay pack** and **Notebook** buttons of Studio save the file that the service made, byte for byte. Before, the page
wrote the document again, and JavaScript writes `-0.0` as `0`: a pack with a state at negative zero no longer fitted its own
digest, and `python -m sc_neurocore.studio.replay_pack` refused it.
