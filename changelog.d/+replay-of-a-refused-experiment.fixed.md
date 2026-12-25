<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`python -m sc_neurocore.studio.replay_pack` and the exported `replay.py` ended with a traceback and the exit code 1,
which means that a run did not reproduce, when the installed package refused the experiment of a pack itself. This
concerns packs of earlier releases whose equations are no longer accepted. They exit with 2 now and print the reason
as JSON with the new stage `run`; `replay_pack()` raises `ReplayRejected` for it.
