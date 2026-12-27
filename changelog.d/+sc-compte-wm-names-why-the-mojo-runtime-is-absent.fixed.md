<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_compte_wm_backend_status`, `run_sc_compte_wm_network` and `SCCompteWMMojoNetwork` say whether the Mojo library of
the working-memory network is missing, cannot be loaded or was built from other sources, and name the command that
builds it. They said only that the runtime is unavailable. A library built from other sources ended the status, and with
it a run on any runtime, Python included, with an `AttributeError`.
