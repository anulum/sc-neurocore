<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The daemon of the HIL debugger starts an installed `hil_debugger` binary as it is; it tried to build one in the scripts
folder and gave `False`. On a host without Go `start()` gives `False` with a message and no longer raises
`FileNotFoundError`. A port that already has a server is refused; the daemon used to take the other server for its own.
The daemon reads the output of its server for as long as it runs. `HILServerDaemon` takes a `ready_timeout`, 30 seconds
by default.
