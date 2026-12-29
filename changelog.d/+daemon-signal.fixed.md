<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The quantum cognition daemon remembers a stop request even when SIGTERM or
Ctrl+C interrupts a log message. It finishes the current cycle and tries to
save the state before reporting the signal. When you call the daemon from
Python, it restores your signal handlers on exit.
