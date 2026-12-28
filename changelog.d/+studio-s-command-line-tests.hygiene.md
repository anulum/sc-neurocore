<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's command-line tests no longer replace `sys.argv` or `sys.stdin`: the bootstrap, preflight, browser-user
and backup plan commands take their arguments through `main`'s own argument vector, and the browser user is added
by the command run as its own process, reading the password from a real standard-input pipe.
