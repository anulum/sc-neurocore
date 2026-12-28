<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's runtime settings, browser sessions and synthesis process tasks, `platform/settings.py`,
`platform/sessions.py` and `platform/synthesis_process.py`, leave the coverage omit list and are measured by the
full-suite gate. New tests hold their fail-closed refusals: an unknown deployment profile, an empty identity file
path, a header-principal flag that is not Boolean, a non-positive or non-numeric session lifetime, and a
production profile that leaves route policies unenforced or accepts a principal from a request header. Only
`Bearer` with a live issued token authenticates a browser session, and each synthesis job refuses Verilog one
byte over 2 MiB in its payload parser, before any tool runs.
