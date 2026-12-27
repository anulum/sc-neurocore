<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A co-simulation, replay or evidence run whose compiler or simulator cannot be started reports a failed command.
`run_native_command` let the operating system's error through for a damaged or forbidden tool, so callers that turn
`NativeExecutionError` into their own refusal ended with a traceback. Output that is not UTF-8 no longer ends a run.
